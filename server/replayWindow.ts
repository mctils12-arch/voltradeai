// replayWindow.ts — ONE REPLAY WINDOW MANIFEST (World Replay program, Part B
// step 1, human directive 2026-12-05: "The client asks once and every layer
// follows the same clock").
//
// GET /api/data/replay/window?from&to&bbox&zoom&layers=… answers, for one
// time window and one viewport, WHERE each requested layer's data lives and
// WHAT it actually holds — never the data itself. Each layer row carries:
//   - source: a URL to the EXISTING per-kind endpoint that serves it,
//     already parameterized for this window/bbox/zoom (the aircraft/vessel
//     window read, or the snapshot read with an `{at}` placeholder for the
//     playhead). The manifest points; it never copies.
//   - tiers: how many of the window's units (hours or days) sit on the
//     Railway volume and how many only in the private R2 cold tier — the
//     endpoint reads both for aircraft/vessels, the local volume only for the
//     snapshot layers (that is what the endpoint can serve, so that is what
//     is counted).
//   - holds: the earliest and latest held unit inside the window, and gaps:
//     the runs of units held on neither tier, each with its reason
//     ("missing" = nothing recorded / never written; "expired" = older than
//     the layer's replay retention, rolled off by design).
//
// COST (Law IV, no unbounded selects): coverage comes only from archive
// METADATA — one directory listing per layer (cached COVERAGE_CACHE_MS) and,
// for hours absent locally, the R2 offload manifest's in-memory lookup
// (ColdHourSource.locate, no network). No archive file is opened. The window
// is capped at REPLAY_MAX_SPAN_SEC (the window endpoint's own cap), so a
// request walks at most 721 hour units per layer.
//
// HONESTY: coverage is PER UNIT FILE, GLOBAL — "the archive holds a file for
// this hour", not "something moved through this viewport in this hour"; the
// per-viewport answer needs the file read, which is the endpoint's job. A
// directory that cannot be listed reports coverage "unknown", never a guess.
//
// SPINOUT-READY: datacore side, no trading imports. Served at
// /api/data/replay/window (public, the map's own read) and mirrored keyed at
// /api/v1/replay/window (the datacore API boundary).

import fs from "fs";
import path from "path";
import type { Express } from "express";
import { archiveBaseDir, RAW_RETENTION_DAYS } from "./datacoreArchive";
import { getColdHourSource, WINDOW_MAX_SPAN_SEC, WINDOW_STEP_OPTIONS_SEC, type ColdHourSource } from "./aircraftWindow";
import { LAYER_SOURCES, snapshotWindow } from "./queryEngine";
import { parseBbox, type Bbox } from "./viewport";

// ── layers ───────────────────────────────────────────────────────────────────
/** The layers the Time Machine can replay today, each with the endpoint that
 *  already serves it. A name is added here only with a real endpoint. */
export const REPLAY_LAYERS = ["aircraft", "vessels", "trains", "fires", "alerts", "gauges", "gnss", "tfr", "grid", "chokepoints"] as const;
export type ReplayLayer = (typeof REPLAY_LAYERS)[number];

interface LayerSpec {
  label: string;
  /** unit grain = the archive's write grain */
  grain: "hour" | "day";
  /** which existing endpoint serves it */
  reads: "window" | "instant";
  /** does that endpoint fall back to the R2 cold tier for an hour absent locally */
  coldTier: boolean;
  /** a layer DERIVED from another layer's archive (no snapshot source of its
   *  own): the directory it reads, the cold-tier kind and the provenance */
  derived?: {
    dir: string; provenance: string; note: string;
    /** the R2 kind whose hours it reads (none = local files only) */
    coldKind?: "aircraft" | "vessels";
    /** the record is kept forever: a unit without a file is missing, never expired */
    permanent?: boolean;
  };
}

const LAYER_SPECS: Record<ReplayLayer, LayerSpec> = {
  aircraft: { label: "Aircraft", grain: "hour", reads: "window", coldTier: true },
  vessels: { label: "Ships", grain: "hour", reads: "window", coldTier: true },
  trains: { label: "Trains", grain: "hour", reads: "instant", coldTier: false },
  fires: { label: "Fire detections", grain: "day", reads: "instant", coldTier: false },
  alerts: { label: "NWS alerts", grain: "day", reads: "instant", coldTier: false },
  gauges: { label: "River gauges", grain: "day", reads: "instant", coldTier: false },
  // Part B step 2 (disruption layers): GPS integrity cells are counted from
  // the aircraft archive's own hour files (server/replayGnss.ts)
  gnss: {
    label: "GPS integrity", grain: "hour", reads: "instant", coldTier: true,
    derived: {
      dir: "aircraft", coldKind: "aircraft",
      provenance: "counted from our own aircraft archive (ADS-B NIC, broadcast positions only)",
      note: "held hours are aircraft archive hours; integrity fields are on aircraft rows since 2026-08-11",
    },
  },
  // layer 2: the server's own record of the FAA's flight restriction list
  // (server/faaTfrArchive.ts day files), replayed as of T by server/replayTfr.ts
  tfr: {
    label: "Flight restrictions", grain: "day", reads: "instant", coldTier: false,
    derived: {
      dir: "flightrestrictions", permanent: true,
      provenance: "our record of the FAA's public flight restriction list (tfr.faa.gov), read every 30 minutes",
      note: "the record began 2026-11-22; a day without a file was not recorded",
    },
  },
  // layer 4: EIA-930 hourly demand and day-ahead forecast per balancing
  // authority (server/gridDemand.ts day files, back to 2019), read as of T
  // by server/replayGrid.ts; a panel reading, not a map layer
  grid: {
    label: "Grid demand", grain: "day", reads: "instant", coldTier: false,
    derived: {
      dir: "griddemand", permanent: true,
      provenance: "EIA-930 hourly demand and day-ahead forecast as our archive first received them (US government public domain)",
      note: "descriptive only (the stress index built on it failed validation); balancing authorities, not drawn on the map",
    },
  },
  // the strait crossings record (server/chokepointTransits.ts: one line per
  // gate per hour, day files), read as of T by server/replayChokepoints.ts
  chokepoints: {
    label: "Strait crossings", grain: "day", reads: "instant", coldTier: false,
    derived: {
      dir: "chokepoints", permanent: true,
      provenance: "counted from our own vessel archive across IHO S-23 limit lines; gates: IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0",
      note: "hourly lines in day files; a strait with thin receiver coverage reads 'no coverage', never 'closed'",
    },
  },
};

// ── caps ─────────────────────────────────────────────────────────────────────
/** widest window one manifest may describe: the window endpoint's own cap */
export const REPLAY_MAX_SPAN_SEC = WINDOW_MAX_SPAN_SEC;
/** the default window when from/to are both omitted (the docs preview) */
export const REPLAY_DEFAULT_SPAN_SEC = 24 * 3600;
/** a window may end at most this far past now (a clock skew allowance) */
export const REPLAY_MAX_FUTURE_SEC = 3600;
/** nothing is archived before this (the position archive began 2026-07-03) */
export const REPLAY_MIN_FROM_SEC = Date.UTC(2026, 0, 1) / 1000;
/** names one request may list (fixed, so it does not grow with the whitelist) */
export const REPLAY_MAX_LAYER_NAMES = 16;
/** gap runs listed per layer; the rest are counted in gaps_total */
export const REPLAY_MAX_GAPS_LISTED = 200;
/** directory listings are reused this long (coverage changes hourly at most) */
export const COVERAGE_CACHE_MS = 60_000;

// ── input ────────────────────────────────────────────────────────────────────
export interface ReplayWindowQuery {
  fromSec: number;
  toSec: number;
  /** true when from/to were omitted and the trailing 24 h was used */
  defaulted: boolean;
  bbox: Bbox;
  zoom: number;
  stepSec: number | null;
  layers: ReplayLayer[];
}

export type ParseResult = { ok: true; query: ReplayWindowQuery } | { ok: false; error: string };

const intParam = (v: unknown): number | null => {
  if (typeof v !== "string" || !/^-?\d+$/.test(v.trim())) return null;
  const n = Number(v.trim());
  return Number.isSafeInteger(n) ? n : null;
};

/** Validate the raw query. Every rejection is a 400 with this message. */
export function parseReplayWindowQuery(q: Record<string, unknown>, nowMs: number): ParseResult {
  const nowSec = Math.floor(nowMs / 1000);
  const hasFrom = q.from !== undefined && q.from !== "";
  const hasTo = q.to !== undefined && q.to !== "";
  let fromSec: number, toSec: number;
  const defaulted = !hasFrom && !hasTo;
  if (defaulted) {
    toSec = nowSec;
    fromSec = nowSec - REPLAY_DEFAULT_SPAN_SEC;
  } else {
    const f = intParam(q.from), t = intParam(q.to);
    if (f === null || t === null) return { ok: false, error: "from and to are unix seconds (integers), given together or not at all" };
    fromSec = f; toSec = t;
  }
  if (!(toSec > fromSec)) return { ok: false, error: "to must be after from" };
  if (toSec - fromSec > REPLAY_MAX_SPAN_SEC) {
    return { ok: false, error: `window too large (at most ${REPLAY_MAX_SPAN_SEC / 86400} days)` };
  }
  if (fromSec < REPLAY_MIN_FROM_SEC) return { ok: false, error: "from is before the archive began" };
  if (toSec > nowSec + REPLAY_MAX_FUTURE_SEC) return { ok: false, error: "to is in the future" };

  const bbox = parseBbox(q.bbox);
  if (!bbox) return { ok: false, error: "bbox=w,s,e,n required (lon -180..180, lat -90..90, s < n)" };

  let zoom = 5;
  if (q.zoom !== undefined && q.zoom !== "") {
    const z = Number(q.zoom);
    if (!Number.isFinite(z) || z < 0 || z > 22) return { ok: false, error: "zoom must be a number 0..22" };
    zoom = z;
  }

  let stepSec: number | null = null;
  if (q.step !== undefined && q.step !== "") {
    const s = intParam(q.step);
    if (s === null || !WINDOW_STEP_OPTIONS_SEC.includes(s)) {
      return { ok: false, error: `step must be one of ${WINDOW_STEP_OPTIONS_SEC.join(",")} (seconds)` };
    }
    stepSec = s;
  }

  if (typeof q.layers !== "string" || !q.layers.trim()) {
    return { ok: false, error: `layers required (comma list of ${REPLAY_LAYERS.join(", ")})` };
  }
  const names = q.layers.split(",").map((s) => s.trim()).filter(Boolean);
  if (names.length > REPLAY_MAX_LAYER_NAMES) return { ok: false, error: "too many layers" };
  const layers: ReplayLayer[] = [];
  for (const n of names) {
    if (!(REPLAY_LAYERS as readonly string[]).includes(n)) {
      return { ok: false, error: `unknown layer "${n.slice(0, 32)}" (one of ${REPLAY_LAYERS.join(", ")})` };
    }
    if (!layers.includes(n as ReplayLayer)) layers.push(n as ReplayLayer);
  }
  return { ok: true, query: { fromSec, toSec, defaulted, bbox, zoom, stepSec, layers } };
}

// ── directory metadata (the only disk access) ───────────────────────────────
const HOUR_FILE = /^(\d{4}-\d{2}-\d{2})-(\d{2})\.jsonl(\.gz)?$/;
const DAY_FILE = /^(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$/;

/** unit start (unix sec) of every data file in a listing, by grain. Pure. */
export function unitStartsFromNames(names: readonly string[], grain: "hour" | "day"): Set<number> {
  const out = new Set<number>();
  for (const n of names) {
    const m = (grain === "hour" ? HOUR_FILE : DAY_FILE).exec(n);
    if (!m) continue;
    const ms = Date.parse(grain === "hour" ? `${m[1]}T${m[2]}:00:00Z` : `${m[1]}T00:00:00Z`);
    if (Number.isFinite(ms)) out.add(ms / 1000);
  }
  return out;
}

type Listing = { ok: true; units: Set<number> } | { ok: false; error: string };
const listingCache = new Map<string, { at: number; listing: Listing }>();

async function listUnits(dir: string, grain: "hour" | "day", nowMs: number, cacheMs: number): Promise<Listing> {
  const key = `${dir}|${grain}`;
  const hit = listingCache.get(key);
  if (hit && nowMs - hit.at < cacheMs) return hit.listing;
  let listing: Listing;
  try {
    listing = { ok: true, units: unitStartsFromNames(await fs.promises.readdir(dir), grain) };
  } catch (e: unknown) {
    // no directory = nothing recorded yet: an honest, KNOWN empty
    if ((e as NodeJS.ErrnoException)?.code === "ENOENT") listing = { ok: true, units: new Set() };
    else listing = { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
  if (cacheMs > 0) {
    listingCache.set(key, { at: nowMs, listing });
    if (listingCache.size > 32) listingCache.delete(listingCache.keys().next().value as string);
  }
  return listing;
}

/** test seam */
export function _clearReplayWindowCache(): void { listingCache.clear(); }

// ── per-unit state (pure) ────────────────────────────────────────────────────
export type UnitState = "local" | "r2" | "missing" | "expired" | "future";

export interface Gap { from: number; to: number; reason: "missing" | "expired" }

export interface LayerManifest {
  layer: ReplayLayer;
  label: string;
  grain: "hour" | "day";
  /** "known": from archive metadata; "unknown": the archive could not be listed */
  coverage: "known" | "unknown";
  /** full: every past unit held · partial · none: no unit held · unknown */
  status: "full" | "partial" | "none" | "unknown";
  source: {
    endpoint: string;
    /** window: one read returns the whole window · instant: one read per playhead, `{at}` = ISO time */
    reads: "window" | "instant";
    tiers_read: Array<"local" | "r2">;
    provenance: string;
  };
  /** earliest held unit start .. latest held unit end, inside the window (unix sec) */
  holds: { from: number; to: number } | null;
  units: { past: number; held: number; local: number; r2: number; missing: number; expired: number; future: number };
  gaps: Gap[];
  gaps_total: number;
  note?: string;
}

/** Fold per-unit states into holds/gaps/counts. Units are ascending, `unitSec`
 *  long; the first and last are clipped to the window. Pure. */
export function foldUnits(
  units: Array<{ start: number; state: UnitState }>, unitSec: number, fromSec: number, toSec: number,
  maxGaps = REPLAY_MAX_GAPS_LISTED,
): Pick<LayerManifest, "holds" | "units" | "gaps" | "gaps_total"> {
  const counts = { past: 0, held: 0, local: 0, r2: 0, missing: 0, expired: 0, future: 0 };
  let holdFrom: number | null = null, holdTo: number | null = null;
  const gaps: Gap[] = [];
  let run: Gap | null = null;
  let gapsTotal = 0;
  const flush = () => {
    if (!run) return;
    gapsTotal++;
    if (gaps.length < maxGaps) gaps.push(run);
    run = null;
  };
  for (const u of units) {
    const a = Math.max(fromSec, u.start);
    const b = Math.min(toSec, u.start + unitSec);
    counts[u.state]++;
    if (u.state === "future") { flush(); continue; }
    counts.past++;
    if (u.state === "local" || u.state === "r2") {
      counts.held++;
      if (holdFrom === null) holdFrom = a;
      holdTo = b;
      flush();
      continue;
    }
    if (run && run.reason === u.state && run.to === a) run.to = b;
    else { flush(); run = { from: a, to: b, reason: u.state }; }
  }
  flush();
  return {
    holds: holdFrom === null || holdTo === null ? null : { from: holdFrom, to: holdTo },
    units: counts, gaps, gaps_total: gapsTotal,
  };
}

// ── the manifest ─────────────────────────────────────────────────────────────
export interface ReplayManifest {
  kind: "raw";
  window: { from: number; to: number; defaulted: boolean; max_span_sec: number };
  bbox: [number, number, number, number];
  zoom: number;
  step_sec: number | null;
  layers: LayerManifest[];
  generated_at: string;
  how_to_read: string;
}

const HOW_TO_READ =
  "One row per requested layer. source.endpoint is the existing read that serves the layer, already set to this " +
  "window and view (an `{at}` in it is the playhead as an ISO time). holds and gaps come from the archive's own " +
  "file listings and the R2 offload ledger, not from reading any file: a held hour means the archive has a file " +
  "for that hour anywhere in the world, not that something passed through this view. A gap is 'missing' when " +
  "nothing was recorded for it and 'expired' when it is older than the layer's replay retention. Times are unix seconds.";

function bboxParam(b: Bbox): string {
  return [b.minLon, b.minLat, b.maxLon, b.maxLat].join(",");
}

function endpointFor(layer: ReplayLayer, q: ReplayWindowQuery): string {
  const bb = encodeURIComponent(bboxParam(q.bbox));
  if (layer === "chokepoints") {
    return "/api/data/replay/chokepoints?at={at}";
  }
  if (layer === "grid") {
    return "/api/data/replay/grid?at={at}";
  }
  if (layer === "tfr") {
    return `/api/data/replay/tfr?bbox=${bb}&at={at}`;
  }
  if (layer === "gnss") {
    return `/api/data/replay/gnss?bbox=${bb}&zoom=${Number(q.zoom.toFixed(2))}&at={at}`;
  }
  if (layer === "aircraft" || layer === "vessels") {
    return `/api/data/aircraft/window?kind=${layer}&bbox=${bb}&from=${q.fromSec}&to=${q.toSec}` +
      `&zoom=${Number(q.zoom.toFixed(2))}${q.stepSec != null ? `&step=${q.stepSec}` : ""}`;
  }
  return `/api/data/snapshot?layer=${layer}&bbox=${bb}&at={at}`;
}

export interface BuildDeps {
  baseDir?: string;
  nowMs?: number;
  /** undefined = the boot-registered R2 cold source; null = local only */
  coldSource?: ColdHourSource | null;
  cacheMs?: number;
}

export async function buildReplayManifest(q: ReplayWindowQuery, deps: BuildDeps = {}): Promise<ReplayManifest> {
  const nowMs = deps.nowMs ?? Date.now();
  const nowSec = nowMs / 1000;
  const base = deps.baseDir ?? archiveBaseDir();
  const cold = deps.coldSource === undefined ? getColdHourSource() : deps.coldSource;
  const cacheMs = deps.cacheMs ?? COVERAGE_CACHE_MS;
  // the snapshot read refuses an `at` outside this window (queryEngine)
  const snapMinSec = snapshotWindow(nowMs).minMs / 1000;
  // without a cold tier, local raw hour files are rolled off past this age
  const rawMinSec = nowSec - RAW_RETENTION_DAYS * 86400;

  const layers: LayerManifest[] = [];
  for (const layer of q.layers) {
    const spec = LAYER_SPECS[layer];
    const src = spec.derived ?? LAYER_SOURCES[layer as Exclude<ReplayLayer, "gnss" | "tfr" | "grid" | "chokepoints">];
    const unitSec = spec.grain === "hour" ? 3600 : 86400;
    // served by /api/data/snapshot (bounded by its own 30-day window)
    const snapshotRead = spec.reads === "instant" && !spec.derived;
    const useCold = spec.coldTier && !!cold;
    const source: LayerManifest["source"] = {
      endpoint: endpointFor(layer, q),
      reads: spec.reads,
      tiers_read: useCold ? ["local", "r2"] : ["local"],
      provenance: src.provenance,
    };
    const listing = await listUnits(path.join(base, src.dir), spec.grain, nowMs, cacheMs);
    if (!listing.ok) {
      layers.push({
        layer, label: spec.label, grain: spec.grain, coverage: "unknown", status: "unknown", source,
        holds: null, units: { past: 0, held: 0, local: 0, r2: 0, missing: 0, expired: 0, future: 0 },
        gaps: [], gaps_total: 0,
        note: "the archive directory could not be listed, so what this window holds is unknown",
      });
      continue;
    }
    const first = Math.floor(q.fromSec / unitSec) * unitSec;
    const last = Math.floor((q.toSec - 1) / unitSec) * unitSec;
    const units: Array<{ start: number; state: UnitState }> = [];
    for (let u = first; u <= last; u += unitSec) {
      let state: UnitState;
      if (u > nowSec) state = "future";
      else if (listing.units.has(u)) state = "local";
      else if (useCold && spec.grain === "hour") {
        const where = cold!.locate(spec.derived?.coldKind ?? (layer as "aircraft" | "vessels"), u);
        state = where === "available" ? "r2" : where === "expired" ? "expired" : "missing";
      } else if (!spec.derived?.permanent && u + unitSec <= (snapshotRead ? snapMinSec : rawMinSec)) state = "expired";
      else state = "missing";
      // the snapshot read cannot serve an instant outside its window, even
      // from a file still on disk (fires keep 31 local days, the read 30)
      if (snapshotRead && state === "local" && u + unitSec <= snapMinSec) state = "expired";
      units.push({ start: u, state });
    }
    const folded = foldUnits(units, unitSec, q.fromSec, q.toSec);
    const status: LayerManifest["status"] =
      folded.units.held === 0 ? "none" : folded.units.held === folded.units.past ? "full" : "partial";
    const notes: string[] = [];
    if (status === "none") notes.push(`no ${spec.label.toLowerCase()} recorded in this window`);
    if (spec.derived) notes.push(spec.derived.note);
    if (spec.coldTier && !cold) notes.push("the R2 cold tier is not wired on this server: hours held only there are counted missing");
    layers.push({
      layer, label: spec.label, grain: spec.grain, coverage: "known", status, source, ...folded,
      ...(notes.length ? { note: notes.join("; ") } : {}),
    });
  }
  return {
    kind: "raw",
    window: { from: q.fromSec, to: q.toSec, defaulted: q.defaulted, max_span_sec: REPLAY_MAX_SPAN_SEC },
    bbox: [q.bbox.minLon, q.bbox.minLat, q.bbox.maxLon, q.bbox.maxLat],
    zoom: q.zoom,
    step_sec: q.stepSec,
    layers,
    generated_at: new Date(nowMs).toISOString(),
    how_to_read: HOW_TO_READ,
  };
}

/** One call for a route: validate, then build. 400 on bad input. */
export async function replayWindowAnswer(
  rawQuery: Record<string, unknown>, deps: BuildDeps = {},
): Promise<{ status: 200; body: ReplayManifest } | { status: 400; body: { error: string } }> {
  const parsed = parseReplayWindowQuery(rawQuery, deps.nowMs ?? Date.now());
  if (!parsed.ok) return { status: 400, body: { error: parsed.error } };
  return { status: 200, body: await buildReplayManifest(parsed.query, deps) };
}

/** Boot wiring: the public route (server/routes.ts calls this once). The
 *  keyed /api/v1/replay/window mirror lives in routes.ts's v1 block, which
 *  owns the API-key, metering and envelope helpers, and calls
 *  replayWindowAnswer the same way. */
export function registerReplayWindowRoute(app: Express, deps: BuildDeps = {}): void {
  app.get("/api/data/replay/window", async (req, res) => {
    try {
      const out = await replayWindowAnswer(req.query as Record<string, unknown>, deps);
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "replay window manifest failed" });
    }
  });
}
