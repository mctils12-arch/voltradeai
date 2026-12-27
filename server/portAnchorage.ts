/**
 * portAnchorage.ts — PORT CONGESTION upgrade of the existing `portdwell`
 * layer (owner item 6, 2026-12-16): ships WAITING AT ANCHOR outside each of
 * the port-dwell ports — count, average wait, longest wait — live, plus a
 * daily archived series. RAW overlay: counts and durations from OUR OWN AIS
 * archive, no predictive claim, no bot wiring (display only).
 *
 * Extends, does not duplicate: same 9 imagery-verified ports
 * (portDwell.portsFromSites), same vessel archive, same incremental fold
 * machinery (vesselArchiveFold.runIncrementalFold) and the same crash-loop
 * guard the port-dwell refresher uses.
 *
 * THE WAITING-AT-ANCHOR RULE (stated once, here, and echoed verbatim on the
 * card through ANCHOR_RULE_TEXT):
 *  LOCATION — the fix lies inside a DOCUMENTED anchorage area for the port
 *    (NOAA ENC ACHARE polygons, datacore/sites/port_anchorages.json — the
 *    build script's header gives the selection rule). A port with no
 *    documented commercial anchorage in the chart data (Savannah) uses the
 *    RADIUS RULE instead, labelled as such: farther than the berth fence
 *    (portDwell's 5 km) and within 25 km of the port's verified terminal,
 *    and not inside any port's berth fence.
 *  MOTION — AIS navigational status 1 ("at anchor") with SOG < 1.0 kn (or
 *    SOG not reported), OR SOG < 0.5 kn. Status 5 ("moored") is never
 *    waiting. A fix with neither SOG nor status is never classified (not
 *    guessed). Once a wait is open, SOG < 1.0 kn inside the same port's
 *    anchorage keeps it open (an anchored hull swings) but cannot open one.
 *  DURATION — a wait counts once it has lasted >= 30 minutes over >= 2
 *    fixes. A gap > 6 h between fixes (terrestrial coverage) ends it, so
 *    durations are LOWER BOUNDS. "Waiting now" = an open wait whose last
 *    fix is <= 2 h old; its wait = now - the first fix of the wait.
 *  WINDOW — the fold reads the last 168 h of the archive; a wait that began
 *    before the window is reported as ">= 7 d (window edge)" and counted
 *    with its in-window duration.
 * Navigational status is archived from 2026-12-16 on (`ns` on each vessel
 * line); older lines carry SOG only, so the SOG half of the rule is what
 * applies to them.
 *
 * Which port a waiting ship is BOUND FOR is not inferred: it is counted at
 * the port whose anchorage it sits in, and its own AIS destination field is
 * shown verbatim, or "destination not reported" when blank.
 *
 * Pure-ish module: fs reads (anchorage file, archive) + one durable state
 * file for the daily series; no trading imports.
 */
import fs from "node:fs";
import path from "node:path";
import { foldVesselArchiveAsync } from "./shadowFleet";
// bundled (esbuild inlines JSON) so the runtime image needs no extra copy step
import anchorageFile from "../datacore/sites/port_anchorages.json";
import { archiveBaseDir } from "./datacoreArchive";
import { assignPort, type PortDef } from "./portDwell";
import {
  readFoldMode, runIncrementalFold, PartialCacheRegistry, FoldStatsTracker,
  type CachedPartial, type FoldMode, type FoldStats, type StringInterner, type VesselPt,
} from "./vesselArchiveFold";

// ── the rule ────────────────────────────────────────────────────────────────

export const ANCHOR_RULE = {
  /** SOG strictly below this (knots) = stationary; opens or continues a wait */
  stationaryKts: 0.5,
  /** inside an open wait, SOG below this keeps it open (anchor swing); also the
   *  ceiling for trusting nav status 1 */
  driftKts: 1.0,
  minWaitMinutes: 30,
  minFixes: 2,
  maxGapHours: 6,
  liveMaxAgeHours: 2,
  /** radius rule (ports with no documented anchorage only) */
  ringInnerKm: 5,
  ringOuterKm: 25,
  windowHours: 168,
} as const;

export const ANCHOR_RULE_TEXT =
  "Waiting at anchor = inside a NOAA-charted anchorage area for this port (radius rule where none is charted: " +
  `${ANCHOR_RULE.ringInnerKm}–${ANCHOR_RULE.ringOuterKm} km from the terminal, outside every berth fence), AND AIS status ` +
  `"at anchor" with SOG < ${ANCHOR_RULE.driftKts} kn or SOG < ${ANCHOR_RULE.stationaryKts} kn (status "moored" never counts), ` +
  `for >= ${ANCHOR_RULE.minWaitMinutes} min. A gap > ${ANCHOR_RULE.maxGapHours} h ends a wait (waits are lower bounds); ` +
  `"waiting now" = last fix <= ${ANCHOR_RULE.liveMaxAgeHours} h old; wait = now − first fix at anchor.`;

const NAV_AT_ANCHOR = 1;
const NAV_MOORED = 5;

// ── anchorage areas ─────────────────────────────────────────────────────────

type Ring = Array<[number, number]>;          // [lon, lat]
type Poly = Ring[];                           // outer + holes
export interface AnchorageAreaDef {
  id: string; port_id: string; name: string | null; category?: string | null;
  source_date?: string | null; source_cell?: string | null;
  geometry: { type: "Polygon"; coordinates: Poly } | { type: "MultiPolygon"; coordinates: Poly[] };
}
interface IndexedArea { id: string; portId: string; name: string | null; polys: Poly[]; bbox: [number, number, number, number] }

export interface AnchorageIndex {
  ports: PortDef[];
  areas: IndexedArea[];
  /** ports that use the radius rule (no documented area) */
  ringPorts: Set<string>;
  /** coarse prefilter: lat/lon box around every port's search area */
  boxes: Array<[number, number, number, number]>;
}

export function buildAnchorageIndex(ports: PortDef[], areas: AnchorageAreaDef[]): AnchorageIndex {
  const portIds = new Set(ports.map((p) => p.id));
  const idx: IndexedArea[] = [];
  for (const a of areas) {
    if (!portIds.has(a.port_id)) continue;
    const polys: Poly[] = a.geometry.type === "Polygon" ? [a.geometry.coordinates] : a.geometry.coordinates;
    let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
    for (const poly of polys) for (const [lo, la] of poly[0] || []) {
      if (lo < w) w = lo; if (lo > e) e = lo; if (la < s) s = la; if (la > n) n = la;
    }
    if (!Number.isFinite(w)) continue;
    idx.push({ id: a.id, portId: a.port_id, name: a.name, polys, bbox: [w, s, e, n] });
  }
  const documented = new Set(idx.map((a) => a.portId));
  const ringPorts = new Set(ports.filter((p) => !documented.has(p.id)).map((p) => p.id));
  const boxes: AnchorageIndex["boxes"] = [];
  for (const a of idx) boxes.push(a.bbox);
  for (const p of ports) if (ringPorts.has(p.id)) {
    const dLat = ANCHOR_RULE.ringOuterKm / 111, dLon = dLat / Math.max(0.2, Math.cos((p.lat * Math.PI) / 180));
    boxes.push([p.lon - dLon, p.lat - dLat, p.lon + dLon, p.lat + dLat]);
  }
  return { ports, areas: idx, ringPorts, boxes };
}

function inRing(lon: number, lat: number, ring: Ring): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function inPoly(lon: number, lat: number, poly: Poly): boolean {
  if (!poly.length || !inRing(lon, lat, poly[0])) return false;
  for (let h = 1; h < poly.length; h++) if (inRing(lon, lat, poly[h])) return false;
  return true;
}
const kmBetween = (aLat: number, aLon: number, bLat: number, bLon: number) => {
  const R = 6371, dLat = ((bLat - aLat) * Math.PI) / 180, dLon = ((bLon - aLon) * Math.PI) / 180;
  const s = Math.sin(dLat / 2) ** 2 +
    Math.cos((aLat * Math.PI) / 180) * Math.cos((bLat * Math.PI) / 180) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(s));
};

/** Which port's anchorage (documented area, else the radius rule for a port
 *  without one) contains the fix; null when none does. */
export function locateAnchorage(lat: number, lon: number, idx: AnchorageIndex):
    { portId: string; areaId: string | null } | null {
  let near = false;
  for (const b of idx.boxes) if (lon >= b[0] && lon <= b[2] && lat >= b[1] && lat <= b[3]) { near = true; break; }
  if (!near) return null;
  for (const a of idx.areas) {
    const b = a.bbox;
    if (lon < b[0] || lon > b[2] || lat < b[1] || lat > b[3]) continue;
    for (const poly of a.polys) if (inPoly(lon, lat, poly)) return { portId: a.portId, areaId: a.id };
  }
  if (idx.ringPorts.size) {
    // the radius rule never claims a fix that sits inside ANY port's berth fence
    if (assignPort(lat, lon, idx.ports.map((p) => ({ ...p, radius_km: ANCHOR_RULE.ringInnerKm })))) return null;
    let best: string | null = null, bestKm = Infinity;
    for (const p of idx.ports) {
      if (!idx.ringPorts.has(p.id)) continue;
      const d = kmBetween(lat, lon, p.lat, p.lon);
      if (d > ANCHOR_RULE.ringInnerKm && d <= ANCHOR_RULE.ringOuterKm && d < bestKm) { best = p.id; bestKm = d; }
    }
    if (best) return { portId: best, areaId: null };
  }
  return null;
}

/** W = opens or continues a wait; C = continues an open wait only; X = ends one. */
export type AnchorClass = "W" | "C" | "X";

/** The motion half of the rule, for one fix already inside an anchorage. */
export function motionClass(sog: number | null | undefined, navStatus: number | null | undefined): AnchorClass {
  if (navStatus === NAV_MOORED) return "X";
  const hasSog = sog != null && Number.isFinite(sog);
  if (hasSog && (sog as number) < ANCHOR_RULE.stationaryKts) return "W";
  if (navStatus === NAV_AT_ANCHOR && (!hasSog || (sog as number) < ANCHOR_RULE.driftKts)) return "W";
  if (hasSog && (sog as number) < ANCHOR_RULE.driftKts) return "C";
  return "X";
}

export interface AnchorPt { t: number; la: number; lo: number; v?: number; ns?: number; c?: string; de?: string }

export function classifyAnchorPoint(p: AnchorPt, idx: AnchorageIndex):
    { cls: AnchorClass; portId: string | null; areaId: string | null } {
  const loc = locateAnchorage(p.la, p.lo, idx);
  if (!loc) return { cls: "X", portId: null, areaId: null };
  const cls = motionClass(p.v, p.ns);
  return cls === "X" ? { cls, portId: null, areaId: null } : { cls, portId: loc.portId, areaId: loc.areaId };
}

// ── per-vessel wait detection ───────────────────────────────────────────────

export interface AnchorWait {
  mmsi: string; portId: string; areaId: string | null;
  name?: string; destination?: string;
  firstT: number; lastT: number; fixes: number;
  /** the open wait at the end of the fold (may still be stale — see liveMaxAgeHours) */
  open: boolean;
}

interface WaitRun { portId: string; areaId: string | null; firstT: number; lastT: number; n: number; name?: string; de?: string }

/** One segment of same-class, same-port fixes inside one hour — what the
 *  per-hour partial stores. Replaying a segment's first and last fix through
 *  the detector is exactly equivalent to replaying all its fixes (within an
 *  hour no gap can exceed maxGapHours, so nothing in between can close it). */
interface Seg { k: AnchorClass; port: string | null; area: string | null; a: number; b: number; n: number; name?: string; de?: string }

export class AnchorWaitDetector {
  private cur: WaitRun | null = null;
  readonly waits: AnchorWait[] = [];
  constructor(private mmsi: string) {}
  private close(): void {
    const r = this.cur;
    this.cur = null;
    if (r && qualifies(r)) this.waits.push(toWait(this.mmsi, r, false));
  }
  /** One classified fix (or a segment endpoint: n = fixes it stands for). */
  step(k: AnchorClass, portId: string | null, areaId: string | null, t: number, n = 1, name?: string, de?: string): void {
    if (k === "X") { this.close(); return; }
    if (this.cur && (this.cur.portId !== portId || (t - this.cur.lastT) / 3600 > ANCHOR_RULE.maxGapHours)) this.close();
    if (!this.cur) {
      if (k !== "W" || !portId) return;
      this.cur = { portId, areaId, firstT: t, lastT: t, n, name, de };
      return;
    }
    this.cur.lastT = t; this.cur.n += n;
    if (areaId) this.cur.areaId = areaId;
    if (name) this.cur.name = name;
    if (de) this.cur.de = de;
  }
  push(p: AnchorPt, idx: AnchorageIndex): void {
    const c = classifyAnchorPoint(p, idx);
    this.step(c.cls, c.portId, c.areaId, p.t, 1, p.c, p.de);
  }
  replay(segs: Seg[]): void {
    for (const s of segs) {
      if (s.k === "X") { this.close(); continue; }
      this.step(s.k, s.port, s.area, s.a, 1);
      // n-1 more fixes end at b; names/destination are the segment's last non-empty
      this.step(s.k, s.port, s.area, s.b, s.n - 1, s.name, s.de);
    }
  }
  /** Vessel had fixes this hour but none near an anchorage. */
  breakRun(): void { this.close(); }
  finish(): AnchorWait[] {
    const r = this.cur;
    this.cur = null;
    if (r && qualifies(r)) this.waits.push(toWait(this.mmsi, r, true));
    return this.waits;
  }
}
const qualifies = (r: WaitRun) => r.n >= ANCHOR_RULE.minFixes && (r.lastT - r.firstT) / 60 >= ANCHOR_RULE.minWaitMinutes;
const toWait = (mmsi: string, r: WaitRun, open: boolean): AnchorWait => ({
  mmsi, portId: r.portId, areaId: r.areaId, name: r.name, destination: r.de,
  firstT: r.firstT, lastT: r.lastT, fixes: r.n, open,
});

/** Builds one hour's per-vessel segment lists (partial builder). */
class SegBuilder {
  readonly segs: Seg[] = [];
  anyNear = false;
  push(p: AnchorPt, idx: AnchorageIndex): void {
    const c = classifyAnchorPoint(p, idx);
    if (c.cls !== "X") this.anyNear = true;
    const last = this.segs[this.segs.length - 1];
    if (last && last.k === c.cls && last.port === c.portId && (c.cls === "X" || last.area === c.areaId)) {
      last.b = p.t; last.n++;
      if (p.c) last.name = p.c;
      if (p.de) last.de = p.de;
      return;
    }
    this.segs.push({ k: c.cls, port: c.portId, area: c.areaId, a: p.t, b: p.t, n: 1, name: p.c || undefined, de: p.de || undefined });
  }
}

// ── fold over the archive (full + incremental, same contract as portDwell) ──

export interface AnchoragePartial extends CachedPartial {
  stampSec: number;
  points: number;
  vesselIds: Int32Array;
  segs: Map<number, Seg[]>;
}

class AnchorFoldState {
  readonly detectors = new Map<string, AnchorWaitDetector>();
  points = 0;
  constructor(private idx: AnchorageIndex) {}
  private det(mmsi: string): AnchorWaitDetector {
    let d = this.detectors.get(mmsi);
    if (!d) { d = new AnchorWaitDetector(mmsi); this.detectors.set(mmsi, d); }
    return d;
  }
  push(mmsi: string, p: AnchorPt): void { this.points++; this.det(mmsi).push(p, this.idx); }
  absorb(partial: AnchoragePartial, interner: StringInterner): boolean {
    const ids = partial.vesselIds;
    for (let k = 0; k < ids.length; k++) {
      const segs = partial.segs.get(ids[k]);
      const d = this.det(interner.str(ids[k]));
      if (segs) d.replay(segs); else d.breakRun();
    }
    this.points += partial.points;
    return true;
  }
  finish(): AnchorWait[] {
    const out: AnchorWait[] = [];
    this.detectors.forEach((d) => { for (const w of d.finish()) out.push(w); });
    return out;
  }
}

class AnchorPartialBuilder {
  private b = new Map<string, SegBuilder>();
  private points = 0;
  constructor(private idx: AnchorageIndex) {}
  push(mmsi: string, p: AnchorPt): void {
    this.points++;
    let s = this.b.get(mmsi);
    if (!s) { s = new SegBuilder(); this.b.set(mmsi, s); }
    s.push(p, this.idx);
  }
  finish(stampSec: number, interner: StringInterner): AnchoragePartial {
    const vesselIds = new Int32Array(this.b.size);
    const segs = new Map<number, Seg[]>();
    let i = 0, nSegs = 0;
    this.b.forEach((s, mmsi) => {
      const id = interner.id(mmsi);
      vesselIds[i++] = id;
      if (s.anyNear) { segs.set(id, s.segs); nSegs += s.segs.length; }
    });
    return {
      stampSec, points: this.points, vesselIds, segs,
      bytes: 128 + vesselIds.byteLength + segs.size * 120 + nSegs * 96,
      remapIds(map) {
        for (let k = 0; k < this.vesselIds.length; k++) this.vesselIds[k] = map(this.vesselIds[k]);
        const next = new Map<number, Seg[]>();
        this.segs.forEach((v, k) => next.set(map(k), v));
        this.segs = next;
      },
    };
  }
}

export const ANCHORAGE_FOLD_ENV = "VOLTRADE_ANCHORAGE_FOLD";
/** Unset default = incremental: the composition is exact by construction
 *  (Seg replay, pinned by portAnchorage.test.ts's full-vs-incremental test);
 *  rollback = VOLTRADE_ANCHORAGE_FOLD=shadow or =full. */
export function anchorageFoldMode(env: NodeJS.ProcessEnv = process.env): FoldMode {
  return readFoldMode(ANCHORAGE_FOLD_ENV, env, "incremental");
}
const foldRegistry = new PartialCacheRegistry<AnchoragePartial>();
const foldStats = new FoldStatsTracker(() => anchorageFoldMode());
export function anchorageFoldStats(): FoldStats { return foldStats.snapshot(); }
export function _resetAnchorageFoldForTests(): void { foldRegistry.clear(); foldStats.reset(); }

const toAnchorPt = (p: VesselPt): AnchorPt => p as AnchorPt;

export async function foldAnchorWaitsAsync(idx: AnchorageIndex, windowHours: number = ANCHOR_RULE.windowHours,
                                           baseDir?: string, nowMs?: number): Promise<AnchorWait[]> {
  const now = nowMs ?? Date.now();
  const mode = anchorageFoldMode();
  if (mode === "full") {
    const t0 = performance.now();
    const st = new AnchorFoldState(idx);
    await foldVesselArchiveAsync(windowHours, (mmsi, p) => st.push(mmsi, toAnchorPt(p as VesselPt)), baseDir, now);
    foldStats.update({ mode, lastFullMs: Math.round(performance.now() - t0), lastRunAt: new Date().toISOString(), ...foldRegistry.totals() });
    return st.finish();
  }
  const key = `${path.join(baseDir || archiveBaseDir(), "vessels")}|anchorage|areas=${idx.areas.map((a) => a.id).join(",")}|ring=${[...idx.ringPorts].join(",")}|rule=${JSON.stringify(ANCHOR_RULE)}`;
  const cache = foldRegistry.forKey(key);
  return runIncrementalFold<AnchorFoldState, AnchoragePartial, AnchorWait[]>({
    stream: "anchorage", mode, windowHours, baseDir, nowMs: now, cache, stats: foldStats,
    registryTotals: () => foldRegistry.totals(),
    newState: () => new AnchorFoldState(idx),
    push: (st, mmsi, p) => st.push(mmsi, toAnchorPt(p)),
    newBuilder: (file, interner) => {
      const b = new AnchorPartialBuilder(idx);
      return { push: (mmsi, p) => b.push(mmsi, toAnchorPt(p)), finish: () => b.finish(file.stampSec, interner) };
    },
    absorb: (st, partial, interner) => st.absorb(partial, interner),
    finish: (st) => st.finish(),
  });
}

// ── aggregation ─────────────────────────────────────────────────────────────

export interface WaitingVessel {
  mmsi: string; name: string | null; wait_h: number; since: string;
  area: string | null; destination: string; window_edge: boolean;
}
export interface AnchoragePortStats {
  id: string; name: string; lat: number; lon: number;
  method: "documented" | "radius";
  areas: number;
  waiting_now: number;
  avg_wait_h: number | null;
  longest_wait_h: number | null;
  longest: WaitingVessel | null;
  window_edge_count: number;
  vessels: WaitingVessel[];
  completed_waits: number;
  completed_median_h: number | null;
}

export const DESTINATION_NOT_REPORTED = "destination not reported";
const r1 = (x: number) => Math.round(x * 10) / 10;

/** Averaging: the mean over the ships waiting NOW of (now − first fix at
 *  anchor), hours, 1 decimal; longest = the max. Completed waits in the
 *  window feed a separate median (they are history, not the live queue). */
export function aggregateWaits(waits: AnchorWait[], idx: AnchorageIndex, nowMs: number,
                               windowHours: number = ANCHOR_RULE.windowHours): AnchoragePortStats[] {
  const nowSec = nowMs / 1000;
  const windowStart = nowSec - windowHours * 3600;
  const areaName = new Map(idx.areas.map((a) => [a.id, a.name]));
  const areasPer = new Map<string, number>();
  for (const a of idx.areas) areasPer.set(a.portId, (areasPer.get(a.portId) || 0) + 1);
  return idx.ports.map((p) => {
    const mine = waits.filter((w) => w.portId === p.id);
    const live = mine.filter((w) => w.open && (nowSec - w.lastT) / 3600 <= ANCHOR_RULE.liveMaxAgeHours);
    const done = mine.filter((w) => !live.includes(w));
    const vessels: WaitingVessel[] = live.map((w) => ({
      mmsi: w.mmsi, name: w.name || null,
      wait_h: r1((nowSec - w.firstT) / 3600),
      since: new Date(w.firstT * 1000).toISOString(),
      area: w.areaId ? (areaName.get(w.areaId) ?? null) : null,
      destination: (w.destination || "").trim() || DESTINATION_NOT_REPORTED,
      // first in-window fix within one sampling interval of the window start
      window_edge: w.firstT - windowStart <= 1800,
    })).sort((a, b) => b.wait_h - a.wait_h || a.mmsi.localeCompare(b.mmsi));
    const durs = done.map((w) => (w.lastT - w.firstT) / 3600).sort((a, b) => a - b);
    const avg = vessels.length ? r1(vessels.reduce((s, v) => s + v.wait_h, 0) / vessels.length) : null;
    return {
      id: p.id, name: p.name, lat: p.lat, lon: p.lon,
      method: idx.ringPorts.has(p.id) ? "radius" : "documented",
      areas: areasPer.get(p.id) || 0,
      waiting_now: vessels.length,
      avg_wait_h: avg,
      longest_wait_h: vessels.length ? vessels[0].wait_h : null,
      longest: vessels[0] || null,
      window_edge_count: vessels.filter((v) => v.window_edge).length,
      vessels: vessels.slice(0, 12),
      completed_waits: durs.length,
      completed_median_h: durs.length ? r1(durs[Math.floor(durs.length / 2)]) : null,
    };
  });
}

// ── daily archived series ───────────────────────────────────────────────────
//
// One small durable JSON file on the volume (same directory convention as
// portDwellCapture.ts). Per port per UTC day:
//   samples / waiting_sum / waiting_max / avg_wait_sum / longest_max — from
//     each 10-min live refresh (the day's mean "waiting now" = sum/samples);
//   completed / completed_median_h — RECOMPUTED exactly from the 168 h fold
//     for every day that lies wholly inside the window (waits that ENDED that
//     day), so a restart never double-counts.
// Lifecycle: aggregate rows only (no per-vessel data), capped at
// SERIES_MAX_DAYS per port — far below any archive budget.

export interface AnchorageDay {
  samples: number; waiting_sum: number; waiting_max: number;
  avg_wait_sum: number; avg_wait_samples: number; longest_max: number | null;
  completed?: number; completed_median_h?: number | null;
}
export type AnchorageSeries = Record<string, Record<string, AnchorageDay>>; // port -> day -> row
export const SERIES_MAX_DAYS = 730;
const SERIES_FILE = "voltrade_port_anchorage_daily.json";
const LATEST_FILE = "voltrade_port_anchorage_latest.json";

export function anchorageStateDir(env: NodeJS.ProcessEnv = process.env): string {
  return env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
}
export function loadSeries(dir = anchorageStateDir()): AnchorageSeries {
  try {
    const raw = JSON.parse(fs.readFileSync(path.join(dir, SERIES_FILE), "utf8"));
    return raw && typeof raw === "object" ? raw : {};
  } catch { return {}; }
}
function writeJsonAtomic(fp: string, obj: unknown): void {
  fs.mkdirSync(path.dirname(fp), { recursive: true });
  fs.writeFileSync(fp + ".tmp", JSON.stringify(obj));
  fs.renameSync(fp + ".tmp", fp);
}

const dayOf = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 10);

/** Pure: folds one refresh into the series (returns a new object). */
export function updateSeries(series: AnchorageSeries, stats: AnchoragePortStats[], waits: AnchorWait[],
                             nowMs: number, windowHours: number = ANCHOR_RULE.windowHours): AnchorageSeries {
  const out: AnchorageSeries = JSON.parse(JSON.stringify(series || {}));
  const nowSec = nowMs / 1000;
  const today = dayOf(nowSec);
  const liveSet = new Set<AnchorWait>();
  for (const s of stats) {
    const days = (out[s.id] ||= {});
    const d = (days[today] ||= { samples: 0, waiting_sum: 0, waiting_max: 0, avg_wait_sum: 0, avg_wait_samples: 0, longest_max: null });
    d.samples++;
    d.waiting_sum += s.waiting_now;
    d.waiting_max = Math.max(d.waiting_max, s.waiting_now);
    if (s.avg_wait_h != null) { d.avg_wait_sum = r1(d.avg_wait_sum + s.avg_wait_h); d.avg_wait_samples++; }
    if (s.longest_wait_h != null) d.longest_max = Math.max(d.longest_max ?? 0, s.longest_wait_h);
  }
  for (const w of waits) if (w.open && (nowSec - w.lastT) / 3600 <= ANCHOR_RULE.liveMaxAgeHours) liveSet.add(w);
  // completed waits by end day, for days wholly inside the window (exact recompute)
  const firstFullDay = dayOf(nowSec - windowHours * 3600 + 86400);
  const ended = new Map<string, number[]>();
  for (const w of waits) {
    if (liveSet.has(w)) continue;
    const k = `${w.portId}|${dayOf(w.lastT)}`;
    const arr = ended.get(k) || [];
    arr.push((w.lastT - w.firstT) / 3600);
    ended.set(k, arr);
  }
  for (const s of stats) {
    const days = (out[s.id] ||= {});
    for (let t = Date.parse(`${firstFullDay}T00:00:00Z`) / 1000; dayOf(t) < today; t += 86400) {
      const day = dayOf(t);
      const durs = (ended.get(`${s.id}|${day}`) || []).sort((a, b) => a - b);
      const row = (days[day] ||= { samples: 0, waiting_sum: 0, waiting_max: 0, avg_wait_sum: 0, avg_wait_samples: 0, longest_max: null });
      row.completed = durs.length;
      row.completed_median_h = durs.length ? r1(durs[Math.floor(durs.length / 2)]) : null;
    }
    const keys = Object.keys(days).sort();
    for (const k of keys.slice(0, Math.max(0, keys.length - SERIES_MAX_DAYS))) delete days[k];
  }
  return out;
}

export interface SeriesPoint { day: string; waiting_avg: number | null; waiting_max: number | null; avg_wait_h: number | null; completed: number | null; completed_median_h: number | null }

/** Last `days` UTC days for one port, oldest first; a day with no live
 *  samples reports null (not zero) for the sampled fields. */
export function seriesForPort(series: AnchorageSeries, portId: string, nowMs: number, days = 30): SeriesPoint[] {
  const rows = series[portId] || {};
  const out: SeriesPoint[] = [];
  for (let i = days - 1; i >= 0; i--) {
    const day = dayOf(nowMs / 1000 - i * 86400);
    const r = rows[day];
    out.push({
      day,
      waiting_avg: r && r.samples ? r1(r.waiting_sum / r.samples) : null,
      waiting_max: r && r.samples ? r.waiting_max : null,
      avg_wait_h: r && r.avg_wait_samples ? r1(r.avg_wait_sum / r.avg_wait_samples) : null,
      completed: r?.completed ?? null,
      completed_median_h: r?.completed_median_h ?? null,
    });
  }
  return out;
}

// ── refresher + routes ──────────────────────────────────────────────────────

export const ANCHORAGE_SOURCE =
  "Waits: derived from our own AIS position archive (terrestrial receivers; began 2026-07-03). " +
  "Anchorage areas: NOAA Office of Coast Survey ENC Direct (ACHARE), public domain — not for navigation.";
export const ANCHORAGE_CAVEAT =
  "RAW counts from our own terrestrial-AIS archive, no predictive claim. Waits are lower bounds (a coverage gap > " +
  `${ANCHOR_RULE.maxGapHours} h ends a wait). A ship is counted at the port whose anchorage it sits in; which ` +
  "terminal it is bound for is not inferred — its own AIS destination is shown, or \"destination not reported\". " +
  "San Pedro Bay anchorages are charted closer to Long Beach and count there, not under Los Angeles. A charted " +
  "anchorage inside a port's 5 km dwell fence (e.g. Long Beach B, D, E) means a ship anchored there is ALSO in that " +
  "port's \"in port now\": the dwell rule does not separate anchor from berth.";

export function loadAnchorageAreas(raw: unknown = anchorageFile): AnchorageAreaDef[] {
  const areas = (raw as { areas?: unknown })?.areas;
  if (!Array.isArray(areas)) {
    console.error("[anchorage] anchorage areas missing — every port falls back to the radius rule");
    return [];
  }
  return areas as AnchorageAreaDef[];
}

export interface AnchoragePayload {
  kind: "raw"; generated_at: string; window_hours: number;
  rule: string; source: string; caveat: string;
  waiting_now: number; ports: Array<AnchoragePortStats & { series: SeriesPoint[] }>;
}

export async function computeAnchoragePayload(idx: AnchorageIndex, opts: { baseDir?: string; nowMs?: number; stateDir?: string; persist?: boolean } = {}):
    Promise<AnchoragePayload> {
  const now = opts.nowMs ?? Date.now();
  const waits = await foldAnchorWaitsAsync(idx, ANCHOR_RULE.windowHours, opts.baseDir, now);
  const stats = aggregateWaits(waits, idx, now);
  const dir = opts.stateDir || anchorageStateDir();
  const series = updateSeries(loadSeries(dir), stats, waits, now);
  const payload: AnchoragePayload = {
    kind: "raw", generated_at: new Date(now).toISOString(), window_hours: ANCHOR_RULE.windowHours,
    rule: ANCHOR_RULE_TEXT, source: ANCHORAGE_SOURCE, caveat: ANCHORAGE_CAVEAT,
    waiting_now: stats.reduce((s, p) => s + p.waiting_now, 0),
    ports: stats.map((s) => ({ ...s, series: seriesForPort(series, s.id, now) })),
  };
  if (opts.persist !== false) {
    try {
      writeJsonAtomic(path.join(dir, SERIES_FILE), series);
      writeJsonAtomic(path.join(dir, LATEST_FILE), payload);
    } catch (e) { console.error("[anchorage] state write:", (e as Error)?.message || e); }
  }
  return payload;
}

/** GeoJSON of the documented areas (served once per client, day-cacheable). */
export function anchorageAreasGeojson(areas: AnchorageAreaDef[]) {
  return {
    type: "FeatureCollection" as const,
    features: areas.map((a) => ({
      type: "Feature" as const, geometry: a.geometry,
      properties: { id: a.id, port_id: a.port_id, name: a.name || "Charted anchorage (unnamed)", source_date: a.source_date || null },
    })),
  };
}

type Guard = (name: string, cooldownMs: number, fn: () => Promise<void>) => Promise<{ ran: boolean; detail?: string }>;
interface RouteApp { get(path: string, h: (req: unknown, res: { set(k: string, v: string): unknown; json(b: unknown): unknown }) => void): unknown }

/** routes.ts calls this once: eager 10-min refresher (never per request) +
 *  two read-only routes. `guard` is crashSafeRefresh.guardedRefresh. */
export function registerPortAnchorage(app: RouteApp, ports: PortDef[], guard: Guard): void {
  const areas = loadAnchorageAreas();
  const idx = buildAnchorageIndex(ports, areas);
  let latest: AnchoragePayload | null = null;
  try { latest = JSON.parse(fs.readFileSync(path.join(anchorageStateDir(), LATEST_FILE), "utf8")); } catch { latest = null; }
  let running = false;
  const refresh = async () => {
    if (running) return;
    running = true;
    try {
      const r = await guard("portdwell-anchorage", 6 * 3600_000, async () => { latest = await computeAnchoragePayload(idx); });
      if (!r.ran) console.warn(`[anchorage] refresh deferred: ${r.detail}`);
    } catch (e) {
      console.error("[anchorage] refresh FAILED — serving the last good payload:", (e as Error)?.message || e);
    } finally { running = false; }
  };
  // offset from the port-dwell refresher so the two folds never start together
  setTimeout(() => { void refresh(); }, 90_000).unref?.();
  setInterval(() => { void refresh(); }, 10 * 60_000).unref?.();
  const areasFc = anchorageAreasGeojson(areas);
  app.get("/api/data/portdwell/anchorage", (_req, res) => {
    if (!latest) { res.json({ kind: "raw", warming_up: true, rule: ANCHOR_RULE_TEXT, note: "first archive scan in progress — retry shortly" }); return; }
    res.set("Cache-Control", "public, max-age=120");
    res.json(latest);
  });
  app.get("/api/data/portdwell/anchorage/areas", (_req, res) => {
    res.set("Cache-Control", "public, max-age=86400");
    res.json(areasFc);
  });
}
