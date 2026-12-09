/**
 * aircraftEntities.ts — aircraft entity-continuity spine v1 (GIP Part 3b;
 * BUILD ORDER 2 #1, 2026-07-05). Two halves:
 *
 * 1. ARCHIVED-HEX ENUMERATION: stream the aircraft position archive
 *    (gz-aware, never loads a file into memory) and reduce it to one row
 *    per distinct icao24 — first/last seen, point count, callsigns seen
 *    (capped), most recent type designator. This is the join key list the
 *    session-side FAA build script consumes; it is NOT the spine itself.
 *    The scan is expensive on a big archive, so it runs at most once per
 *    TTL window and is cached (stale served while a refresh runs).
 *
 * 2. SPINE SERVING: the committed derived artifact
 *    datacore/aircraft/entity_spine.json (built session-side by
 *    scripts/build_entity_spine.py from the FAA Releasable registry —
 *    ONLY archived hexes, never the full 300k-row dump) is served per-hex,
 *    merged with live archive stats when the cache is warm. Missing
 *    artifact degrades gracefully to spine: null on every hex.
 *
 * Every spine record carries the GIP evidence envelope: source, retrieved
 * date, and match basis (exact Mode S hex) — inferences carry evidence,
 * never bare facts.
 */
import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";
// [REPAIR 2026-07-05] The runtime Docker image copies dist/ but NOT
// datacore/ (frozen Dockerfile) — a bare cwd-relative disk read of the
// artifact returned null on Railway forever while working locally, so the
// artifact was bundled by static import. [A7 2026-11-03] At 3.9MB it was
// the largest thing in dist/index.cjs, parsed and held from boot; it is now
// a LAZY table (server/lazyAssets.ts): script/build.ts stages it into
// dist/datacore/, lazyAssets resolves that copy (cwd-independent, via the
// bundle's own directory) and parses it on first use. The chdir ratchet in
// aircraftEntities.test.ts still pins "serves with no datacore/ under cwd".
// The fp-based disk path below remains for tests only.
import { LAZY_TABLES } from "./lazyAssets";
import { passAircraftArchive, type ArchiveRecord } from "./aircraftArchivePass";

export interface HexSummary {
  i: string;            // icao24 (lowercase hex)
  n: number;            // archived points
  f: number;            // first seen (epoch s)
  l: number;            // last seen (epoch s)
  c?: string[];         // callsigns seen (max 5)
  ty?: string;          // most recent ICAO type designator, when broadcast
}

export interface SpineRecord {
  n_number: string;
  owner: string;
  registrant_type: string | null;
  mfr: string | null;
  model: string | null;
  year_mfr: number | null;
  cert_issue: string | null;
  expiration: string | null;
  evidence: { source: string; retrieved: string; match: string };
}

const CALLSIGN_CAP = 5;

/** Reduce one parsed archive record into the per-hex accumulator. A record
 *  without a string icao24 `i` or a numeric time `t` is skipped. */
export function foldRecord(acc: Map<string, HexSummary>, r: ArchiveRecord): void {
  if (!r || typeof r.i !== "string" || !r.i || typeof r.t !== "number") return;
  const t = r.t;
  const hex = r.i.toLowerCase();
  let s = acc.get(hex);
  if (!s) {
    s = { i: hex, n: 0, f: t, l: t };
    acc.set(hex, s);
  }
  s.n++;
  if (t < s.f) s.f = t;
  if (t > s.l) s.l = t;
  const c = r.c;
  if (typeof c === "string" && c) {
    if (!s.c) s.c = [];
    if (!s.c.includes(c) && s.c.length < CALLSIGN_CAP) s.c.push(c);
  }
  if (typeof r.ty === "string" && r.ty && t >= s.l) s.ty = r.ty;
}

/** Reduce one archive line into the per-hex accumulator. Exported for tests. */
export function foldLine(acc: Map<string, HexSummary>, line: string): void {
  let r: unknown;
  try { r = JSON.parse(line); } catch { return; }
  if (r && typeof r === "object") foldRecord(acc, r as ArchiveRecord);
}

/** The accumulator as the /hexes list: most-seen first. */
export function hexSummaries(acc: Map<string, HexSummary>): HexSummary[] {
  return Array.from(acc.values()).sort((a, b) => b.n - a.n);
}

/** Full scan of the aircraft archive -> per-hex summaries (one pass of its own;
 *  aircraftArchiveWarm.ts shares one pass with the fleet series instead). */
export async function distinctArchivedAircraft(base = archiveBaseDir()): Promise<HexSummary[]> {
  const acc = new Map<string, HexSummary>();
  await passAircraftArchive(base, [(r) => foldRecord(acc, r)]);
  return hexSummaries(acc);
}

// ── cached enumeration ──────────────────────────────────────────────────────
const TTL_MS = 6 * 60 * 60_000;
let cache: { at: number; hexes: HexSummary[] } | null = null;
let inflight: Promise<HexSummary[]> | null = null;

export async function archivedAircraftCached(base = archiveBaseDir(), nowMs = Date.now()): Promise<{ hexes: HexSummary[]; as_of: string }> {
  if (!cache || nowMs - cache.at > TTL_MS) {
    if (!inflight) {
      inflight = distinctArchivedAircraft(base).then((hexes) => {
        cache = { at: Date.now(), hexes };
        inflight = null;
        return hexes;
      });
    }
    if (!cache) await inflight; // first call waits; later calls serve stale
  }
  return { hexes: cache?.hexes ?? [], as_of: cache ? new Date(cache.at).toISOString() : "" };
}

/** The held list without ever starting a scan: null until a pass has
 *  installed one (2026-12-09: /api/data/aircraft/hexes answers 503 warming
 *  instead of waiting 26 s for the archive). */
export function peekAircraftHexes(): { hexes: HexSummary[]; as_of: string } | null {
  return cache ? { hexes: cache.hexes, as_of: new Date(cache.at).toISOString() } : null;
}

/** Install a list built by the shared pass (aircraftArchiveWarm.ts). */
export function installAircraftHexes(at: number, hexes: HexSummary[]): void {
  cache = { at, hexes };
}

export function _resetAircraftEntityCache() { cache = null; inflight = null; spine = undefined; }

// ── spine artifact ──────────────────────────────────────────────────────────
let spine: Record<string, SpineRecord> | null | undefined;

export function loadEntitySpine(fp?: string): Record<string, SpineRecord> | null {
  if (spine !== undefined) return spine;
  if (fp === undefined) {
    // production path: the staged artifact, read on first use (see import
    // note above). A missing/corrupt staged file degrades to spine: null on
    // every hex — the module's documented contract — but LOUDLY: lazyAssets
    // names the path it failed on, and silence is how the 2026-07-05 break
    // went unnoticed.
    try {
      const doc = LAZY_TABLES.entitySpine.get() as any;
      spine = doc?.entities && typeof doc.entities === "object" ? doc.entities : null;
    } catch (e: unknown) {
      console.error(`[aircraftEntities] entity spine unavailable — every hex resolves to null: ${e instanceof Error ? e.message : String(e)}`);
      spine = null;
    }
    return spine ?? null;
  }
  try {
    const doc = JSON.parse(fs.readFileSync(fp, "utf8"));
    spine = doc?.entities && typeof doc.entities === "object" ? doc.entities : null;
  } catch {
    spine = null; // missing/corrupt test file — every lookup degrades to null
  }
  return spine ?? null;
}

export function entityForHex(hex: string, fp?: string): SpineRecord | null {
  const s = loadEntitySpine(fp);
  if (!s) return null;
  return s[hex.toLowerCase()] || null;
}
