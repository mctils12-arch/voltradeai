/**
 * datacoreArchive.ts — the permanent position archive (SPINOUT-READY layer).
 *
 * ARCHIVE EVERYTHING (human directive 2026-07-03): every aircraft/vessel
 * position we ingest is recorded from day one — unrecorded days are
 * unrecoverable proprietary data. This module is pure data-layer: no trading
 * imports, no knowledge of trading logic (datacore boundary rules).
 *
 * Engineering:
 *  - Adaptive thinning: full resolution near strategic sites and for
 *    low-altitude flight / slow-or-maneuvering vessels; sparser sampling for
 *    oceanic/cruise traffic. Per-entity last-written timestamps enforce the
 *    cadence.
 *  - Storage: append-only JSONL, one file per UTC hour, on the Railway
 *    volume (/data/voltrade/datacore_archive; /tmp fallback locally).
 *  - Compression: files older than ~2h are gzipped in place.
 *  - Rollup: raw hours older than RAW_RETENTION_DAYS are summarized into
 *    per-entity daily track records (first/last/bbox/n + a coarse polyline),
 *    then the raw files are deleted.
 *  - Volume watch: stats() reports bytes/files so growth is observable
 *    (wishlist flag threshold; see research/wishlist.md).
 *
 * All functions take an optional baseDir for hermetic tests.
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import readline from "readline";
import { pipeline } from "stream/promises";
import { intentOf, IntentArchiveEncoder } from "./aircraftIntent";
import { registerHeapGauge } from "./heapDiag";
import { gunzipStream } from "./gunzipStream";
import { fromReceivers, hiddenVersion, lineFilter } from "./hiddenAircraft";

// 7 -> 30 (human directive 2026-08-11: "store all the data some how for up
// to a month for all planes... this should be for all thing track like
// boats plane"). Applies to every archive kind. Expected effect: raw
// (gzipped after ~2h) grows to roughly 4x the 7-day steady state; the
// global-scopes volume guard (1 GiB floor) pauses the fastest writer
// first, and the human's stated future direction is MORE storage, never
// offloading — so retention rises now and the guard is the safety.
// Rollup past this window still runs (coarse per-day polylines).
export const RAW_RETENTION_DAYS = 30;
export type ArchiveKind = "aircraft" | "vessels" | "trains";

// Strategic sites (lat, lon) — near these we keep full resolution. Loaded
// from the bundled datacore sites JSON at import time by the caller and
// passed in, to keep this module dependency-free and testable.
export interface SitePoint { lat: number; lon: number }

export interface AircraftPoint {
  icao24: string;
  callsign?: string;
  lat: number;
  lon: number;
  altitude_m: number | null;
  on_ground: boolean;
  velocity_ms: number | null;
  /** broadcast vertical rate, m/s (+ climbing), 0.1 precision. Archived since
   *  schema_version 5 (2026-11-16) — see aircraftKinematicFields. */
  vertical_rate_ms?: number | null;
  /** which broadcast rate vertical_rate_ms is, for rows that carry no parsed
   *  intent (a trace point, an OpenSky state): "baro" | "geom"; null/absent =
   *  the source was not told to us. readsb rows need not set it — the writer
   *  reads baro_rate/geom_rate from the row's parsed intent. */
  vertical_rate_source?: "baro" | "geom" | null;
  /** geometric (GNSS) altitude, m above the WGS84 ellipsoid, for rows that
   *  carry no parsed intent. readsb rows need not set it (same reason). */
  alt_geom_m?: number | null;
  heading: number | null;
  type?: string | null;      // ICAO type designator when the feed provides it
  category?: string | null;  // ADS-B emitter category when provided
  registration?: string | null; // tail number when broadcast (plane-tracking T1, 2026-08-08)
  // ── Navigation integrity / accuracy (readsb/tar1090 v2 broadcast/derived
  //    fields; GNSS-integrity passthrough 2026-08-11). NAMES THE OBSERVATION,
  //    not a cause: these record measured navigation-integrity/accuracy — low
  //    values have several candidate causes (RF interference, receiver
  //    geometry, avionics faults, coverage). Every field is NULLABLE and a
  //    reported 0 is a real category distinct from null (silence); the writer
  //    keeps that distinction. The archive never stored these before, so the
  //    series cannot be backfilled — capture starts now. ──
  nic?: number | null;       // Navigation Integrity Category (0 = unknown/no containment)
  nac_p?: number | null;     // Navigation Accuracy Category — position
  nac_v?: number | null;     // Navigation Accuracy Category — velocity
  sil?: number | null;       // Source Integrity Level
  sil_type?: string | null;  // SIL basis ("perhour" | "persample" | "unknown")
  rc?: number | null;        // Radius of Containment (m)
  gva?: number | null;       // Geometric Vertical Accuracy
  sda?: number | null;       // System Design Assurance
  nic_baro?: number | null;  // barometric-altitude integrity
  // ADS-B version (0/1/2) — the EQUIPAGE CONTROL. Older avionics report
  // lower integrity categories by design, so without this field archived
  // alongside, "low integrity" can never be separated from "old aircraft"
  // on historical rows. Live check that killed the confound: every degraded
  // Baltic row reported version 2, same as the healthy control population.
  adsb_version?: number | null;
  // ORIGIN discriminator (constraint: aircraft-broadcast vs ground-derived
  // must travel with the row). pos_type is the readsb position source:
  //   adsb_icao / adsb_icao_nt / adsr_icao / adsb_other = aircraft-broadcast
  //   mlat = ground-computed (multilateration);  tisb_* = ground-derived (TIS-B)
  //   mode_s = Mode-S (no ADS-B position). See ORIGIN_OF_POS_TYPE decode.
  pos_type?: string | null;
  mlat_fields?: string[] | null; // field names multilateration-derived (ground-computed), not broadcast
  tisb_fields?: string[] | null; // field names sourced from TIS-B (ground-derived)
  // Last-known-good position the feed still reports after a position-lock loss
  lkg_lat?: number | null;   // gpsOkLat
  lkg_lon?: number | null;   // gpsOkLon
  lkg_before?: number | null;// gpsOkBefore (seconds the LKG fix was last valid)
  seen_pos?: number | null;  // age (s) of the last position (feed seen_pos)
  // Provenance — which upstream served this row. Persisted as a real field so
  // an adsb.lol-only (ODbL) subset is a single filter and is provable; never
  // inferred later. adsblol | airplaneslive | adsbfi.
  provider?: string | null;
}

export type ArchiveOrigin = "broadcast" | "ground" | "mode_s" | "unknown";

/** ORIGIN decode for pos_type — the ONE place broadcast vs ground-derived is
 *  defined, so every API/export/UI reads the same table. "unknown" for an
 *  absent or unrecognised value (honest: never guessed). */
export function originOfPosType(posType: string | null | undefined): ArchiveOrigin {
  if (!posType) return "unknown";
  if (posType.startsWith("adsb") || posType.startsWith("adsr")) return "broadcast";
  if (posType === "mlat" || posType.startsWith("tisb")) return "ground";
  if (posType === "mode_s") return "mode_s";
  return "unknown";
}

/** Navigation-integrity / origin / provenance block for the aircraft archive
 *  JSONL. Short-key decode (single source of truth):
 *    ni nic · np nac_p · nv nac_v · si sil · st sil_type · rc rc · gv gva ·
 *    sd sda · nb nic_baro · av adsb_version (equipage control) · pt pos_type ·
 *    ml mlat-derived fields · tb tis-b fields · kla/klo last-known-good
 *    lat/lon · kb gpsOkBefore(s) · sp seen_pos age(s) · pv provider.
 *  NULL-IS-NOT-ZERO: every numeric uses a STRICT null check, so a reported 0
 *  is written as 0 and only a genuinely-absent field is omitted. NEVER
 *  `x || undefined` here — that would drop a real 0 and manufacture the exact
 *  integrity signal this archive exists to record. Empty mlat/tisb arrays are
 *  omitted (row-level origin already lives in pt); they carry meaning only
 *  when non-empty. */
export function aircraftIntegrityFields(p: AircraftPoint): Record<string, unknown> {
  const num = (x: number | null | undefined) => (x == null ? undefined : x);
  const arr = (x: string[] | null | undefined) => (x && x.length ? x : undefined);
  return {
    ni: num(p.nic), np: num(p.nac_p), nv: num(p.nac_v), si: num(p.sil),
    st: p.sil_type ?? undefined, rc: num(p.rc), gv: num(p.gva), sd: num(p.sda),
    nb: num(p.nic_baro), av: num(p.adsb_version), pt: p.pos_type ?? undefined,
    ml: arr(p.mlat_fields), tb: arr(p.tisb_fields),
    kla: num(p.lkg_lat), klo: num(p.lkg_lon), kb: num(p.lkg_before),
    sp: num(p.seen_pos), pv: p.provider ?? undefined,
  };
}

// ── KINEMATICS (schema_version 5, additive, 2026-11-16) ─────────────────────
// Owner request ("flown track at true altitude ... vertical rate, ground speed
// and heading for each position"). Checked on the live archive the same day:
// 99.6% of that day's sampled lines already carry the v4 `x` block, and x
// already holds the geometric altitude (ag, ft), the barometric altitude
// (ab, ft) and both broadcast vertical rates (br / gr, ft/min). So for those
// lines NOTHING new is written — readers decode x (aircraftTrackData.ts).
// The flat keys below exist for the lines x does not cover:
//   - lines written by archiveAircraftAt (trace backfill, the selected-
//     aircraft lane): they carry no x at all;
//   - rows whose feed sends a rate with no intent fields (OpenSky).
// Flat keys (written only when the value is known AND x does not carry it):
//   ag  geometric (GNSS) altitude, m above the WGS84 ellipsoid, rounded
//   vr  broadcast vertical rate, m/s to 0.1 (+ climbing); the feed's native
//       unit is ft/min (1 ft/min = 0.00508 m/s)
//   vs  which rate vr is: "b" barometric | "g" geometric; absent = not told
//   ak  which altitude `al` is: "b" barometric (pressure altitude) | "g"
//       geometric (no barometric was sent, so al fell back to GNSS); absent
//       = not recorded (every line before v5 without an x block)
//   ft  1 = `t` is the FIX'S OWN time (archiveAircraftAt lines). Absent = `t`
//       is our receive time; the fix is `sp` seconds older than that.
// Nothing is estimated here: every value is a broadcast measurement or
// absent. Old lines stay readable — every key is optional.
export function aircraftKinematicFields(p: AircraftPoint, hasIntentBlock: boolean): Record<string, unknown> {
  const v = intentOf(p)?.v;
  const out: Record<string, unknown> = {};
  const fin = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);
  const geomM = fin(p.alt_geom_m) ? Math.round(p.alt_geom_m)
    : v && v.alt_geom != null ? Math.round(v.alt_geom * 0.3048) : null;
  if (geomM != null && !(hasIntentBlock && v && v.alt_geom != null)) out.ag = geomM;
  if (!hasIntentBlock && v && p.altitude_m != null) {
    if (v.alt_baro != null) out.ak = "b";
    else if (v.alt_geom != null) out.ak = "g";
  }
  if (!(hasIntentBlock && v && (v.baro_rate != null || v.geom_rate != null))) {
    const fpm = v ? (v.baro_rate ?? v.geom_rate) : null;
    const ms = fpm != null ? Math.round(fpm * 0.0508) / 10
      : fin(p.vertical_rate_ms) ? Math.round(p.vertical_rate_ms * 10) / 10 : null;
    if (ms != null) {
      out.vr = ms;
      const src = v && v.baro_rate != null ? "b" : v && v.geom_rate != null ? "g"
        : p.vertical_rate_source === "baro" ? "b" : p.vertical_rate_source === "geom" ? "g" : null;
      if (src) out.vs = src;
    }
  }
  return out;
}

export interface VesselPoint {
  mmsi: string;
  name?: string;
  lat: number;
  lon: number;
  sog: number | null;        // knots
  cog: number | null;
  shiptype?: number | null;  // AIS ship-type code when broadcast
  destination?: string | null;
  /** AIS navigational status 0-14 (1 at anchor, 5 moored); 15 / absent = not
   *  defined. Archived as `ns` from 2026-12-16 (port anchorage waits). */
  nav_status?: number | null;
}

/** Only ITU-R M.1371 defined codes 0-14 are archived; 15 ("not defined")
 *  and anything else is left off the line rather than stored as a value. */
export function navStatusOrUndefined(v: number | null | undefined): number | undefined {
  return typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= 14 ? v : undefined;
}

export function archiveBaseDir(): string {
  const dataDir = process.env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp");
  return path.join(dataDir, "datacore_archive");
}

/**
 * Archive dirs holding FIRST-PARTY USER DATA, not datacore streams:
 * `waitlist` (raw signup emails — datacore/manifests/waitlist.json: "NEVER
 * exposed via any API") and `apiusage` (per-customer API metering). They
 * sit under archiveBaseDir() only because their writers reuse its
 * day-JSONL layout. The generic, disk-discovering surfaces below
 * (readArchiveDay / readArchiveDayEvenSample behind /api/diag/archive,
 * archiveStats behind the PUBLIC /api/data/archive/stats) never serve
 * them; platformStats.ts's OPERATIONAL_DIRS is this same set.
 * FOUND 2026-10-13 (human-directed session): /api/diag/archive?stream=
 * waitlist served the raw rows, with emails hidden only by sanitizeDiag's
 * regex (which passes e.g. a non-ASCII domain through unredacted), and
 * /api/data/archive/stats publicly listed waitlist's file count, bytes
 * and first/last signup day.
 */
export const PRIVATE_ARCHIVE_DIRS: ReadonlySet<string> = new Set(["waitlist", "apiusage"]);

/** True when `stream` resolves (under `base`) into a PRIVATE_ARCHIVE_DIRS
 *  dir — judged on the resolved path, not the raw string, so `./waitlist`,
 *  `waitlist/` or `x/../waitlist` can't slip past a caller's validation. */
export function isPrivateArchiveDir(base: string, stream: string): boolean {
  const top = path.relative(base, path.join(base, stream)).split(path.sep)[0];
  return PRIVATE_ARCHIVE_DIRS.has(top.toLowerCase());
}

/** Streams that share the hour-file layout without being a position kind
 *  (no thinning, no rollup, no cold tier: each owns its retention). */
export type HourFileStream = ArchiveKind | "flight_plan_versions";

/**
 * Streams whose rows are FAA-sourced and per aircraft. Each is read only by
 * its own module, which applies the FAA LADD privacy withholding aircraft by
 * aircraft (server/laddRegistry.ts); a row can belong to a LADD aircraft that
 * was not yet known to be one when it was written. The generic day readers
 * below (behind the token-gated /api/diag/archive) have no such check, so
 * they refuse these streams the same way they refuse the private dirs.
 */
export const LADD_GATED_ARCHIVE_DIRS: ReadonlySet<string> = new Set(["flight_plan_versions"]);

/** True when the generic day readers must not serve `stream`. */
export function isRefusedByGenericReaders(base: string, stream: string): boolean {
  if (isPrivateArchiveDir(base, stream)) return true;
  const top = path.relative(base, path.join(base, stream)).split(path.sep)[0];
  return LADD_GATED_ARCHIVE_DIRS.has(top.toLowerCase());
}

function hourFile(kind: HourFileStream, when: Date, base: string): string {
  const d = when.toISOString().slice(0, 13); // YYYY-MM-DDTHH
  return path.join(base, kind, `${d.replace("T", "-")}.jsonl`);
}

// ── adaptive thinning ────────────────────────────────────────────────────────
const kmBetween = (aLat: number, aLon: number, bLat: number, bLon: number) => {
  const R = 6371, dLat = ((bLat - aLat) * Math.PI) / 180, dLon = ((bLon - aLon) * Math.PI) / 180;
  const s = Math.sin(dLat / 2) ** 2 +
    Math.cos((aLat * Math.PI) / 180) * Math.cos((bLat * Math.PI) / 180) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(s));
};

export function nearAnySite(lat: number, lon: number, sites: SitePoint[], km = 150): boolean {
  return sites.some((s) => kmBetween(lat, lon, s.lat, s.lon) <= km);
}

/** Sampling interval (ms) for an aircraft point under adaptive thinning. */
export function aircraftIntervalMs(p: AircraftPoint, sites: SitePoint[]): number {
  if (p.on_ground) return 5 * 60_000;                       // ground: 5 min
  if (nearAnySite(p.lat, p.lon, sites)) return 30_000;      // near strategic sites: 30s
  if (p.altitude_m != null && p.altitude_m < 3000) return 60_000;   // low altitude: 1 min
  // oceanic/cruise 5min → 75s (2026-07-21, the twice-filed 3D-trail fix):
  // 5-min fixes at cruise ≈ 68-140km straight slabs in the curtain —
  // geometrically honest but visually broken at grazing angles (live
  // report). 75s ≈ 17-23km segments. Volume: ≤4× cruise rows, ≈ a few
  // MB/day gz per the filed build-first analysis; measurement-neutral
  // (raw fixes archived either way, only cadence changes).
  return 75_000;
}

/** Sampling interval (ms) for a vessel point under adaptive thinning. */
export function vesselIntervalMs(p: VesselPoint, sites: SitePoint[]): number {
  if (nearAnySite(p.lat, p.lon, sites, 80)) return 2 * 60_000;   // near ports/sites: 2 min
  if (p.sog != null && p.sog < 1) return 30 * 60_000;            // anchored: 30 min
  return 10 * 60_000;                                            // open water: 10 min
}

/** Sampling interval (ms) for a train point: fixed cadence — trains are
 *  few (hundreds, not 10k), slow relative to aircraft, and not near-site
 *  weighted (no rail strategic sites yet). 2 min balances track fidelity
 *  against volume. */
export function trainIntervalMs(): number {
  return 2 * 60_000;
}

// Per-entity last-write clock (in-memory; a restart just writes one extra
// sample per entity, which is harmless).
const lastWrite: Map<string, number> = new Map();

function shouldWrite(key: string, intervalMs: number, now: number): boolean {
  const last = lastWrite.get(key) || 0;
  if (now - last < intervalMs) return false;
  lastWrite.set(key, now);
  if (lastWrite.size > 100_000) lastWrite.clear(); // bound memory, worst case = extra samples
  return true;
}

// ── record-on-change (FLIGHT PROGRAM B1, 2026-09-28) ─────────────────────────
// The cadence thinning above keeps ONE fix per interval (75s at cruise). The
// viewport chain delivers a fresh fix every ~30s, so inside a turn or a
// climb the thinning DROPPED the fixes that carry the maneuver — a replayed
// 3D curtain cut every corner (a standard-rate turn is ~225° in 75s). The
// refinement: a fix is also kept, even inside the thinning interval, when
// it differs from the LAST KEPT fix of that entity by more than
// TURN_KEEP_DEG of track or ALT_KEEP_M (500 ft) of altitude, or flips
// on-ground state (takeoff/landing moment) — floored at CHANGE_MIN_GAP_MS
// so overlapping discs delivering the same instant can't double-write.
// Measurement-neutral: every kept line is a real broadcast fix, only which
// fixes survive changes; straight-and-level cruise volume is unchanged.
export const TURN_KEEP_DEG = 5;
export const ALT_KEEP_M = 152.4; // 500 ft
export const CHANGE_MIN_GAP_MS = 5_000;

export interface KeptFixState { h: number | null; al: number | null; g: boolean }

/** Pure: does fix p differ materially from the last KEPT fix? (no prior
 *  state → false: the cadence rule alone decides the first write). */
export function aircraftChangedSinceKept(prev: KeptFixState | undefined, p: AircraftPoint): boolean {
  if (!prev) return false;
  if (prev.g !== !!p.on_ground) return true;
  if (prev.h != null && p.heading != null && Number.isFinite(p.heading)) {
    let d = Math.abs(p.heading - prev.h) % 360;
    if (d > 180) d = 360 - d;
    if (d > TURN_KEEP_DEG) return true;
  }
  if (prev.al != null && p.altitude_m != null && Number.isFinite(p.altitude_m)
      && Math.abs(p.altitude_m - prev.al) > ALT_KEEP_M) return true;
  return false;
}

const lastKeptAircraft: Map<string, KeptFixState> = new Map();

// AIRCRAFT INTENT B (schema_version 4, additive, 2026-10-14): the `x` block
// — mode bits, selected/FMS altitude, QNH, derived state — delta-encoded per
// aircraft with a keyframe per hour file (format + decoder:
// aircraftIntent.ts IntentArchiveEncoder/IntentArchiveDecoder). Only the
// live writer below emits it; trace backfill lines carry none (x absent =
// "no intent information", never "unchanged").
let intentArchive = new IntentArchiveEncoder();
export function intentArchiveStats() { return intentArchive.stats(); }
/** test hook: fresh delta state (next lines keyframe) */
export function _resetIntentArchiveForTests(): void { intentArchive = new IntentArchiveEncoder(); }

// ── append ───────────────────────────────────────────────────────────────────
export function appendLines(kind: HourFileStream, lines: string[], base: string, now: Date) {
  if (!lines.length) return;
  const fp = hourFile(kind, now, base);
  fs.mkdirSync(path.dirname(fp), { recursive: true });
  fs.appendFileSync(fp, lines.join("\n") + "\n");
}

/** TRACE BACKFILL writer (2026-08-08, nonstop tracker phase 2): archive
 *  fixes that carry their OWN timestamps (a fetched day-trace spans many
 *  hours), bucketed into the correct hour files. Append-only like every
 *  other writer; caller is responsible for not re-writing ranges it already
 *  backfilled (read-side t-dedupe in aircraftTrips.fullTrackAsync makes
 *  accidental overlap harmless — same-second same-hex fixes collapse). */
/** ONE archive line for a fix stamped `tSec` (schema_version 5, no x block).
 *  `ownTime` true (the default) = tSec is the FIX'S OWN time and the line says
 *  so (ft: 1); false = tSec is our receive time (no ft; the fix is `sp`
 *  seconds older when sp is on the line). Shared by archiveAircraftAt (the
 *  hour files) and the tracked tails' permanent log (trackedPlaneLog.ts), so
 *  one reader (aircraftTrackData.fixFromLine) decodes both. */
export function aircraftFixLine(p: AircraftPoint & { tSec: number }, ownTime = true): string {
  return JSON.stringify({
    t: Math.floor(p.tSec), i: p.icao24, c: p.callsign || undefined,
    la: +p.lat.toFixed(4), lo: +p.lon.toFixed(4),
    al: p.altitude_m == null ? undefined : Math.round(p.altitude_m),
    g: p.on_ground || undefined,
    v: p.velocity_ms == null ? undefined : Math.round(p.velocity_ms),
    h: p.heading == null ? undefined : Math.round(p.heading),
    ty: p.type || undefined, ca: p.category || undefined,
    rg: p.registration || undefined,
    ...aircraftIntegrityFields(p),
    // kinematics + own-time marker (schema_version 5, additive, 2026-11-16):
    // these lines carry no x block, so the flat keys are their only record
    ...aircraftKinematicFields(p, false),
    ft: ownTime ? 1 : undefined,
  });
}

/** The aircraft archive is the public receivers' record: a row another source sent is never written,
 *  so whatever is built from it (tracks, day summaries, searches, exports) holds none (hiddenAircraft.ts). */
const receiverRow = (p: AircraftPoint): boolean => !p.provider || fromReceivers(p.provider);

export function archiveAircraftAt(
  fixes: Array<AircraftPoint & { tSec: number }>, baseDir?: string,
): number {
  const base = baseDir || archiveBaseDir();
  const byHour = new Map<string, string[]>();
  for (const p of fixes) {
    if (p.lat == null || p.lon == null || !p.icao24 || !Number.isFinite(p.tSec) || !receiverRow(p)) continue;
    const d = new Date(p.tSec * 1000);
    const key = d.toISOString().slice(0, 13);
    const line = aircraftFixLine(p);
    const arr = byHour.get(key) || [];
    arr.push(line);
    byHour.set(key, arr);
  }
  let n = 0;
  for (const [, lines] of Array.from(byHour.entries())) {
    try {
      const at = new Date(lines.length ? JSON.parse(lines[0]).t * 1000 : Date.now());
      appendLines("aircraft", lines, base, at);
      n += lines.length;
    } catch (e: any) {
      console.error("[archive] aircraft backfill append:", e?.message || e);
    }
  }
  return n;
}

export function archiveAircraft(points: AircraftPoint[], sites: SitePoint[],
                                baseDir?: string, nowMs?: number,
                                // tracked-plane poller (2026-08-08): override
                                // the adaptive thinning so a followed tail
                                // number keeps EVERY polled fix, ground taxi
                                // included — the human's "track all the data
                                // nonstop". Additive; undefined = unchanged.
                                intervalMsOverride?: number): number {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const t = Math.floor(now / 1000);
  const hourKey = new Date(now).toISOString().slice(0, 13); // the same hour file appendLines picks
  const lines: string[] = [];
  for (const p of points) {
    if (p.lat == null || p.lon == null || !p.icao24 || !receiverRow(p)) continue;
    const key = `a:${p.icao24}`;
    const cadence = intervalMsOverride ?? aircraftIntervalMs(p, sites);
    // record-on-change: a real turn/climb/ground-flip shortens the interval
    // to the CHANGE_MIN_GAP_MS floor (see aircraftChangedSinceKept)
    const changed = aircraftChangedSinceKept(lastKeptAircraft.get(key), p);
    if (!shouldWrite(key, changed ? Math.min(cadence, CHANGE_MIN_GAP_MS) : cadence, now)) continue;
    lastKeptAircraft.set(key, {
      h: p.heading != null && Number.isFinite(p.heading) ? p.heading : null,
      al: p.altitude_m != null && Number.isFinite(p.altitude_m) ? p.altitude_m : null,
      g: !!p.on_ground,
    });
    if (lastKeptAircraft.size > 100_000) lastKeptAircraft.clear(); // bound memory (same rule as lastWrite)
    const x = intentBlockFor(p, hourKey);
    lines.push(JSON.stringify({
      t, i: p.icao24, c: p.callsign || undefined,
      la: +p.lat.toFixed(4), lo: +p.lon.toFixed(4),
      al: p.altitude_m == null ? undefined : Math.round(p.altitude_m),
      g: p.on_ground || undefined,
      v: p.velocity_ms == null ? undefined : Math.round(p.velocity_ms),
      h: p.heading == null ? undefined : Math.round(p.heading),
      ty: p.type || undefined, ca: p.category || undefined,
      // rg added 2026-08-08 (schema_version 2, additive): tail-number search
      // over history needs the registration IN the archive — the FAA spine
      // only covers matched US hexes
      rg: p.registration || undefined,
      // integrity/origin/provenance (schema_version 3, additive, 2026-08-11)
      ...aircraftIntegrityFields(p),
      // kinematics x does not carry (schema_version 5, additive, 2026-11-16)
      ...aircraftKinematicFields(p, x !== undefined),
      // intent block (schema_version 4, additive, 2026-10-14; see above)
      x,
    }));
  }
  try { appendLines("aircraft", lines, base, new Date(now)); } catch (e: any) {
    console.error("[archive] aircraft append:", e?.message || e);
    return 0;
  }
  return lines.length;
}

function intentBlockFor(p: AircraftPoint, hourKey: string): Record<string, unknown> | undefined {
  const ip = intentOf(p);
  return (ip && intentArchive.block(p.icao24, ip.v, hourKey)) || undefined;
}

export function archiveVessels(points: VesselPoint[], sites: SitePoint[],
                               baseDir?: string, nowMs?: number): number {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const t = Math.floor(now / 1000);
  const lines: string[] = [];
  for (const p of points) {
    if (p.lat == null || p.lon == null || !p.mmsi) continue;
    if (!shouldWrite(`v:${p.mmsi}`, vesselIntervalMs(p, sites), now)) continue;
    lines.push(JSON.stringify({
      t, i: p.mmsi, c: p.name || undefined,
      la: +p.lat.toFixed(4), lo: +p.lon.toFixed(4),
      v: p.sog == null ? undefined : Math.round(p.sog * 10) / 10,
      h: p.cog == null ? undefined : Math.round(p.cog),
      st: p.shiptype ?? undefined, de: p.destination || undefined,
      ns: navStatusOrUndefined(p.nav_status),
    }));
  }
  try { appendLines("vessels", lines, base, new Date(now)); } catch (e: any) {
    console.error("[archive] vessels append:", e?.message || e);
    return 0;
  }
  return lines.length;
}

export interface TrainPoint {
  id: string;            // country-prefixed, e.g. "FI-62" / "NO-71-12"
  country: string;       // coverage tag shown on the map
  lat: number; lon: number;
  speed_kmh?: number | null;
  bearing?: number | null;
  label?: string | null; // train number / line ref
}

export function archiveTrains(points: TrainPoint[], baseDir?: string, nowMs?: number): number {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const t = Math.floor(now / 1000);
  const lines: string[] = [];
  for (const p of points) {
    if (p.lat == null || p.lon == null || !p.id) continue;
    if (!shouldWrite(`t:${p.id}`, trainIntervalMs(), now)) continue;
    lines.push(JSON.stringify({
      t, i: p.id, c: p.label || undefined, co: p.country,
      la: +p.lat.toFixed(4), lo: +p.lon.toFixed(4),
      v: p.speed_kmh == null ? undefined : Math.round(p.speed_kmh),
      h: p.bearing == null ? undefined : Math.round(p.bearing),
    }));
  }
  try { appendLines("trains", lines, base, new Date(now)); } catch (e: any) {
    console.error("[archive] trains append:", e?.message || e);
    return 0;
  }
  return lines.length;
}

// ── compression + rollup (maintenance; call periodically) ───────────────────
// ── a LATE raw file for an hour that is already compressed ─────────────────
// archiveAircraftAt writes each fix into the hour file of the fix's OWN time
// (the tracked tails' day-trace backfill; the selected-aircraft lane). When
// that hour is more than two hours old its YYYY-MM-DD-HH.jsonl.gz already
// exists, and a NEW YYYY-MM-DD-HH.jsonl appears beside it. Until 2026-11-16
// both compressors below then wrote the new file's gzip OVER the existing
// .gz: the whole hour, every aircraft in it, was replaced by the late lines
// (reproduced: an hour of 50 lines held 1 afterwards), and the changed file
// re-uploaded over the cold tier's copy. The async variant's failure path
// also unlinked `fp + ".gz"`, i.e. the existing good file. Now:
//   - an existing .gz is MERGED: its lines first, then the late ones;
//   - every .gz is written to `<name>.gz.tmp` and renamed into place, so a
//     failed or interrupted compression can only ever lose its own temp file;
//   - a merge that cannot be done safely (the existing .gz does not gunzip,
//     or is larger than LATE_HOUR_MERGE_MAX_GZ_BYTES) leaves BOTH files as
//     they are: the readers already scan .jsonl and .jsonl.gz.
/** an existing .gz larger than this is not merged in memory (both files stay) */
export const LATE_HOUR_MERGE_MAX_GZ_BYTES = 64 * 1024 * 1024;
const lateHourCounts = { merged: 0, left_beside: 0 };
/** late raw hour files merged into their existing .gz / left beside it, since boot */
export function lateHourMergeStats(): { merged: number; left_beside: number } { return { ...lateHourCounts }; }

/** existing lines first, then the late ones; a missing final newline never joins two lines */
export function mergedHourBody(existing: Buffer, late: Buffer): Buffer {
  const needNl = existing.length > 0 && existing[existing.length - 1] !== 0x0a;
  return needNl ? Buffer.concat([existing, Buffer.from("\n"), late]) : Buffer.concat([existing, late]);
}

function noteLeftBeside(fp: string, why: string): void {
  lateHourCounts.left_beside++;
  console.error(`[archive] late hour file ${path.basename(fp)} left beside its existing .gz (${why}); both are still read`);
}

export function compressOldHours(baseDir?: string, nowMs?: number, mergeMaxGzBytes = LATE_HOUR_MERGE_MAX_GZ_BYTES): number {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  let done = 0;
  for (const kind of ["aircraft", "vessels", "trains"] as const) {
    const dir = path.join(base, kind);
    if (!fs.existsSync(dir)) continue;
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      // file hour from name: YYYY-MM-DD-HH.jsonl
      const stamp = f.replace(".jsonl", "");
      const fileMs = Date.parse(`${stamp.slice(0, 10)}T${stamp.slice(11, 13)}:00:00Z`);
      if (!Number.isFinite(fileMs) || now - fileMs < 2 * 3600_000) continue;
      const fp = path.join(dir, f);
      const gzPath = fp + ".gz";
      const tmp = gzPath + ".tmp";
      try {
        let body = fs.readFileSync(fp);
        const late = fs.existsSync(gzPath);
        if (late) {
          if (fs.statSync(gzPath).size > mergeMaxGzBytes) { noteLeftBeside(fp, "the existing .gz is over the merge size limit"); continue; }
          let existing: Buffer;
          try { existing = zlib.gunzipSync(fs.readFileSync(gzPath)); } catch (e: unknown) {
            noteLeftBeside(fp, `the existing .gz does not gunzip: ${e instanceof Error ? e.message : String(e)}`);
            continue;
          }
          body = mergedHourBody(existing, body);
        }
        fs.writeFileSync(tmp, zlib.gzipSync(body));
        fs.renameSync(tmp, gzPath);
        fs.unlinkSync(fp);
        if (late) lateHourCounts.merged++;
        done++;
      } catch (e: any) {
        console.error("[archive] gzip:", e?.message || e);
        try { fs.unlinkSync(tmp); } catch (e2: unknown) { if ((e2 as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[archive] gzip temp cleanup:", e2); }
      }
    }
  }
  return done;
}

/**
 * PERF (session #2, user-reported freezes): the sync compressOldHours above
 * gzipSyncs a whole hour file (tens of MB) in one event-loop turn on a
 * 30-minute timer — a periodic multi-second stall for every response AND
 * the trading loop, with zero user interaction. This variant selects the
 * same files but compresses each via streamed pipeline (read→gzip→write in
 * chunks; the loop breathes), verifying the .gz landed before unlinking the
 * raw (a failed pipeline removes its partial .gz and KEEPS the raw — the
 * archive is never the casualty of a compression error). In-flight latch:
 * a run outliving the timer interval never overlaps itself. The tiny
 * both-files-exist read window (readers scan .jsonl and .jsonl.gz) also
 * existed on the sync path; duplicate trail points sort/round away.
 */
const gunzipAsync = (b: Buffer): Promise<Buffer> => new Promise((res, rej) => zlib.gunzip(b, (e, out) => (e ? rej(e) : res(out))));
const gzipAsync = (b: Buffer): Promise<Buffer> => new Promise((res, rej) => zlib.gzip(b, (e, out) => (e ? rej(e) : res(out))));
let compressInFlight = false;
export async function compressOldHoursAsync(baseDir?: string, nowMs?: number, mergeMaxGzBytes = LATE_HOUR_MERGE_MAX_GZ_BYTES): Promise<number> {
  if (compressInFlight) return 0;
  compressInFlight = true;
  try {
    const base = baseDir || archiveBaseDir();
    const now = nowMs ?? Date.now();
    let done = 0;
    for (const kind of ["aircraft", "vessels", "trains"] as const) {
      const dir = path.join(base, kind);
      if (!fs.existsSync(dir)) continue;
      let files: string[] = [];
      try { files = fs.readdirSync(dir); } catch { continue; }
      for (const f of files) {
        if (!f.endsWith(".jsonl")) continue;
        const stamp = f.replace(".jsonl", "");
        const fileMs = Date.parse(`${stamp.slice(0, 10)}T${stamp.slice(11, 13)}:00:00Z`);
        if (!Number.isFinite(fileMs) || now - fileMs < 2 * 3600_000) continue;
        const fp = path.join(dir, f);
        const gzPath = fp + ".gz";
        const tmp = gzPath + ".tmp";
        try {
          // a late raw file for an hour that is already compressed: merge, never overwrite (see above)
          const existingSize = await fs.promises.stat(gzPath).then((st) => st.size, () => null);
          if (existingSize != null) {
            if (existingSize > mergeMaxGzBytes) { noteLeftBeside(fp, "the existing .gz is over the merge size limit"); continue; }
            let existing: Buffer;
            try { existing = await gunzipAsync(await fs.promises.readFile(gzPath)); } catch (e: unknown) {
              noteLeftBeside(fp, `the existing .gz does not gunzip: ${e instanceof Error ? e.message : String(e)}`);
              continue;
            }
            await fs.promises.writeFile(tmp, await gzipAsync(mergedHourBody(existing, await fs.promises.readFile(fp))));
          } else {
            await pipeline(fs.createReadStream(fp), zlib.createGzip(), fs.createWriteStream(tmp));
          }
          await fs.promises.rename(tmp, gzPath);
          await fs.promises.unlink(fp);
          if (existingSize != null) lateHourCounts.merged++;
          done++;
        } catch (e: any) {
          console.error("[archive] gzip (async):", e?.message || e);
          // drop only this run's temp file; the raw file and any existing .gz stay
          await fs.promises.unlink(tmp).catch((e2: NodeJS.ErrnoException) => { if (e2?.code !== "ENOENT") console.error("[archive] gzip temp cleanup:", e2?.message || e2); });
        }
      }
    }
    return done;
  } finally {
    compressInFlight = false;
  }
}

/** Roll raw hours older than RAW_RETENTION_DAYS into per-entity daily track
 *  summaries, then delete the raw files. Summary: one JSON line per entity per
 *  day: {i, d, n, t0, t1, bbox, pl: coarse polyline (max ~50 pts)}. */
export function rollupOldDays(baseDir?: string, nowMs?: number): number {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const cutoff = now - RAW_RETENTION_DAYS * 86400_000;
  let rolled = 0;
  for (const kind of ["aircraft", "vessels", "trains"] as const) {
    const dir = path.join(base, kind);
    if (!fs.existsSync(dir)) continue;
    // group files by day
    const byDay: Record<string, string[]> = {};
    for (const f of fs.readdirSync(dir)) {
      const m = f.match(/^(\d{4}-\d{2}-\d{2})-\d{2}\.jsonl(\.gz)?$/);
      if (!m) continue;
      const dayMs = Date.parse(m[1] + "T00:00:00Z");
      if (dayMs >= cutoff) continue;
      (byDay[m[1]] ||= []).push(f);
    }
    for (const [day, files] of Object.entries(byDay)) {
      const tracks: RollupTracks = {};
      let allReadOk = true;
      for (const f of files) {
        try {
          const fp = path.join(dir, f);
          const raw = f.endsWith(".gz") ? zlib.gunzipSync(fs.readFileSync(fp)).toString() : fs.readFileSync(fp, "utf8");
          for (const line of raw.split("\n")) {
            if (!line) continue;
            accumulateTrackLine(tracks, line);
          }
        } catch (e: any) {
          console.error("[archive] rollup read:", e?.message || e);
          allReadOk = false;
        }
      }
      // An unreadable/corrupt hour file must never be silently discarded —
      // hold the WHOLE day back (no summary write, no deletion) and retry
      // next run rather than deleting raw data that was never actually
      // rolled into the summary (audit finding: rollup was previously
      // deleting every file in the day group unconditionally, including
      // ones that failed to read).
      if (!allReadOk) {
        console.error(`[archive] rollup: skipping ${kind}/${day} (unreadable file), retry next run`);
        continue;
      }
      const out = emitDaySummary(tracks, day);
      try {
        const tdir = path.join(base, kind + "_tracks");
        fs.mkdirSync(tdir, { recursive: true });
        fs.writeFileSync(path.join(tdir, `${day}.jsonl.gz`), zlib.gzipSync(out.join("\n") + "\n"));
        for (const f of files) fs.unlinkSync(path.join(dir, f));
        rolled++;
      } catch (e: any) { console.error("[archive] rollup write:", e?.message || e); }
    }
  }
  return rolled;
}

// Shared rollup internals — extracted so the sync path (tests, back-compat)
// and the streamed async path below are provably the same computation.
type RollupTracks = Record<string, { n: number; pv: Set<string>; t0: number; t1: number;
  minLa: number; maxLa: number; minLo: number; maxLo: number;
  pl: Array<[number, number, number]> }>;

function accumulateTrackLine(tracks: RollupTracks, line: string): void {
  let r: any; try { r = JSON.parse(line); } catch { return; }
  const tr = (tracks[r.i] ||= { n: 0, t0: r.t, t1: r.t, minLa: r.la, maxLa: r.la, minLo: r.lo, maxLo: r.lo, pl: [], pv: new Set() });
  tr.pv.add(typeof r.pv === "string" ? r.pv : r.ft === 1 ? "adsblol" : ""); // `ft` without a name: an adsb.lol day trace (trackedPlanes.ts until 2026-12-29)
  tr.n++; tr.t0 = Math.min(tr.t0, r.t); tr.t1 = Math.max(tr.t1, r.t);
  tr.minLa = Math.min(tr.minLa, r.la); tr.maxLa = Math.max(tr.maxLa, r.la);
  tr.minLo = Math.min(tr.minLo, r.lo); tr.maxLo = Math.max(tr.maxLo, r.lo);
  tr.pl.push([r.t, r.la, r.lo]);
}

function emitDaySummary(tracks: RollupTracks, day: string): string[] {
  const out: string[] = [];
  for (const [id, tr] of Object.entries(tracks)) {
    tr.pl.sort((a, b) => a[0] - b[0]);
    const step = Math.max(1, Math.floor(tr.pl.length / 50));
    const pl = tr.pl.filter((_, idx) => idx % step === 0).map(([, la, lo]) => [la, lo]);
    out.push(JSON.stringify({ i: id, d: day, n: tr.n, t0: tr.t0, t1: tr.t1,
      bbox: [tr.minLa, tr.minLo, tr.maxLa, tr.maxLo], pl,
      // the networks the day was made from; left out when a line did not name one
      ...(tr.pv.has("") ? {} : { pv: Array.from(tr.pv).sort() }) }));
  }
  return out;
}

/**
 * PERF (session #2): streamed rollup — the sync path above reads + parses
 * ENTIRE archived days (potentially hundreds of MB decompressed) in one
 * event-loop turn on a 6-hour timer. Same file selection, same accumulation
 * (shared helpers above), but hour files stream line-by-line so the loop
 * breathes; the summary write stays gzipSync (summaries are ~50 points per
 * entity — small). In-flight latch prevents self-overlap.
 */
let rollupInFlight = false;
export async function rollupOldDaysAsync(baseDir?: string, nowMs?: number): Promise<number> {
  if (rollupInFlight) return 0;
  rollupInFlight = true;
  try {
    const base = baseDir || archiveBaseDir();
    const now = nowMs ?? Date.now();
    const cutoff = now - RAW_RETENTION_DAYS * 86400_000;
    let rolled = 0;
    for (const kind of ["aircraft", "vessels", "trains"] as const) {
      const dir = path.join(base, kind);
      if (!fs.existsSync(dir)) continue;
      const byDay: Record<string, string[]> = {};
      let names: string[] = [];
      try { names = fs.readdirSync(dir); } catch { continue; }
      for (const f of names) {
        const m = f.match(/^(\d{4}-\d{2}-\d{2})-\d{2}\.jsonl(\.gz)?$/);
        if (!m) continue;
        const dayMs = Date.parse(m[1] + "T00:00:00Z");
        if (dayMs >= cutoff) continue;
        (byDay[m[1]] ||= []).push(f);
      }
      for (const [day, files] of Object.entries(byDay)) {
        const tracks: RollupTracks = {};
        let allReadOk = true;
        for (const f of files) {
          const ok = await streamJsonlLines(path.join(dir, f), f.endsWith(".gz"), (line) => accumulateTrackLine(tracks, line), { whole: true });
          if (!ok) allReadOk = false;
        }
        // Same fix as the sync path above: a file streamJsonlLines couldn't
        // read (corrupt gzip, vanished mid-scan) must hold the whole day
        // back instead of being deleted unrolled.
        if (!allReadOk) {
          console.error(`[archive] rollup (async): skipping ${kind}/${day} (unreadable file), retry next run`);
          continue;
        }
        const out = emitDaySummary(tracks, day);
        try {
          const tdir = path.join(base, kind + "_tracks");
          fs.mkdirSync(tdir, { recursive: true });
          fs.writeFileSync(path.join(tdir, `${day}.jsonl.gz`), zlib.gzipSync(out.join("\n") + "\n"));
          for (const f of files) fs.unlinkSync(path.join(dir, f));
          rolled++;
        } catch (e: any) { console.error("[archive] rollup write (async):", e?.message || e); }
      }
    }
    return rolled;
  } finally {
    rollupInFlight = false;
  }
}

/**
 * COLD TIER (2026-09-28, server/archiveOffload.ts): write ONE day's
 * `<kind>_tracks/<day>.jsonl.gz` summary from its raw hour files WITHOUT
 * deleting them — the exact summary rollupOldDaysAsync would write for that
 * day (same shared accumulate/emit helpers), produced early because the R2
 * hot-tier eviction removes a verified-offloaded day's local raw files
 * before RAW_RETENTION_DAYS, and the permanent per-day rollup must not lose
 * that day. Returns the basenames it read (every one streamed cleanly), or
 * null when any file failed — the caller MUST NOT delete on null (same
 * never-discard-unrolled rule as rollupOldDaysAsync). Additive: nothing
 * else calls this; rollupOldDaysAsync is unchanged.
 */
export async function rollupDayAsync(kind: ArchiveKind, day: string, baseDir?: string): Promise<string[] | null> {
  const base = baseDir || archiveBaseDir();
  const dir = path.join(base, kind);
  let names: string[] = [];
  try { names = fs.readdirSync(dir); } catch { return null; }
  const files = names.filter((f) => {
    const m = f.match(/^(\d{4}-\d{2}-\d{2})-\d{2}\.jsonl(\.gz)?$/);
    return !!m && m[1] === day;
  }).sort();
  if (!files.length) return [];
  const tracks: RollupTracks = {};
  for (const f of files) {
    const ok = await streamJsonlLines(path.join(dir, f), f.endsWith(".gz"), (line) => accumulateTrackLine(tracks, line), { whole: true });
    if (!ok) return null;
  }
  const out = emitDaySummary(tracks, day);
  try {
    const tdir = path.join(base, kind + "_tracks");
    fs.mkdirSync(tdir, { recursive: true });
    fs.writeFileSync(path.join(tdir, `${day}.jsonl.gz`), zlib.gzipSync(out.join("\n") + "\n"));
  } catch (e: unknown) {
    console.error("[archive] rollupDay write:", e instanceof Error ? e.message : e);
    return null;
  }
  return files;
}

/** Earliest raw hour file currently on disk for a kind (ms epoch of that
 *  hour's start), or null if the kind has no raw files at all.
 *
 *  WHY THIS EXISTS (2026-08-19 GATE-1 finding, port_dwell_maritime_transit):
 *  the `portdwell_window` diag probe (shipped 2026-08-18, v1.0.742) assumed
 *  the raw vessel archive covers its full history back to 2026-07-03 — false.
 *  RAW_RETENTION_DAYS was 7 (not 30) from 2026-07-03 until PR #760 widened it
 *  to 30 on 2026-08-11 (v1.0.654); every day already rolled into a coarse
 *  per-day summary (`<kind>_tracks/`, ~50 points/day) under the OLD 7-day
 *  rule before that date stays rolled forever — widening retention cannot
 *  un-delete raw hour files already folded into a summary and unlinked. In
 *  production this means, as of any "now", raw vessel data reliably exists
 *  only back to roughly `2026-08-11 minus 7 days` (~2026-08-04), not
 *  `2026-07-03` — a ~5-week gap between the archive's stated start and its
 *  actual raw-readable depth. Callers that query an arbitrary historical
 *  window (shadowFleet/portDwell readers only ever read `<kind>/` raw hours,
 *  never the `<kind>_tracks/` summaries — visit/gap detection needs raw
 *  per-fix cadence, a coarse polyline would silently fabricate wrong dwell
 *  times) MUST compare their window's start against this boundary and report
 *  the gap honestly instead of a bare zero that reads as "no activity". */
export function oldestRawHour(kind: ArchiveKind, baseDir?: string): number | null {
  const base = baseDir || archiveBaseDir();
  const dir = path.join(base, kind);
  let files: string[] = [];
  try { files = fs.readdirSync(dir); } catch { return null; }
  let oldest: number | null = null;
  for (const f of files) {
    const m = f.match(/^(\d{4}-\d{2}-\d{2})-(\d{2})\.jsonl(\.gz)?$/);
    if (!m) continue;
    const ms = Date.parse(`${m[1]}T${m[2]}:00:00Z`);
    if (!Number.isFinite(ms)) continue;
    if (oldest == null || ms < oldest) oldest = ms;
  }
  return oldest;
}

// ── reads ────────────────────────────────────────────────────────────────────
/** Recent trail for one entity from today's + yesterday's raw hours. */
export function recentTrack(kind: ArchiveKind, id: string,
                            baseDir?: string, nowMs?: number, maxPoints = 500): Array<{ t: number; la: number; lo: number; al?: number }> {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const dir = path.join(base, kind);
  if (!fs.existsSync(dir)) return [];
  const days = [new Date(now), new Date(now - 86400_000)].map((d) => d.toISOString().slice(0, 10));
  const pts: Array<{ t: number; la: number; lo: number; al?: number }> = [];
  for (const f of fs.readdirSync(dir).sort()) {
    if (!days.some((d) => f.startsWith(d))) continue;
    try {
      const fp = path.join(dir, f);
      const raw = f.endsWith(".gz") ? zlib.gunzipSync(fs.readFileSync(fp)).toString() : fs.readFileSync(fp, "utf8");
      const may = lineFilter(fp);
      for (const line of raw.split("\n")) {
        if (!line || (may && !may(line))) continue;
        try {
          const r = JSON.parse(line);
          if (r.i === id) pts.push({ t: r.t, la: r.la, lo: r.lo, al: r.al });
        } catch {}
      }
    } catch {}
  }
  pts.sort((a, b) => a.t - b.t);
  return pts.slice(-maxPoints);
}

/**
 * PERF (EARTH TWIN session #2, user-reported freezes): the sync recentTrack
 * above readFileSync+gunzipSync+JSON.parses up to 48 hour-files IN ONE EVENT-
 * LOOP TURN — a multi-second stall that freezes every concurrent response AND
 * the trading loop (one Node process; eventLoopLag.ts audits exactly this at
 * ≥500ms), and the /data client re-fires it every 30s while a detail card is
 * open. This variant returns IDENTICAL results but streams each file through
 * createGunzip+readline in chunks (the loop breathes between chunks) and
 * skips JSON.parse for the ~99% of lines that cannot contain the id (cheap
 * substring prefilter — a SUPERSET filter; matches still verify r.i === id,
 * so output is exactly the sync path's). Sync recentTrack stays for tests /
 * any caller that genuinely wants it.
 */
export async function recentTrackAsync(kind: ArchiveKind, id: string,
                                       baseDir?: string, nowMs?: number, maxPoints = 500): Promise<Array<{ t: number; la: number; lo: number; al?: number }>> {
  const base = baseDir || archiveBaseDir();
  const now = nowMs ?? Date.now();
  const dir = path.join(base, kind);
  if (!fs.existsSync(dir)) return [];
  const days = [new Date(now), new Date(now - 86400_000)].map((d) => d.toISOString().slice(0, 10));
  const pts: Array<{ t: number; la: number; lo: number; al?: number }> = [];
  let files: string[] = [];
  try { files = fs.readdirSync(dir).sort(); } catch { return []; }
  for (const f of files) {
    if (!days.some((d) => f.startsWith(d))) continue;
    await streamJsonlLines(path.join(dir, f), f.endsWith(".gz"), (line) => {
      if (!line.includes(id)) return; // prefilter: parse only candidate lines
      try {
        const r = JSON.parse(line);
        if (r.i === id) pts.push({ t: r.t, la: r.la, lo: r.lo, al: r.al });
      } catch {}
    });
  }
  pts.sort((a, b) => a.t - b.t);
  return pts.slice(-maxPoints);
}

/**
 * Stream a (possibly gzipped) JSONL file line-by-line, yielding to the event
 * loop between chunks. Event-based per file: stream errors (corrupt gz,
 * vanished file) bail that file only — mirrors the sync paths' per-file
 * try/catch. for-await is avoided deliberately: fs-stream errors don't
 * propagate through pipe() to the readline iterator and would crash the
 * process. Shared by recentTrackAsync + rollupOldDaysAsync.
 */
export function streamJsonlLines(fp: string, isGz: boolean, onLine: (line: string) => void, o: { whole?: boolean } = {}): Promise<boolean> {
  // a listed aircraft's lines of no known receiver are not read (hiddenAircraft.ts). `whole` is for
  // the writers that turn one of our files into another, which must not lose a line.
  const may = o.whole ? null : lineFilter(fp);
  return new Promise<boolean>((resolve) => {
    let src: fs.ReadStream;
    try { src = fs.createReadStream(fp); } catch { resolve(false); return; }
    // pipeline, never .pipe() (server/gunzipStream.ts): a failure of either stream destroys both and
    // reaches `input`'s 'error' (bail below); src keeps its own listener for the plain-file case
    const input = isGz ? gunzipStream(src) : src;
    const rl = readline.createInterface({ input, crlfDelay: Infinity });
    // Return value: true = the file streamed to completion with no error;
    // false = it bailed partway (corrupt/truncated gz, vanished file) — a
    // caller that deletes source files after reading MUST treat false as
    // "do not delete, this file was not fully accounted for" (see the
    // rollupOldDaysAsync fix this return value exists for).
    // resolve(false) BEFORE rl.close(): readline's close() emits its
    // 'close' event synchronously, so calling it first would let the
    // rl.on("close", ...) handler below win the promise with resolve(true)
    // — found via this fix's own regression test.
    const bail = () => { resolve(false); try { rl.close(); } catch {} };
    src.on("error", bail);
    if (input !== src) (input as NodeJS.ReadableStream).on("error", bail);
    // readline.Interface re-emits its input stream's 'error' on ITSELF too
    // (a separate EventEmitter emission from the input.on("error", ...)
    // above) — with no listener here, a corrupt/truncated .gz crashes the
    // WHOLE PROCESS (verified: this exact file's src/input guards do NOT
    // prevent it). Found 2026-07-22 while building an unrelated feature;
    // the same missing-rl-error-listener pattern was copy-pasted into 7
    // other files (aircraftEntities/fleetUtilization/gridStress/
    // platformStats/queryEngine/shadowFleet(x2)/siteTimeline) — fixed there
    // too, same PR.
    rl.on("error", bail);
    rl.on("line", (line) => { if (line && (!may || may(line))) onLine(line); });
    rl.on("close", () => resolve(true));
  });
}

// Short-TTL track cache: the /data client refreshes an open card's trail
// every 30s and users re-click the same entity — each was a full archive
// scan. FIFO-capped; injectable clock for tests.
const trackCache = new Map<string, { at: number; points: Array<{ t: number; la: number; lo: number; al?: number }> }>();
registerHeapGauge("datacoreArchive.trackCache", () => ({ entries: trackCache.size, cap: TRACK_CACHE_MAX })); // memory audit 2026-11-03 A0 (cap const declared later: read lazily)
const TRACK_CACHE_TTL_MS = 30_000;
const TRACK_CACHE_MAX = 64;

export async function recentTrackCached(kind: ArchiveKind, id: string,
                                        baseDir?: string, nowMs?: number): Promise<Array<{ t: number; la: number; lo: number; al?: number }>> {
  const now = nowMs ?? Date.now();
  const key = `${kind}:${id}:${baseDir ?? ""}:${hiddenVersion()}`;
  const hit = trackCache.get(key);
  if (hit && now - hit.at < TRACK_CACHE_TTL_MS) return hit.points;
  const points = await recentTrackAsync(kind, id, baseDir, nowMs);
  trackCache.set(key, { at: now, points });
  if (trackCache.size > TRACK_CACHE_MAX) {
    const oldest = trackCache.keys().next().value;
    if (oldest !== undefined) trackCache.delete(oldest);
  }
  return points;
}

/** Test seam: reset the track cache between hermetic cases. */
export function clearTrackCache(): void {
  trackCache.clear();
}

/**
 * List the archive files for one stream/day, covering BOTH file-naming
 * conventions already live in datacore/ (per each stream's manifest
 * "storage" field): day-granularity streams like usaspending write
 * `<dir>/YYYY-MM-DD.jsonl(.gz)` directly; position streams (aircraft/
 * vessels/trains) write hour files `<dir>/YYYY-MM-DD-HH.jsonl(.gz)`.
 * Detecting by what's actually on disk (rather than hardcoding a
 * per-stream naming table here) means a new stream needs zero changes
 * to this reader to become readable.
 */
export function archiveDayFiles(dir: string, day: string): string[] {
  const exact = [`${day}.jsonl`, `${day}.jsonl.gz`]
    .map((f) => path.join(dir, f)).filter((fp) => fs.existsSync(fp));
  if (exact.length) return exact;
  let names: string[] = [];
  try { names = fs.readdirSync(dir); } catch { return []; }
  return names.filter((f) => f.startsWith(day)).sort().map((f) => path.join(dir, f));
}

/**
 * Generic one-day archive read for ANY datacore stream (wishlist item
 * filed 2026-07-26: the USAspending gate-2 statistical test — award/mcap
 * ratio vs. 5-20d forward returns — has no way to read the multi-week
 * historical archive from outside the Railway volume; /api/diag/archive
 * in server/bot.ts is the read-only, token-gated surface this backs).
 * `stream` must already exist as a real archive directory (see the
 * caller's whitelist check) — this function itself does no path
 * validation beyond a plain path.join, so callers MUST reject anything
 * that isn't `^[a-z0-9_]+$` before reaching here.
 *
 * `rowFilter` (added 2026-08-21, same rationale as
 * readArchiveDayEvenSample's own rowFilter below): a single-file-per-day
 * GLOBAL-population stream (e.g. `fires` — NASA FIRMS is fetched over the
 * whole world, `FIRMS_AREA = "-180,-90,180,90"`) hits this reader's
 * `limit` (the diag probe caps it at 5,000) long before a busy day's file
 * ends — confirmed live: `/api/diag/archive?stream=fires&day=...` returns
 * `truncated:true` at the cap on every day checked. Without a filter, a
 * caller trying to isolate rows near a handful of facilities gets an
 * arbitrary FIRST-N-in-file-order slice of global detections, not a
 * representative one — the exact "row budget spent on rows that get
 * discarded downstream anyway" defect readArchiveDayEvenSample's own
 * comment already diagnosed for bbox-scoped hour-file queries. Applying
 * the filter INLINE, before a row counts against `limit`, means the
 * budget is spent entirely on rows that will actually be used, and
 * `truncated` keeps its honest meaning: "matching rows exist beyond what
 * was returned," not "many non-matching rows were scanned." Optional and
 * generic (a plain predicate) so this stays a no-op, zero-risk change for
 * every existing caller that doesn't pass one.
 */
export interface ArchiveBbox { lamin: number; lamax: number; lomin: number; lomax: number }

/**
 * Does an archive row fall inside `bbox`? Handles both shapes this archive
 * writes: point rows (top-level `lat`/`lon`, or the raw position streams'
 * short keys `la`/`lo`) and
 * ROLLUP-SUMMARY rows (`vessels_tracks`/`aircraft_tracks`/`trains_tracks` —
 * one row per entity per day, past RAW_RETENTION_DAYS, carrying a
 * `[minLa, minLo, maxLa, maxLo]` `bbox` array covering that whole day's
 * track instead of a single point — see rollupOldDaysAsync/emitDaySummary
 * above). A rollup row counts as a match on any bbox OVERLAP, not full
 * containment: the day's track may pass through the query box without
 * every point of it doing so, and this is a coarse day-level filter, not a
 * per-point one — callers needing per-point precision inside a matched day
 * still have to re-check the row's own `pl` polyline themselves.
 * ADDED 2026-09-02 (scheduled-routine PRODUCT session): the existing bbox
 * rowFilter callers built (readArchiveDay's `bbox` query param) only ever
 * checked `row.lat`/`row.lon`, which a rollup row doesn't carry — so a
 * bbox-scoped `stream=vessels_tracks` query silently matched ZERO rows
 * before this fix, forcing any port-scoped historical read to eat the
 * whole global per-day population against the 5000-row/day cap (the same
 * failure mode the 2026-08-21 bbox addition itself was built to fix for
 * `fires`, just not extended to rollup streams yet).
 */
export function rowInBbox(row: Record<string, unknown>, bbox: ArchiveBbox): boolean {
  const lat = Number(row.lat), lon = Number(row.lon);
  if (Number.isFinite(lat) && Number.isFinite(lon)) {
    return lat >= bbox.lamin && lat <= bbox.lamax && lon >= bbox.lomin && lon <= bbox.lomax;
  }
  // FIXED 2026-12-05: the raw POSITION streams (aircraft, vessels, trains)
  // write their point as the short keys `la`/`lo` (archiveAircraft /
  // archiveVessels), not `lat`/`lon`, so every bbox-scoped diag read of a
  // raw position stream matched ZERO rows (found probing chokepoints: eight
  // straits, zero ships, on a day the same boxes held 2-1,284 vessels in
  // the rollups). Strict number checks: an absent or null coordinate is not
  // a 0 and never matches.
  const la = row.la, lo = row.lo;
  if (typeof la === "number" && typeof lo === "number" && Number.isFinite(la) && Number.isFinite(lo)) {
    return la >= bbox.lamin && la <= bbox.lamax && lo >= bbox.lomin && lo <= bbox.lomax;
  }
  const rb = row.bbox;
  if (Array.isArray(rb) && rb.length === 4 && rb.every((n) => typeof n === "number" && Number.isFinite(n))) {
    const [minLa, minLo, maxLa, maxLo] = rb as number[];
    return maxLa >= bbox.lamin && minLa <= bbox.lamax && maxLo >= bbox.lomin && minLo <= bbox.lomax;
  }
  return false;
}

/**
 * COLD DAY FILES (2026-11-06, server/archivePermanentTier.ts): a day file
 * that now exists ONLY in the permanent R2 tier (its local copy was deleted
 * after a byte-for-byte read-back) is fetched through this source into a
 * local cache file and read by the same streamJsonlLines path. Consulted by
 * readArchiveDay only when the day has NO local file, so every local read is
 * unchanged. Boot wiring: archiveOffload.registerArchiveOffloadRoutes.
 */
export interface ColdDayFile { stream: string; file: string; bytes: number; lines: number | null }
export interface ColdDayFileSource {
  /** local cache paths of `stream`'s files for `day` held only in R2 ([] if none) */
  resolve(stream: string, day: string, signal?: AbortSignal): Promise<string[]>;
  /** every day file whose ONLY copy is now in R2 (local copy deleted after a
   *  read-back match; objects the last listing found missing are excluded) */
  heldOnlyInR2(): ColdDayFile[];
}
let coldDaySource: ColdDayFileSource | null = null;
export function setColdDayFileSource(src: ColdDayFileSource | null): void {
  coldDaySource = src;
}
/** ACCOUNTING (2026-11-06): the archive's own counters (platformStats'
 *  observations, the streams inventory's files/bytes) count these as held —
 *  moving a file to R2 is not losing it. [] without a cold source. */
export function coldDayFilesHeldInR2(): ColdDayFile[] {
  if (!coldDaySource) return [];
  try {
    return coldDaySource.heldOnlyInR2();
  } catch (e: unknown) {
    console.error("[archive] cold day files listing:", e instanceof Error ? e.message : e);
    return [];
  }
}

/** Local cache paths of `stream`'s day file(s) for `day` whose only copy is in
 *  the permanent R2 tier (2026-11-25: dtccSwaps' seen-ID rebuild reads its
 *  off-site days through this). [] when no cold source is wired, the day is
 *  not held off-site, or the fetch failed (the source logs why): a caller
 *  that KNOWS the day is off-site reads [] as "could not be read now". */
export async function coldDayFilePaths(stream: string, day: string, signal?: AbortSignal): Promise<string[]> {
  if (!coldDaySource) return [];
  try {
    return await coldDaySource.resolve(stream, day, signal);
  } catch (e: unknown) {
    console.error(`[archive] cold day read ${stream}/${day}:`, e instanceof Error ? e.message : e);
    return [];
  }
}

export async function readArchiveDay(
  stream: string, day: string, baseDir?: string, limit = 1000,
  rowFilter?: (row: Record<string, unknown>) => boolean,
): Promise<{ dir: string; files: string[]; rows: any[]; truncated: boolean } | null> {
  const base = baseDir || archiveBaseDir();
  // User-data dirs read exactly like a missing stream (null -> the diag
  // probe's 404), so the response is no existence oracle either.
  if (isRefusedByGenericReaders(base, stream)) return null;
  const dir = path.join(base, stream);
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) return null;
  let files = archiveDayFiles(dir, day);
  if (!files.length && coldDaySource) {
    try {
      files = await coldDaySource.resolve(stream, day);
    } catch (e: unknown) {
      console.error(`[archive] cold day read ${stream}/${day}:`, e instanceof Error ? e.message : e);
      files = [];
    }
  }
  const rows: any[] = [];
  let truncated = false;
  for (const fp of files) {
    if (rows.length >= limit) { truncated = true; break; }
    await streamJsonlLines(fp, fp.endsWith(".gz"), (line) => {
      if (rows.length >= limit) { truncated = true; return; }
      let row: Record<string, unknown>;
      try { row = JSON.parse(line); } catch { return; }
      if (rowFilter && !rowFilter(row)) return;
      rows.push(row);
    });
  }
  return { dir, files: files.map((f) => path.basename(f)), rows, truncated };
}

/**
 * Same contract as readArchiveDay, but for hour-granularity streams
 * (aircraft/vessels/trains) the row budget is spread EVENLY across the
 * day's hour files instead of exhausted file-by-file in chronological
 * order. FOUND 2026-08-12 (scheduled-routine PRODUCT session), diagnosing
 * why the GNSS-integrity Phase 4 gate-2 read (research/open_questions.md
 * item 1 of the 2026-08-11 Bilawal scan) returned zero cells for a Baltic
 * bbox despite a healthy global (no-bbox) read on the same day/limit:
 * readArchiveDay reads each stream's hour files IN ORDER and stops the
 * instant `rows.length >= limit` — so any limit smaller than a busy
 * feed's full-day row count silently degrades to "the first N hours of
 * UTC only" (hours 00-02ish at aircraft's real volume). A region whose
 * live local-daytime traffic falls in LATER UTC hours (Baltic ≈ UTC+2/3)
 * is then invisible to any bbox-scoped query, not because the signal
 * isn't there but because the reader never reached the hour files that
 * would contain it. Same bias applies, less visibly, to any unscoped
 * (global) query too — its cells silently describe a few early hours,
 * not the day. Spreading the budget per-file (perFileLimit =
 * ceil(limit/fileCount)) instead of per-day means every hour contributes
 * a bounded slice, so a bbox filter applied downstream (or any per-day
 * aggregate) sees a representative sample of the WHOLE day rather than
 * a truncated prefix of it. `truncated` now means "at least one hour's
 * own file exceeded its even share", a more honest signal than "we
 * stopped partway through the day".
 *
 * `rowFilter` (added 2026-08-12, same session, live follow-on): the FIRST
 * live Phase-4 run after the fix above still returned a near-empty Baltic
 * sample (20 broadcast/cruise rows vs. 3157 for a much larger US+Europe
 * control box, at the SAME row budget) — not starved by hour anymore, but
 * diluted by geography: a small bbox is a small fraction of GLOBAL
 * traffic, so most of the per-file budget was still being spent on rows
 * a downstream bbox filter (aggregateGnssIntegrity) would discard anyway.
 * `streamJsonlLines` already reads every line of every file regardless of
 * the budget (it never aborts a file early — see the loop below), so
 * applying the filter INLINE, before a row counts against `perFileLimit`,
 * costs no extra I/O and lets the same row budget go entirely to rows
 * that will actually be used. Optional and generic (a plain predicate,
 * not a bbox-specific type) so this reader stays reusable for any future
 * caller/stream.
 */
export async function readArchiveDayEvenSample(
  stream: string, day: string, baseDir?: string, limit = 20_000,
  rowFilter?: (row: any) => boolean,
): Promise<{ dir: string; files: string[]; rows: any[]; truncated: boolean } | null> {
  const base = baseDir || archiveBaseDir();
  if (isRefusedByGenericReaders(base, stream)) return null; // same rule as readArchiveDay
  const dir = path.join(base, stream);
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) return null;
  const files = archiveDayFiles(dir, day);
  if (!files.length) return { dir, files: [], rows: [], truncated: false };
  const perFileLimit = Math.max(1, Math.ceil(limit / files.length));
  const rows: any[] = [];
  let truncated = false;
  for (const fp of files) {
    let fileCount = 0;
    await streamJsonlLines(fp, fp.endsWith(".gz"), (line) => {
      if (fileCount >= perFileLimit) { truncated = true; return; }
      let row: any;
      try { row = JSON.parse(line); } catch { return; }
      if (rowFilter && !rowFilter(row)) return;
      rows.push(row);
      fileCount++;
    });
  }
  return { dir, files: files.map((f) => path.basename(f)), rows, truncated };
}

/**
 * Per-file embedded timestamp range: for each file, the min/max `t` (unix
 * seconds) actually present in its own rows, read via a full streaming pass
 * — deliberately NOT capped by any row `limit`, unlike readArchiveDay/
 * readArchiveDayEvenSample above. Built to close KNOWN BROKEN #37's own
 * filed NEXT step (research/open_questions.md, 2026-08-27): whether a
 * file's NAME (its hour bucket) matches the timestamps its rows actually
 * carry — a mismatch that a row-limited reader could hide entirely (a busy
 * early file could exhaust `limit` before a later, mismatched file is ever
 * opened). This makes that mismatch visible from a sandbox with no direct
 * Railway volume/shell access, one caller of `archiveDayFiles()`'s own file
 * list at a time. O(1) memory per file — only min/max/count are retained,
 * never the rows themselves.
 */
export async function archiveFileTimestampRanges(
  files: string[],
): Promise<Array<{ file: string; rows: number; minT: number | null; maxT: number | null }>> {
  const out: Array<{ file: string; rows: number; minT: number | null; maxT: number | null }> = [];
  for (const fp of files) {
    let rows = 0, minT: number | null = null, maxT: number | null = null;
    await streamJsonlLines(fp, fp.endsWith(".gz"), (line) => {
      let row: Record<string, unknown>;
      try { row = JSON.parse(line); } catch { return; }
      const t = Number((row as any).t);
      if (!Number.isFinite(t)) return;
      rows++;
      if (minT === null || t < minT) minT = t;
      if (maxT === null || t > maxT) maxT = t;
    });
    out.push({ file: path.basename(fp), rows, minT, maxT });
  }
  return out;
}

/**
 * The newest DATA file in an ascending-sorted directory listing. Archive
 * dirs also hold sentinels that sort AFTER date-named files ("backfill_done
 * .json", "_seen_ids_index.jsonl.gz", "ueimap.json" — digits sort before
 * letters/underscore), so a plain "last name" read reported the sentinel's
 * mtime as the stream's age: finrashortvol/griddemand/occvolume showed
 * "stale ~2300h" while holding data from two days ago (2026-10-11). Data
 * files are *.jsonl / *.jsonl.gz not starting with "_"; when a directory
 * has none (curated JSON-only dirs) the last name is returned unchanged.
 */
export function newestDataFile(sortedNames: readonly string[]): string | null {
  for (let i = sortedNames.length - 1; i >= 0; i--) {
    const n = sortedNames[i];
    if (!n.startsWith("_") && /\.jsonl(\.gz)?$/.test(n)) return n;
  }
  return sortedNames.length ? sortedNames[sortedNames.length - 1] : null;
}

export function archiveStats(baseDir?: string): any {
  const base = baseDir || archiveBaseDir();
  const out: any = { base, kinds: {} };
  // [REPAIR 2026-07-05, audit defect #3] Enumerate the archive from DISK
  // instead of a hardcoded kind list — the old six-kind list left fires,
  // filings, earnings8k, filings13f, fredmacro, optionchains, usaspending,
  // fda, usgswater, gdelt invisible to /api/data/archive/stats, making
  // the archive-gap rule ("gaps are findings") unenforceable for most of
  // the archive. The position kinds stay listed explicitly so they report
  // {files:0} even before their first write — a missing position archive
  // must be loud, not absent.
  const kinds = new Set<string>(["aircraft", "vessels", "trains", "aircraft_tracks", "vessels_tracks", "trains_tracks"]);
  try {
    for (const e of fs.readdirSync(base, { withFileTypes: true })) {
      // Served publicly (/api/data/archive/stats): user-data dirs' counts,
      // bytes and first/last day would disclose signup activity.
      if (e.isDirectory() && !PRIVATE_ARCHIVE_DIRS.has(e.name)) kinds.add(e.name);
    }
  } catch {}
  for (const kind of Array.from(kinds).sort()) {
    const dir = path.join(base, kind);
    if (!fs.existsSync(dir)) { out.kinds[kind] = { files: 0, bytes: 0 }; continue; }
    let bytes = 0, files = 0, oldest: string | null = null;
    const fileNames: string[] = [];
    const subdirs: string[] = [];
    for (const f of fs.readdirSync(dir).sort()) {
      const st = fs.statSync(path.join(dir, f));
      if (!st.isFile()) { if (st.isDirectory()) subdirs.push(f); continue; }
      files++; bytes += st.size;
      oldest = oldest || f; fileNames.push(f);
    }
    // A kind kept ONE DIRECTORY PER ENTITY (aircraft_tracked/<HEX>/YYYY-MM.jsonl,
    // 2026-11-17) has no file at its top level: its bytes are one level down
    // and were reported as 0. Counted only when the top level holds no file;
    // names are "<entity>/<file>", ordered by file name (= by month).
    if (!files) {
      const below: Array<{ name: string; file: string }> = [];
      for (const sub of subdirs) {
        let names: string[] = [];
        try { names = fs.readdirSync(path.join(dir, sub)); } catch (e: unknown) {
          console.error(`[archive] stats ${kind}/${sub}:`, e instanceof Error ? e.message : e);
        }
        for (const f of names) {
          let st: fs.Stats;
          try { st = fs.statSync(path.join(dir, sub, f)); } catch (e: unknown) {
            if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error(`[archive] stats ${kind}/${sub}/${f}:`, e instanceof Error ? e.message : e);
            continue; // gone between the listing and the stat
          }
          if (!st.isFile()) continue;
          files++; bytes += st.size;
          below.push({ name: `${sub}/${f}`, file: f });
        }
      }
      below.sort((a, b) => a.file.localeCompare(b.file) || a.name.localeCompare(b.name));
      for (const b of below) fileNames.push(b.name);
      oldest = fileNames[0] ?? null;
    }
    const newest = newestDataFile(fileNames);
    out.kinds[kind] = { files, bytes, oldest, newest };
  }
  out.totalBytes = Object.values(out.kinds).reduce((s: number, k: any) => s + k.bytes, 0);
  return out;
}
