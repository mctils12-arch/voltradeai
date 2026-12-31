/**
 * glmLightning.ts — GOES Geostationary Lightning Mapper (GLM) flashes for the
 * /data `lightning` layer (RAW overlay, display-only; 2026-12-16).
 *
 * Source: NOAA's public GOES buckets on AWS (NOAA Open Data Dissemination,
 * keyless, US government public domain): GLM-L2-LCFA netCDF-4 files, one per
 * 20 s per satellite, from GOES-East (GOES-19, noaa-goes19) and GOES-West
 * (GOES-18, noaa-goes18) — the two operational GLMs (both buckets checked live
 * 2026-12-16; GOES-16/17 buckets hold no current GLM files).
 *
 * Pipeline (one per SERVER, never per visitor): while anyone has asked in the
 * last IDLE_STOP_MS, poll every POLL_MS → list each bucket's current hour →
 * download files not yet read (start time inside the window) → decode them in
 * one `python3 glm_lightning.py` run (h5py; CF unpacking documented there) →
 * keep a rolling WINDOW_MS of flashes in memory, capped at STORE_CAP (oldest
 * dropped first, counted). Idle = no polling, no downloads.
 *
 * Honesty carried in every response:
 *   - latency: each file's own end time and creation stamp (the key's _c field)
 *     vs. when we read it — NOAA's ~20 s product latency plus our poll;
 *   - coverage: each satellite's field-of-view bounds as the file publishes
 *     them (a bounding box; NOAA states coverage to ~52-54° latitude) — no
 *     flash outside it is a gap in coverage, not an absence of lightning;
 *   - the two GLMs overlap over the central Pacific/western Americas; a flash
 *     both saw appears twice (one per satellite, each card names it) — not
 *     deduplicated, never merged by guess;
 *   - "cloud height": GLM measures no altitude. Its positions are navigated to
 *     an assumed lightning ellipsoid 14 km above the equator and 6 km above
 *     the poles; that nominal height is what the layer states.
 *
 * Boundary: no imports from trading logic.
 */

import fs from "fs";
import os from "os";
import path from "path";
import { execFile } from "child_process";
import { parseBbox, inBbox } from "./viewport";

export interface GlmSat { code: number; bucket: string; slot: string }
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));
export const GLM_SATS: readonly GlmSat[] = [
  { code: 19, bucket: "noaa-goes19", slot: "GOES-East" },
  { code: 18, bucket: "noaa-goes18", slot: "GOES-West" },
];

export const POLL_MS = 60_000;
export const WINDOW_MS = 15 * 60_000;
/** First poll after idle reads only this much back (keeps a cold start to ~9 files per satellite). */
export const BACKFILL_MS = 3 * 60_000;
export const IDLE_STOP_MS = 10 * 60_000;
export const STORE_CAP = 60_000;
/** Law IV serve cap: newest flashes first above it; the response states the cut. */
export const SERVE_CAP = 12_000;
const MAX_FILES_PER_POLL = 24; // per satellite; a backlog larger than this is read over later polls
const DL_TIMEOUT_MS = 20_000;
const DECODE_TIMEOUT_MS = 45_000;
/** GLM lightning ellipsoid (navigation assumption; Virts & Koshak 2020, GOES-R PUG). */
export const LIGHTNING_ELLIPSOID_KM = { equator: 14, pole: 6 };

/** Flash row as served: [t_ms, lat, lon, energy_fJ|null, area_km2|null, qf|null, sat]. */
export type FlashRow = [number, number, number, number | null, number | null, number | null, number];

export interface GlmKey { key: string; startMs: number; endMs: number; createdMs: number; sat: number }

/** "OR_GLM-L2-LCFA_G19_s20263500800000_e20263500800200_c20263500800220.nc" → times (UTC ms). */
export function parseGlmKey(key: string): GlmKey | null {
  const m = /OR_GLM-L2-LCFA_G(\d{2})_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_c(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)\.nc$/.exec(key);
  if (!m) return null;
  const t = (y: string, doy: string, h: string, mi: string, s: string, tenth: string) =>
    Date.UTC(Number(y), 0, 1, Number(h), Number(mi), Number(s), Number(tenth) * 100) + (Number(doy) - 1) * 86_400_000;
  return {
    key, sat: Number(m[1]),
    startMs: t(m[2], m[3], m[4], m[5], m[6], m[7]),
    endMs: t(m[8], m[9], m[10], m[11], m[12], m[13]),
    createdMs: t(m[14], m[15], m[16], m[17], m[18], m[19]),
  };
}

/** The S3 prefix for the hour containing `ms`: GLM-L2-LCFA/YYYY/DDD/HH/. */
export function hourPrefix(ms: number): string {
  const d = new Date(ms);
  const y = d.getUTCFullYear();
  const doy = Math.floor((Date.UTC(y, d.getUTCMonth(), d.getUTCDate()) - Date.UTC(y, 0, 1)) / 86_400_000) + 1;
  return `GLM-L2-LCFA/${y}/${String(doy).padStart(3, "0")}/${String(d.getUTCHours()).padStart(2, "0")}/`;
}

export function listUrl(bucket: string, prefix: string): string {
  return `https://${bucket}.s3.amazonaws.com/?list-type=2&prefix=${encodeURIComponent(prefix)}&max-keys=1000`;
}

export function parseListing(xml: string): string[] {
  const out: string[] = [];
  const re = /<Key>([^<]+)<\/Key>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(xml))) out.push(m[1]);
  return out;
}

/** Files to read this poll: start inside [sinceMs, ∞), not already read; oldest first, at most `max`. */
export function selectNew(keys: string[], seen: Set<string>, sinceMs: number, max = MAX_FILES_PER_POLL): GlmKey[] {
  return keys.map(parseGlmKey).filter((k): k is GlmKey => !!k && k.startMs >= sinceMs && !seen.has(k.key))
    .sort((a, b) => a.startMs - b.startMs).slice(-max);
}

// ── state ────────────────────────────────────────────────────────────────────

export interface SatState {
  code: number; slot: string;
  sub_lon: number | null; fov: [number, number, number, number] | null;
  last_file_end: number | null; last_file_created: number | null; last_read_at: number | null;
  files_read: number; files_failed: number; last_error: string | null;
}

interface State {
  flashes: FlashRow[];
  seen: Set<string>;
  sats: Map<number, SatState>;
  dropped_over_cap: number;
  last_poll_at: number | null;
  last_poll_error: string | null;
  decoder_error: string | null;
}

function freshState(): State {
  return {
    flashes: [], seen: new Set(), dropped_over_cap: 0, last_poll_at: null, last_poll_error: null, decoder_error: null,
    sats: new Map(GLM_SATS.map((s) => [s.code, {
      code: s.code, slot: s.slot, sub_lon: null, fov: null, last_file_end: null, last_file_created: null,
      last_read_at: null, files_read: 0, files_failed: 0, last_error: null,
    }])),
  };
}
let state: State = freshState();
let lastRequestAt = 0;
let timer: NodeJS.Timeout | null = null;
let polling: Promise<void> | null = null;

export function _resetGlmForTests(): void {
  if (timer) clearInterval(timer);
  timer = null; polling = null; lastRequestAt = 0; state = freshState();
}
/** the freshness table's view (liveFeedSources.ts): when it was last read for a viewer */
export function glmFact(): { okMs: number | null; error: string | null; triedMs: number | null } {
  return { okMs: state.last_poll_error ? null : state.last_poll_at, error: state.last_poll_error, triedMs: state.last_poll_at };
}
export function _glmStateForTests(): State { return state; }

/** Merge decoded rows into the rolling window: drop rows older than the window,
 *  then the oldest beyond STORE_CAP (counted, never silent). Sorted by time. */
export function mergeFlashes(cur: FlashRow[], add: FlashRow[], nowMs: number, windowMs = WINDOW_MS, cap = STORE_CAP): { rows: FlashRow[]; dropped: number } {
  const cutoff = nowMs - windowMs;
  const rows = cur.concat(add).filter((r) => r[0] >= cutoff).sort((a, b) => a[0] - b[0]);
  const dropped = Math.max(0, rows.length - cap);
  return { rows: dropped ? rows.slice(dropped) : rows, dropped };
}

// ── fetch + decode ───────────────────────────────────────────────────────────

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string>; arrayBuffer(): Promise<ArrayBuffer> }>;
export type DecodeFn = (files: string[]) => Promise<{ files: Array<{ file: string; sub_lon: number | null; fov: number[] | null; flashes: number; error: string | null }>; flashes: FlashRow[] }>;

export const GLM_DECODER = path.resolve(process.cwd(), "glm_lightning.py");

export const pythonDecode: DecodeFn = (files) => new Promise((resolve, reject) => {
  execFile("python3", [GLM_DECODER, ...files], { timeout: DECODE_TIMEOUT_MS, maxBuffer: 64 * 1024 * 1024, killSignal: "SIGKILL" },
    (err, stdout, stderr) => {
      if (err) { reject(new Error(`glm decoder: ${String(stderr || err.message).trim().split("\n").slice(-1)[0]}`)); return; }
      try { resolve(JSON.parse(stdout)); } catch (e) { reject(new Error(`glm decoder output: ${errMsg(e)}`)); }
    });
});

export async function pollOnce(fetchImpl: FetchFn = fetch, decode: DecodeFn = pythonDecode, nowMs: number = Date.now(), tmpRoot: string = os.tmpdir()): Promise<void> {
  const dir = fs.mkdtempSync(path.join(tmpRoot, "glm-"));
  try {
    const since = state.last_poll_at == null || nowMs - state.last_poll_at > IDLE_STOP_MS ? nowMs - BACKFILL_MS : nowMs - WINDOW_MS;
    const jobs: Array<{ k: GlmKey; sat: SatState; file: string }> = [];
    for (const s of GLM_SATS) {
      const st = state.sats.get(s.code)!;
      try {
        const prefixes = Array.from(new Set([hourPrefix(since), hourPrefix(nowMs)]));
        const keys: string[] = [];
        for (const p of prefixes) {
          const r = await fetchImpl(listUrl(s.bucket, p), { signal: AbortSignal.timeout(DL_TIMEOUT_MS) });
          if (!r.ok) throw new Error(`list ${s.bucket} HTTP ${r.status}`);
          keys.push(...parseListing(await r.text()));
        }
        for (const k of selectNew(Array.from(new Set(keys)), state.seen, since)) {
          const r = await fetchImpl(`https://${s.bucket}.s3.amazonaws.com/${k.key}`, { signal: AbortSignal.timeout(DL_TIMEOUT_MS) });
          if (!r.ok) { st.files_failed++; st.last_error = `get HTTP ${r.status}`; continue; }
          const file = path.join(dir, path.basename(k.key));
          fs.writeFileSync(file, Buffer.from(await r.arrayBuffer()));
          jobs.push({ k, sat: st, file });
        }
      } catch (e) {
        st.last_error = errMsg(e);
        console.error(`[datacore] GLM lightning ${s.slot}: ${st.last_error}`);
      }
    }
    if (jobs.length) {
      try {
        const out = await decode(jobs.map((j) => j.file));
        state.decoder_error = null;
        const byFile = new Map(out.files.map((f) => [f.file, f]));
        for (const j of jobs) {
          const f = byFile.get(path.basename(j.file));
          state.seen.add(j.k.key);
          if (!f || f.error) { j.sat.files_failed++; j.sat.last_error = f?.error || "not decoded"; continue; }
          j.sat.files_read++;
          j.sat.last_read_at = nowMs;
          if (j.sat.last_file_end == null || j.k.endMs > j.sat.last_file_end) {
            j.sat.last_file_end = j.k.endMs; j.sat.last_file_created = j.k.createdMs;
          }
          if (f.sub_lon != null) j.sat.sub_lon = Math.round(f.sub_lon * 10) / 10;
          if (f.fov && f.fov.length === 4) j.sat.fov = f.fov.map((v) => Math.round(v * 10) / 10) as [number, number, number, number];
        }
        const merged = mergeFlashes(state.flashes, out.flashes, nowMs);
        state.flashes = merged.rows;
        state.dropped_over_cap += merged.dropped;
      } catch (e) {
        // LOUD (Law V): the layer says the decoder is down instead of showing an empty sky.
        // The files are marked read so a broken decoder does not re-download them every minute.
        for (const j of jobs) { state.seen.add(j.k.key); j.sat.files_failed++; }
        state.decoder_error = errMsg(e);
        console.error(`[datacore] GLM lightning decode failed: ${state.decoder_error}`);
      }
    } else {
      state.flashes = mergeFlashes(state.flashes, [], nowMs).rows;
    }
    // forget seen keys that left the window (the set stays bounded)
    for (const k of Array.from(state.seen)) {
      const p = parseGlmKey(k);
      if (!p || p.startMs < nowMs - WINDOW_MS - 3_600_000) state.seen.delete(k);
    }
    state.last_poll_at = nowMs;
    state.last_poll_error = null;
  } catch (e) {
    state.last_poll_error = errMsg(e);
    console.error(`[datacore] GLM lightning poll: ${state.last_poll_error}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

/** Mark demand; start the shared poll loop if idle; it stops itself after IDLE_STOP_MS without requests. */
export function touchGlm(nowMs: number = Date.now(), fetchImpl: FetchFn = fetch, decode: DecodeFn = pythonDecode): Promise<void> | null {
  lastRequestAt = nowMs;
  const run = () => {
    if (polling) return polling;
    polling = pollOnce(fetchImpl, decode).finally(() => { polling = null; });
    return polling;
  };
  if (!timer) {
    timer = setInterval(() => {
      if (Date.now() - lastRequestAt > IDLE_STOP_MS) { if (timer) clearInterval(timer); timer = null; return; }
      run();
    }, POLL_MS);
    timer.unref?.();
    return run();
  }
  return polling;
}

// ── serve ────────────────────────────────────────────────────────────────────

export function nominalCloudKm(lat: number): number {
  // the ellipsoid's height above the Earth ellipsoid, interpolated on latitude (cos²/sin²)
  const r = (lat * Math.PI) / 180;
  return LIGHTNING_ELLIPSOID_KM.equator * Math.cos(r) ** 2 + LIGHTNING_ELLIPSOID_KM.pole * Math.sin(r) ** 2;
}

export interface LightningServed {
  kind: "raw"; source: string; warming_up: boolean; poll_ms: number; window_s: number;
  last_poll_at: number | null; poll_error: string | null; decoder_error: string | null;
  total: number; dropped_over_cap: number; count: number; count_in_view?: number; capped?: boolean; count_before_cap?: number;
  nominal_altitude: { equator: number; pole: number; note: string };
  sats: Array<SatState & { file_latency_s: number | null; newest_age_s: number | null }>;
  fields: string[]; flashes: FlashRow[];
}

export function buildLightningResponse(s: State, bboxStr: unknown, nowMs: number = Date.now(), cap = SERVE_CAP): LightningServed {
  const view = parseBbox(bboxStr);
  let rows = view ? s.flashes.filter((r) => inBbox(r[2], r[1], view)) : s.flashes;
  const inView = rows.length;
  if (rows.length > cap) rows = rows.slice(rows.length - cap); // newest kept (sorted ascending)
  const sats = Array.from(s.sats.values()).map((x) => ({
    ...x,
    file_latency_s: x.last_file_end != null && x.last_file_created != null ? Math.round((x.last_file_created - x.last_file_end) / 1000) : null,
    newest_age_s: x.last_file_end != null ? Math.round((nowMs - x.last_file_end) / 1000) : null,
  }));
  return {
    kind: "raw",
    source: "NOAA GOES-R GLM L2 LCFA (GOES-19 East, GOES-18 West) via NOAA Open Data on AWS",
    warming_up: s.last_poll_at == null,
    poll_ms: POLL_MS, window_s: WINDOW_MS / 1000,
    last_poll_at: s.last_poll_at, poll_error: s.last_poll_error, decoder_error: s.decoder_error,
    total: s.flashes.length, dropped_over_cap: s.dropped_over_cap,
    count: rows.length,
    ...(view ? { count_in_view: inView } : {}),
    ...(rows.length < inView ? { capped: true, count_before_cap: inView } : {}),
    nominal_altitude: { ...LIGHTNING_ELLIPSOID_KM, note: "GLM lightning ellipsoid used to navigate flash positions; assumed, not measured" },
    sats,
    fields: ["t_ms", "lat", "lon", "energy_fJ", "area_km2", "quality_flag", "sat"],
    flashes: rows,
  };
}

interface RouteRes { set(k: string, v: string): unknown; json(body: unknown): unknown; status(code: number): RouteRes }
export function registerLightningRoutes(app: { get: (p: string, h: (req: { query?: Record<string, unknown> }, res: RouteRes) => void) => void }): void {
  app.get("/api/data/lightning", async (req, res) => {
    try {
      const first = touchGlm();
      // a cold start waits for its first poll (bounded) so first paint has data
      if (state.last_poll_at == null && first) await Promise.race([first, new Promise((r) => setTimeout(r, 25_000))]);
      res.set("Cache-Control", "no-store");
      res.json(buildLightningResponse(state, req.query?.bbox));
    } catch (e) {
      console.error("[datacore] lightning route:", errMsg(e));
      res.status(500).json({ kind: "raw", error: "lightning unavailable", count: 0, flashes: [] });
    }
  });
}
