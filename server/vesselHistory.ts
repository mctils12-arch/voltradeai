// vesselHistory.ts — the `vessel_history` diag probe (map work order Part 3,
// item 6 / open_questions sc-3, 2026-12-08). It reads the PERMANENT per-day
// vessel summaries (`vessels_tracks/<day>.jsonl.gz`, one line per vessel per
// day: {i, d, n, t0, t1, bbox, pl}; server/datacoreArchive.ts emitDaySummary)
// for at most VH_MAX_IDS MMSIs over at most VH_MAX_DAYS days, and returns those
// vessels' rows.
//
// WHY: the cable-fault signal (scripts/cable_fault_gate1.py) could not be
// measured because the raw vessel archive rolls off after about 30 days. The
// permanent tier keeps a ~50-point summary of every vessel for every day since
// 2026-07-03 (r2_archive, 2026-12-08: 141 day files, ledger and R2 agree), but
// no route reads it by vessel. This probe is that read, bounded, and its first
// use verifies that the summaries hold what the code says they hold, for named
// cable ships, before anything is built on them.
//
// Read-only. Each day file is streamed and gunzipped one at a time, and only
// lines whose id is requested are parsed. The local copy is used when the
// permanent tier still holds it; otherwise R2's `permanent/vessels_tracks/`
// object (capped at VH_MAX_DAY_BYTES). Every day in the window is reported as
// local / r2 / absent / error: a missing day is never a silent zero.
import fs from "fs";
import path from "path";
import zlib from "zlib";
import readline from "readline";
import { Readable, pipeline } from "stream";
import type { R2Client } from "./r2Client";

export const VH_MAX_IDS = 5;
export const VH_MAX_DAYS = 60;
/** one permanent day file is single-digit MB compressed (2026-10-16: 5.5 MB) */
export const VH_MAX_DAY_BYTES = 64 * 1024 * 1024;
export const VH_STREAM = "vessels_tracks";
export const VH_PREFIX = `permanent/${VH_STREAM}/`;
const DAY_RE = /^\d{4}-\d{2}-\d{2}$/;
const ID_RE = /^\d{9}$/; // an MMSI is nine digits

export interface VesselHistorySource {
  /** the archive base dir (archiveBaseDir()) holding `vessels_tracks/` local day files */
  baseDir: string;
  /** R2 client of the archive bucket, or null when the offload is not registered */
  client: R2Client | null;
}

export interface DayRow { d: string; n: number; t0: number | null; t1: number | null; bbox: number[] | null; points: number; pl?: number[][] }
export interface VhResult { probe: "vessel_history"; error?: string; [k: string]: unknown }

export function parseIds(raw: unknown): string[] | null {
  const ids = Array.from(new Set(String(raw ?? "").split(",").map((s) => s.trim()).filter(Boolean)));
  if (ids.length === 0 || ids.length > VH_MAX_IDS || !ids.every((x) => ID_RE.test(x))) return null;
  return ids;
}

export function dayRange(from: unknown, to: unknown): string[] | null {
  const f = String(from ?? ""), t = String(to ?? "");
  if (!DAY_RE.test(f) || !DAY_RE.test(t)) return null;
  const a = Date.parse(`${f}T00:00:00Z`), b = Date.parse(`${t}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b) || b < a) return null;
  const n = Math.round((b - a) / 86400_000) + 1;
  if (n > VH_MAX_DAYS) return null;
  return Array.from({ length: n }, (_, k) => new Date(a + k * 86400_000).toISOString().slice(0, 10));
}

/** Stream one gzipped day: call onRow for each line whose id is wanted. */
export async function scanGz(stream: Readable, want: Set<string>, onRow: (row: Record<string, unknown>) => void): Promise<number> {
  let malformed = 0;
  // pipeline, never a bare .pipe(): .pipe() leaves the SOURCE with no error listener, so a read failing
  // mid-file was an uncaught exception that would restart the container (the 2026-11-05 tile-proxy class;
  // reproduced for this reader 2026-12-09). pipeline listens on both streams; the failure ends the line
  // reader here and is thrown to the caller, which reports that day as "error".
  let failed: Error | null = null;
  const gunzip = zlib.createGunzip();
  const rl = readline.createInterface({ input: gunzip, crlfDelay: Infinity });
  rl.on("error", () => { /* reported through `failed` below */ });
  pipeline(stream, gunzip, (e) => { if (e) { failed = e; rl.close(); } });
  for await (const line of rl) {
    if (!line) continue;
    // cheap pre-filter before JSON.parse: the id is the first key
    const m = line.match(/^\{"i":"([^"]+)"/);
    if (!m || !want.has(m[1])) continue;
    let row: Record<string, unknown> | null = null;
    try { row = JSON.parse(line); } catch { malformed += 1; } // a malformed line is counted and skipped, never guessed
    if (row) onRow(row);
  }
  if (failed) throw failed;
  return malformed;
}

const malformedTotal = { n: 0 };
async function readDay(src: VesselHistorySource, day: string, want: Set<string>, onRow: (r: Record<string, unknown>) => void):
  Promise<"local" | "r2" | "absent" | "error"> {
  const count = (n: number) => { malformedTotal.n += n; };
  const local = path.join(src.baseDir, VH_STREAM, `${day}.jsonl.gz`);
  try {
    if (fs.existsSync(local)) {
      count(await scanGz(fs.createReadStream(local), want, onRow));
      return "local";
    }
  } catch { return "error"; }
  if (!src.client || !src.client.configured) return "absent";
  try {
    const g = await src.client.getObject(`${VH_PREFIX}${day}.jsonl.gz`, { maxBytes: VH_MAX_DAY_BYTES });
    if (!g.ok || !g.body) return g.status === 404 ? "absent" : "error";
    count(await scanGz(Readable.from(g.body), want, onRow));
    return "r2";
  } catch { return "error"; }
}

/** ?mmsi=a,b (1..5 nine-digit ids) &from=YYYY-MM-DD &to=YYYY-MM-DD (<= 60 days) [&points=1 to include the polylines] */
export async function vesselHistoryProbe(q: { mmsi?: unknown; from?: unknown; to?: unknown; points?: unknown },
                                         src: VesselHistorySource | null): Promise<VhResult> {
  if (!src) return { probe: "vessel_history", error: "the vessel archive is not registered on this server" };
  const ids = parseIds(q.mmsi);
  if (!ids) return { probe: "vessel_history", error: `mmsi: 1..${VH_MAX_IDS} comma-separated nine-digit MMSIs` };
  const days = dayRange(q.from, q.to);
  if (!days) return { probe: "vessel_history", error: `from/to: YYYY-MM-DD, from <= to, at most ${VH_MAX_DAYS} days` };
  const withPoints = String(q.points ?? "") === "1";
  const want = new Set(ids);
  const per: Record<string, DayRow[]> = Object.fromEntries(ids.map((i) => [i, []]));
  const dayStatus: Record<string, string> = {};
  malformedTotal.n = 0;
  for (const day of days) { // one day at a time: bounded memory
    dayStatus[day] = await readDay(src, day, want, (r) => {
      const id = String(r.i);
      const pl = Array.isArray(r.pl) ? (r.pl as number[][]) : [];
      per[id]?.push({ d: String(r.d ?? day), n: Number(r.n) || 0, t0: typeof r.t0 === "number" ? r.t0 : null,
                      t1: typeof r.t1 === "number" ? r.t1 : null, bbox: Array.isArray(r.bbox) ? (r.bbox as number[]) : null,
                      points: pl.length, ...(withPoints ? { pl } : {}) });
    });
  }
  const by = (s: string) => days.filter((d) => dayStatus[d] === s);
  return {
    probe: "vessel_history", stream: VH_STREAM, from: days[0], to: days[days.length - 1],
    days: { requested: days.length, local: by("local").length, r2: by("r2").length, absent: by("absent"), error: by("error") },
    malformed_lines_skipped: malformedTotal.n,
    vessels: Object.fromEntries(ids.map((i) => {
      const rows = per[i].sort((a, b) => a.d.localeCompare(b.d));
      return [i, { rows: rows.length, first_day: rows[0]?.d ?? null, last_day: rows[rows.length - 1]?.d ?? null,
                   fixes: rows.reduce((s, r) => s + r.n, 0), days: rows }];
    })),
    note: "One row = one vessel's summary for one day (up to ~50 points). A day listed under absent has no file locally or in R2; "
      + "a vessel with no row on a present day was not received that day.",
  };
}
