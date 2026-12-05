/**
 * replayGrid.ts — US grid demand "as of time T" for the Time Machine
 * (World Replay program, Part B step 2, layer 4 of 4).
 *
 * WHAT IT ANSWERS: for each balancing authority the griddemand archive
 * records (server/gridDemand.ts: EIA-930 hourly demand "D" and day-ahead
 * forecast "DF", one day file per UTC observation day, since 2019), the
 * demand EIA published for the hour T falls in, and the change from the same
 * labelled hour 24 hours earlier. If that hour's demand is not in the
 * archive, the newest earlier hour within GRID_MAX_STALE_HOURS is shown with
 * its age; past that, nothing.
 *
 * NO FORECAST, NO STRAIN (measured 2026-12-05 on the live archive): the
 * day-ahead forecast rows the archive keeps are the FIRST value received,
 * and for aggregates that is a partial sum (US48 DF ~2 GW against ~470 GW
 * of demand: a "strain" of +20,000%); CAISO's read +25..+39%. Demand passed
 * EIA-930 gate 1 (revision stability); the forecast was never validated.
 * So this answer carries demand only, and its change from 24 h earlier, both
 * from the validated series.
 *
 * AS OF T: only hours whose EIA label is at or before T's hour are read;
 * a later hour is never used. EIA labels each hourly value "YYYY-MM-DDTHH"
 * (UTC); this answer gives that label as published and does not re-state
 * whether it is the hour's start or end. The archive keeps the FIRST value
 * we received for an hour; EIA revises later, and a revision is not here.
 *
 * DESCRIPTIVE ONLY: the grid-stress index built on these numbers FAILED
 * ladder gate 2 (server/gridStress.ts; datacore/gridvision/
 * gate2_result.json), so this answer carries raw demand, `predictive:
 * false`, and no composite.
 *
 * NOT GEOGRAPHIC: the repo holds no balancing-authority outlines, so this
 * is a panel reading on the replay clock, not a map layer; nothing is
 * drawn at an invented location.
 *
 * BOUNDED (Law IV): at most three day files (the stale window and the hour
 * 24 h before it), each parsed once; closed days cached.
 * No trading imports (SPINOUT-READY DATA LAYER).
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import type { Express } from "express";
import { archiveBaseDir } from "./datacoreArchive";
import { RESPONDENTS } from "./gridDemand";
import { REGION_LABEL } from "./gridStress";

/** an hour older than this before T is not shown as T's reading */
export const GRID_MAX_STALE_HOURS = 6;
export const GRID_DAY_CACHE_MAX = 64;
export const GRID_OPEN_DAY_TTL_MS = 60_000;
/** a day file above this is not read (a full day is ~600 lines, ~60 KB) */
export const GRID_MAX_FILE_BYTES = 4 * 1024 * 1024;
const MIN_AT_SEC = Date.UTC(2019, 0, 1) / 1000;
const MAX_FUTURE_SEC = 60;
const H = 3600;


// ── input ────────────────────────────────────────────────────────────────────
export type GridParse = { ok: true; atSec: number } | { ok: false; error: string };

export function parseGridAtQuery(q: Record<string, unknown>, nowMs: number): GridParse {
  const v = q.at;
  let at: number | null = null;
  if (typeof v === "string" && /^\d{9,11}$/.test(v.trim())) at = Number(v.trim());
  else if (typeof v === "string" && /^\d{4}-\d{2}-\d{2}T/.test(v.trim())) {
    const ms = Date.parse(v.trim());
    at = Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
  }
  if (at === null) return { ok: false, error: "at required (unix seconds or an ISO time)" };
  if (at < MIN_AT_SEC) return { ok: false, error: "at is before the grid demand archive began (2019-01-01)" };
  if (at > Math.floor(nowMs / 1000) + MAX_FUTURE_SEC) return { ok: false, error: "at is in the future" };
  return { ok: true, atSec: Math.floor(at / H) * H };
}

// ── one day file, parsed once ────────────────────────────────────────────────
/** respondent -> EIA hour label -> demand (first value seen per key, the archive's own rule) */
type DayIndex = Map<string, Map<string, number | null>>;
interface DayParsed { recorded: boolean; index: DayIndex; lines: number }
const dayCache = new Map<string, { at: number; open: boolean; v: DayParsed }>();
export function _clearGridCaches(): void { dayCache.clear(); }

const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export function indexGridLines(text: string): { index: DayIndex; lines: number } {
  const index: DayIndex = new Map();
  let lines = 0;
  for (const line of text.split("\n")) {
    if (!line) continue;
    let o: Record<string, unknown>;
    try { o = JSON.parse(line); } catch { continue; }
    const resp = typeof o.respondent === "string" ? o.respondent : null;
    const period = typeof o.period === "string" && /^\d{4}-\d{2}-\d{2}T\d{2}$/.test(o.period) ? o.period : null;
    if (!resp || !period) continue;
    // legacy lines carry no type: they are demand (gridDemand.ts); the
    // day-ahead forecast ("DF") is not read here (see the header)
    const type = o.type == null ? "D" : o.type;
    if (type !== "D") continue;
    lines++;
    let byHour = index.get(resp);
    if (!byHour) { byHour = new Map(); index.set(resp, byHour); }
    if (!byHour.has(period) || byHour.get(period) === null) byHour.set(period, fin(o.mwh) ? o.mwh : null);
  }
  return { index, lines };
}

async function readDay(dir: string, day: string, todayDay: string, nowMs: number): Promise<DayParsed> {
  const key = `${dir}|${day}`;
  const hit = dayCache.get(key);
  if (hit && (!hit.open || nowMs - hit.at < GRID_OPEN_DAY_TTL_MS)) { dayCache.delete(key); dayCache.set(key, hit); return hit.v; }
  let v: DayParsed = { recorded: false, index: new Map(), lines: 0 };
  for (const name of [`${day}.jsonl`, `${day}.jsonl.gz`]) {
    const fp = path.join(dir, name);
    try {
      const st = await fs.promises.stat(fp);
      if (st.size > GRID_MAX_FILE_BYTES) { v = { recorded: true, index: new Map(), lines: 0 }; break; }
      const buf = await fs.promises.readFile(fp);
      const text = name.endsWith(".gz") ? zlib.gunzipSync(buf, { maxOutputLength: 8 * GRID_MAX_FILE_BYTES }).toString("utf8") : buf.toString("utf8");
      v = { recorded: true, ...indexGridLines(text) };
      break;
    } catch (e: unknown) {
      if ((e as NodeJS.ErrnoException)?.code === "ENOENT") continue;
      console.error(`[replayGrid] ${name} not read: ${e instanceof Error ? e.message.slice(0, 80) : "error"}`);
      v = { recorded: true, index: new Map(), lines: 0 };
      break;
    }
  }
  dayCache.set(key, { at: nowMs, open: day >= todayDay, v });
  while (dayCache.size > GRID_DAY_CACHE_MAX) dayCache.delete(dayCache.keys().next().value as string);
  return v;
}

// ── the answer ───────────────────────────────────────────────────────────────
export interface GridRegionReading {
  respondent: string;
  label: string;
  /** "ok" = the hour T falls in; "stale" = an earlier hour within the stale window; "none" = nothing */
  status: "ok" | "stale" | "none";
  /** EIA's hour label as published ("2026-12-04T14"), null when none */
  hour: string | null;
  demand_mwh: number | null;
  /** the same labelled hour 24 hours earlier, and the change from it in percent; null when not in the archive */
  demand_24h_earlier_mwh: number | null;
  change_24h_pct: number | null;
  /** T minus the start of that labelled hour */
  age_sec: number | null;
}

export interface GridAtAnswer {
  kind: "raw";
  layer: "grid";
  predictive: false;
  at: number;
  /** EIA label of the hour T falls in */
  hour: string;
  status: "ok" | "partial" | "not_recorded";
  regions: GridRegionReading[];
  note: string;
  basis: string;
  generated_at: string;
}

export const GRID_BASIS =
  "EIA-930 hourly demand per balancing authority, as our archive first received it (EIA revises later; revisions " +
  "are not here), for the hour this time falls in, labelled as EIA publishes it, with the change from the same hour " +
  "24 hours earlier. The day-ahead forecast is not shown: the archive keeps the first forecast received, which for " +
  "aggregates is a partial sum. Descriptive only: the stress index built on these numbers failed validation and is " +
  "not shown. US government public domain.";

export interface GridDeps { baseDir?: string; nowMs?: number; respondents?: readonly string[] }

const labelOf = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13);

export async function buildGridAt(atSec: number, deps: GridDeps = {}): Promise<GridAtAnswer> {
  const nowMs = deps.nowMs ?? Date.now();
  const dir = path.join(deps.baseDir ?? archiveBaseDir(), "griddemand");
  const todayDay = new Date(nowMs).toISOString().slice(0, 10);
  const T = Math.floor(atSec / H) * H;
  const hour = labelOf(T);
  const oldest = T - GRID_MAX_STALE_HOURS * H;
  const days = Array.from(new Set([labelOf(oldest - 24 * H).slice(0, 10), labelOf(oldest).slice(0, 10), labelOf(T - 24 * H).slice(0, 10), hour.slice(0, 10)])).sort();
  const demandAt = (resp: string, h: number): number | null => {
    const lbl = labelOf(h);
    const p = parsed[days.indexOf(lbl.slice(0, 10))];
    const v = p?.index.get(resp)?.get(lbl);
    return v === undefined ? null : v;
  };
  const parsed: DayParsed[] = [];
  for (const d of days) parsed.push(await readDay(dir, d, todayDay, nowMs));
  const regions: GridRegionReading[] = [];
  for (const resp of deps.respondents ?? RESPONDENTS) {
    let found: GridRegionReading | null = null;
    // newest hour first, never past T's hour
    for (let h = T; h >= oldest && !found; h -= H) {
      const d = demandAt(resp, h);
      if (d === null) continue;
      const prev = demandAt(resp, h - 24 * H);
      found = {
        respondent: resp, label: REGION_LABEL[resp] ?? resp, status: h === T ? "ok" : "stale", hour: labelOf(h),
        demand_mwh: d, demand_24h_earlier_mwh: prev,
        change_24h_pct: prev ? Math.round(((d - prev) / prev) * 1000) / 10 : null,
        age_sec: atSec - h,
      };
    }
    regions.push(found ?? { respondent: resp, label: REGION_LABEL[resp] ?? resp, status: "none", hour: null, demand_mwh: null, demand_24h_earlier_mwh: null, change_24h_pct: null, age_sec: null });
  }
  const any = regions.some((r) => r.status !== "none");
  const all = regions.every((r) => r.status === "ok");
  const notes: string[] = [];
  if (!parsed.some((p) => p.recorded)) notes.push(`the grid demand archive has no file for ${days.join(" or ")}`);
  const stale = regions.filter((r) => r.status === "stale").length;
  const none = regions.filter((r) => r.status === "none").length;
  if (stale) notes.push(`${stale} region${stale === 1 ? "" : "s"} show an earlier hour (this hour is not in the archive)`);
  if (none && any) notes.push(`${none} region${none === 1 ? " has" : "s have"} no reading within ${GRID_MAX_STALE_HOURS} hours before this time`);
  return {
    kind: "raw", layer: "grid", predictive: false, at: atSec, hour,
    status: !any ? "not_recorded" : all ? "ok" : "partial",
    regions, note: notes.join("; "), basis: GRID_BASIS, generated_at: new Date(nowMs).toISOString(),
  };
}

export async function gridAtAnswer(
  rawQuery: Record<string, unknown>, deps: GridDeps = {},
): Promise<{ status: 200; body: GridAtAnswer } | { status: 400; body: { error: string } }> {
  const p = parseGridAtQuery(rawQuery, deps.nowMs ?? Date.now());
  if (!p.ok) return { status: 400, body: { error: p.error } };
  // the hour bucket goes to the reader; the playhead itself is kept for the ages
  const raw = typeof rawQuery.at === "string" ? rawQuery.at.trim() : "";
  const exact = /^\d{9,11}$/.test(raw) ? Number(raw) : Math.floor(Date.parse(raw) / 1000);
  return { status: 200, body: await buildGridAt(Number.isFinite(exact) ? exact : p.atSec, deps) };
}

/** Boot wiring (server/routes.ts calls this once). */
export function registerReplayGridRoute(app: Express, deps: GridDeps = {}): void {
  app.get("/api/data/replay/grid", async (req, res) => {
    try {
      const out = await gridAtAnswer(req.query as Record<string, unknown>, deps);
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "grid replay read failed" });
    }
  });
}
