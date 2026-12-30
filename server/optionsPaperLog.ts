// optionsPaperLog.ts — a LOG-ONLY test of one sold-put rule, run beside the
// live bot with real quotes at both ends ([RULE-REVIEW] measurement,
// 2026-12-27; pre-registered in research/options_paper_log_2026-12-27.md).
//
// IT PLACES NO ORDERS. It reads market data (Alpaca option snapshots and stock
// snapshots / daily bars, Finnhub's per-symbol earnings calendar) with GETs and
// writes one JSON file. No trading path reads that file, and nothing here
// imports or calls an order function (pinned by optionsPaperLog.test.ts).
//
// QUESTION. The Dec 27 replay of 447 archived puts could not mark a contract
// after entry (the archive's names rotate), so its exits used a MODEL price.
// Its best cell — no earnings report before expiry, no 21-day close, midpoint
// prices — kept +$12 a contract (95% −15..31) once the stock's own move was
// taken out, one of 12 cells tried. This log asks the same question forward,
// with a real bid and ask at entry AND at exit.
//
// EACH TRADING DAY, after the chain archive has published:
//  1. every open row is marked at the day's closing quote of its own contract;
//  2. up to MAX_NEW_PER_DAY new rows open: the put cspEntryFor would have sold
//     on that day's archived chain, for names drawn in hash order of day+name
//     (the draw never looks at a price), |delta| <= MAX_ABS_DELTA, one entry
//     per name per REENTRY_DAYS.
//
// TWO EXIT RULES ON THE SAME ROW, both decided at the daily midpoint:
//  live — today's rules: 50% of the credit, a loss of 2x the credit, 21 days
//         to expiry, and the close before a known earnings report. NOT copied:
//         rolls, the delta / gamma exits, and intraday triggers (one mark a day).
//  hold — the tested rule: 50% and 2x only, else hold to expiry.
// The tested rule is `hold` on rows with NO report known at entry between entry
// and expiry. Rows with a report are logged too, as the comparison.
//
// THREE PRICES for every row: mid; limit (LIMIT_FRAC of the half-spread worse
// than mid, both ways, where the bot's limit orders sit); full (sell at the
// bid, buy at the ask). Expiry settles at intrinsic value, with no spread.
//
// STOCK MOVE REMOVED ("hedged"): the P&L of a daily delta hedge at the entry's
// implied volatility is added, because a rising market pays put sellers with no
// skill. Left out: dividends, interest, fees, early assignment.
//
// HONEST LIMITS: Alpaca's indicative option quotes, not consolidated NBBO; a
// quote is not a fill; an earnings date Finnhub does not list yet reads as
// "no report".
//
// STORAGE (data lifecycle): one file, optionchains/paper_log/log.json, written
// whole and atomically once a trading day; about 400 bytes a row, MAX_ROWS rows
// (under 2 MB) for the life of the test; no compaction; not re-creatable, so
// keep it. OFF SWITCH: VOLTRADE_OPTIONS_PAPER_LOG=off (nothing runs or writes).
// It stops opening rows by itself at the verdict (see summarize).

import fs from "fs";
import path from "path";
import { archiveBaseDir, streamJsonlLines } from "./datacoreArchive";
import { alpacaDataGet, DATA_HOST, fetchPastClose, GET_TIMEOUT_MS, obj, type GetFn } from "./alpacaDataGet";
import { resolveAlpacaFeed } from "./alpacaFeed";
import { cspEntryForDay, CSP_SIM_DTE_MAX, CSP_SIM_DTE_MIN, type CspEntryRow } from "./chainCspEntry";
import { isTradingDay, previousTradingDay } from "./chainSession";
import { beat } from "./jobHeartbeat";
import { chainDayFile, chainEnabled, CHAIN_RUN_AFTER_ET_MINUTES, CHAIN_RUN_BEFORE_ET_MINUTES, CHAIN_TICK_MS, etClock, isDayCaptured, type ChainRecord } from "./optionsChainArchive";

export const PROFIT_TARGET = 0.5;        // options_manager.PROFIT_TARGET_PCT
export const LOSS_MULT = 2.0;            // options_manager.LOSS_LIMIT_MULTIPLIER
export const LIVE_DTE_EXIT = 21;         // options_manager.DTE_EXIT_THRESHOLD
export const LIMIT_FRAC = 0.3;
export const MAX_ABS_DELTA = 0.4;
export const REENTRY_DAYS = 5;
export const MAX_NEW_PER_DAY = 10;
/** earnings lookups per day (Finnhub allows 60 a minute, shared with the bot) */
export const MAX_LOOKUPS_PER_DAY = 25;
export const LOOKUP_GAP_MS = 1_100;
export const MAX_ROWS = 4_000;
/** the verdict is taken ONCE: at this many closed rows of the tested rule, or on END_DAY */
export const TARGET_CLOSED = 900;
export const END_DAY = "2027-12-31";
const RATE = 0.04;
const DAY_MS = 86_400_000;

export type ArmName = "live" | "hold";
export type PriceName = "mid" | "limit" | "full";
export type ExitWhy = "target" | "stop" | "dte21" | "earnings" | "expiry";
export const ARMS: readonly ArmName[] = ["live", "hold"];
export const PRICES: readonly PriceName[] = ["mid", "limit", "full"];
const FRAC: Record<PriceName, number> = { mid: 0, limit: LIMIT_FRAC, full: 1 };

export interface Quote { bid: number; ask: number }
export interface Report { d: string; h: string }
/** one exit: a real quote, or (expiry) the contract's intrinsic value on both sides */
export interface Exit { d: string; why: ExitWhy; bid: number; ask: number; hg: number }
export interface LogRow {
  u: string; occ: string; exp: string; k: number;
  /** entry session, closing quote and stock close */
  d: string; bid: number; ask: number; s0: number;
  /** implied volatility solved from the entry midpoint */
  v: number;
  /** the first report known at entry on or before expiry; null = none listed */
  ern: Report | null;
  /** last mark: session, stock close, model delta (hedge), hedge P&L so far */
  md: string; ms: number; mdl: number; hg: number;
  /** sessions on which the contract had no usable quote */
  miss: number;
  live: Exit | null; hold: Exit | null;
  /** a corporate action broke the contract: excluded from every figure */
  void?: string;
}
export interface Verdict { day: string; n: number; mean: number; lo: number; hi: number; pass: boolean }
export interface LogState {
  version: 1;
  startedDay: string | null;
  lastDay: string | null;
  rows: LogRow[];
  skipped: { lookupFailed: number; noClose: number; badIv: number; reportDue: number };
  verdict: Verdict | null;
}

export const emptyState = (): LogState => ({
  version: 1, startedDay: null, lastDay: null, rows: [], skipped: { lookupFailed: 0, noClose: 0, badIv: 0, reportDue: 0 }, verdict: null,
});

export function paperLogEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  const off = ["off", "0", "false", "no"].includes(String(env.VOLTRADE_OPTIONS_PAPER_LOG || "").trim().toLowerCase());
  return !off && chainEnabled(env) && Boolean(env.FINNHUB_KEY);
}

// ── pure arithmetic ─────────────────────────────────────────────────────────

const r4 = (x: number) => Math.round(x * 10_000) / 10_000;
const r2 = (x: number) => Math.round(x * 100) / 100;
export const daysBetween = (a: string, b: string) => Math.round((Date.parse(`${b}T00:00:00Z`) - Date.parse(`${a}T00:00:00Z`)) / DAY_MS);

/** Standard normal CDF (Zelen & Severo 26.2.17, error under 7.5e-8). */
export function normCdf(x: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const tail = 0.3989422804014327 * Math.exp(-x * x / 2) *
    t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - tail : tail;
}

/** Black–Scholes put: value and delta (delta <= 0). At or past expiry: intrinsic. */
export function bsPut(s: number, k: number, years: number, vol: number): { px: number; delta: number } {
  if (years <= 0 || vol <= 0) return { px: Math.max(k - s, 0), delta: s < k ? -1 : 0 };
  const q = vol * Math.sqrt(years);
  const d1 = (Math.log(s / k) + (RATE + vol * vol / 2) * years) / q;
  return { px: k * Math.exp(-RATE * years) * normCdf(q - d1) - s * normCdf(-d1), delta: normCdf(d1) - 1 };
}

/** The volatility at which the model equals `mid`; null when none does. */
export function solveVol(s: number, k: number, years: number, mid: number): number | null {
  let lo = 0.01, hi = 6;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (bsPut(s, k, years, m).px < mid) lo = m; else hi = m; }
  const v = (lo + hi) / 2;
  return Math.abs(bsPut(s, k, years, v).px - mid) <= 0.02 * mid + 0.02 ? v : null;
}

/** P&L in dollars of one contract: sold at entry, bought back at the exit. */
export function pnl(row: LogRow, ex: Exit, price: PriceName, hedged: boolean): number {
  const f = FRAC[price];
  const sold = (row.bid + row.ask) / 2 - f * (row.ask - row.bid) / 2;
  const bought = (ex.bid + ex.ask) / 2 + f * (ex.ask - ex.bid) / 2;
  return (sold - bought) * 100 + (hedged ? ex.hg : 0);
}

/** The last session whose close comes before the report: the report's own
 *  session when it is after the close, else the session before it. */
export function lastSessionBefore(r: Report): string {
  return r.h === "amc" && isTradingDay(r.d) ? r.d : previousTradingDay(r.d);
}

/** Which rule closes the row on `day` at `q`, or null to keep it. */
export function exitReason(arm: ArmName, row: LogRow, day: string, q: Quote): Exclude<ExitWhy, "expiry"> | null {
  const credit = (row.bid + row.ask) / 2, gain = credit - (q.bid + q.ask) / 2;
  if (arm === "live") {
    if (row.ern && day >= lastSessionBefore(row.ern)) return "earnings";
    if (daysBetween(day, row.exp) <= LIVE_DTE_EXIT) return "dte21";
  }
  if (gain >= PROFIT_TARGET * credit) return "target";
  if (gain <= -LOSS_MULT * credit) return "stop";
  return null;
}

/** Mark one open row at the close of `day` (mutates it). `close` is the stock's
 *  close on `day`, or its close on the expiry session when `day` is past it. */
export function markRow(row: LogRow, day: string, close: number | null, q: Quote | null): void {
  if (row.void || (row.live && row.hold) || day <= row.md) return;
  if (close === null || !(close > 0)) { row.miss++; return; } // the next close carries the whole move
  const jump = close / row.ms;
  if (!q && (jump > 1.8 || jump < 0.55)) { row.void = `stock moved ${r2(jump)}x with no quote for the contract (split or merger)`; return; }
  const dte = daysBetween(day, row.exp);
  row.hg = r4(row.hg + row.mdl * 100 * (close - row.ms)); // short |delta| shares over the move
  row.mdl = r4(bsPut(close, row.k, Math.max(dte, 0) / 365, row.v).delta);
  row.ms = close; row.md = day;
  if (dte <= 0) {
    const iv = r4(Math.max(row.k - close, 0));
    for (const arm of ARMS) row[arm] ??= { d: row.exp, why: "expiry", bid: iv, ask: iv, hg: row.hg };
    return;
  }
  if (!q) { row.miss++; return; }
  for (const arm of ARMS) {
    if (row[arm]) continue;
    const why = exitReason(arm, row, day, q);
    if (why) row[arm] = { d: day, why, bid: q.bid, ask: q.ask, hg: row.hg };
  }
}

/** FNV-1a over day+name: the draw order. It never sees a price. */
export function drawKey(day: string, u: string): number {
  let h = 0x811c9dc5;
  for (const c of `${day}|${u}`) { h ^= c.charCodeAt(0); h = Math.imul(h, 0x01000193) >>> 0; }
  return h;
}

/** The day's candidates in draw order, after the cuts that need no lookup. */
export function candidates(entries: readonly CspEntryRow[], rows: readonly LogRow[], day: string): CspEntryRow[] {
  const recent = new Set(rows.filter((r) => daysBetween(r.d, day) < REENTRY_DAYS).map((r) => r.u));
  return entries
    .filter((e) => e.reason === "ok" && e.occ && e.exp && e.bid !== null && e.ask !== null && e.delta !== null &&
      Math.abs(e.delta) <= MAX_ABS_DELTA && !recent.has(e.u))
    .sort((a, b) => drawKey(day, a.u) - drawKey(day, b.u) || (a.u < b.u ? -1 : 1));
}

export function openRow(e: CspEntryRow, day: string, close: number, ern: Report | null): LogRow | null {
  const bid = e.bid as number, ask = e.ask as number, k = e.strike as number, exp = e.exp as string;
  const years = daysBetween(day, exp) / 365;
  const v = solveVol(close, k, years, (bid + ask) / 2);
  if (v === null) return null;
  return {
    u: e.u, occ: e.occ as string, exp, k, d: day, bid, ask, s0: close, v: r4(v), ern,
    md: day, ms: close, mdl: r4(bsPut(close, k, years, v).delta), hg: 0, miss: 0, live: null, hold: null,
  };
}

// ── the reading ─────────────────────────────────────────────────────────────

export interface Cell { n: number; mean: number | null; lo: number | null; hi: number | null }
const weekOf = (day: string) => { const t = Date.parse(`${day}T00:00:00Z`); return Math.floor((t / DAY_MS + 3) / 7); }; // Monday weeks

/** Mean and 95% interval, resampling whole entry WEEKS (entries of one week
 *  share the market's move). Seeded, so the same log always reads the same. */
export function clusterCi(xs: ReadonlyArray<{ d: string; x: number }>, draws = 2_000): Cell {
  if (!xs.length) return { n: 0, mean: null, lo: null, hi: null };
  const wk = new Map<number, { s: number; n: number }>();
  let sum = 0;
  for (const { d, x } of xs) { sum += x; const w = weekOf(d), c = wk.get(w) ?? { s: 0, n: 0 }; c.s += x; c.n++; wk.set(w, c); }
  const mean = r2(sum / xs.length), W = [...wk.values()];
  if (W.length < 2) return { n: xs.length, mean, lo: null, hi: null };
  let seed = 20261227;
  const rnd = () => { seed = (seed + 0x6d2b79f5) >>> 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296; };
  const ms: number[] = [];
  for (let i = 0; i < draws; i++) { let s = 0, n = 0; for (let j = 0; j < W.length; j++) { const c = W[Math.floor(rnd() * W.length)]; s += c.s; n += c.n; } ms.push(s / n); }
  ms.sort((a, b) => a - b);
  return { n: xs.length, mean, lo: r2(ms[Math.floor(0.025 * draws)]), hi: r2(ms[Math.ceil(0.975 * draws) - 1]) };
}

const cell = (rows: readonly LogRow[], arm: ArmName, price: PriceName, hedged: boolean): Cell =>
  clusterCi(rows.flatMap((r) => { const ex = r[arm]; return ex ? [{ d: r.d, x: pnl(r, ex, price, hedged) }] : []; }));

/** Only rows whose expiry has passed are read. A winner closes at its target in
 *  days while a loser waits, so reading each exit as it comes would show the
 *  winners first. */
export const matured = (rows: readonly LogRow[], day: string) => rows.filter((r) => !r.void && r.exp <= day);

/** Every cell, the tested one first. Interim figures are not a verdict. */
export function summarize(st: LogState, day: string) {
  const all = matured(st.rows, day);
  const clean = all.filter((r) => !r.ern), withReport = all.filter((r) => r.ern);
  const table = (rows: readonly LogRow[]) => Object.fromEntries(ARMS.map((a) => [a, Object.fromEntries(PRICES.map((p) => [p,
    { raw: cell(rows, a, p, false), hedged: cell(rows, a, p, true) }]))]));
  const why: Record<string, number> = {};
  for (const r of clean) for (const a of ARMS) if (r[a]) { const k = `${a}:${r[a]!.why}`; why[k] = (why[k] ?? 0) + 1; }
  return {
    tested: cell(clean, "hold", "limit", true),
    noReport: table(clean), withReport: table(withReport), exits: why,
    open: st.rows.filter((r) => !r.void && !(r.live && r.hold)).length,
    rows: st.rows.length, voided: st.rows.filter((r) => r.void).length,
    missedMarks: st.rows.reduce((s, r) => s + r.miss, 0),
  };
}

/** The one-time verdict: the tested cell's interval clear above zero. */
export function takeVerdict(st: LogState, day: string): Verdict | null {
  if (st.verdict) return st.verdict;
  const n = matured(st.rows, day).filter((r) => !r.ern && r.hold).length;
  if (n < TARGET_CLOSED && day < END_DAY) return null;
  const c = cell(matured(st.rows, day).filter((r) => !r.ern), "hold", "limit", true);
  return { day, n: c.n, mean: c.mean ?? 0, lo: c.lo ?? 0, hi: c.hi ?? 0, pass: c.lo !== null && c.lo > 0 && c.n >= TARGET_CLOSED };
}

// ── state file ──────────────────────────────────────────────────────────────

/** optionchains/paper_log/ — a sub-directory, so no chain day reader sees it. */
export function logPath(baseDir?: string): string {
  const chains = path.join(baseDir || archiveBaseDir(), "optionchains"); // sub-dir of the optionchains stream, not its own
  return path.join(chains, "paper_log", "log.json");
}

/** Missing file = a new log. An unreadable one THROWS: starting over would
 *  overwrite a record that cannot be re-created. */
export function loadState(baseDir?: string): LogState {
  const fp = logPath(baseDir);
  if (!fs.existsSync(fp)) return emptyState();
  const j = JSON.parse(fs.readFileSync(fp, "utf8")) as LogState;
  if (j?.version !== 1 || !Array.isArray(j.rows)) throw new Error(`options paper log: ${fp} is not a version 1 log`);
  return j;
}

function saveState(st: LogState, baseDir?: string): void {
  const fp = logPath(baseDir), tmp = `${fp}.tmp`;
  fs.mkdirSync(path.dirname(fp), { recursive: true });
  fs.writeFileSync(tmp, JSON.stringify(st));
  fs.renameSync(tmp, fp);
}

// ── market data (GET only) ──────────────────────────────────────────────────

const chunks = <T>(xs: readonly T[], n: number): T[][] => Array.from({ length: Math.ceil(xs.length / n) }, (_, i) => xs.slice(i * n, (i + 1) * n));
const etDayOf = (t: unknown): string | null => { const ms = Date.parse(String(t ?? "")); return Number.isFinite(ms) ? etClock(ms).etDay : null; };

/** Today's quote per contract. A quote from an earlier session is not today's
 *  price, and a crossed or offer-less one is not a price: both are left out. */
export async function fetchQuotes(occs: readonly string[], day: string, env: NodeJS.ProcessEnv, get: GetFn): Promise<Map<string, Quote>> {
  const out = new Map<string, Quote>();
  for (const c of chunks(occs, 100)) {
    const b = await alpacaDataGet(`${DATA_HOST}/v1beta1/options/snapshots?symbols=${c.map(encodeURIComponent).join(",")}&feed=indicative&limit=100`, env, get);
    for (const [occ, snap] of Object.entries(obj(b.snapshots))) {
      const q = obj(obj(snap).latestQuote), bid = Number(q.bp ?? NaN), ask = Number(q.ap ?? NaN);
      if (etDayOf(q.t) === day && bid >= 0 && ask > 0 && ask >= bid) out.set(occ, { bid, ask });
    }
  }
  return out;
}

/** Today's regular-session close per stock (the snapshot's daily bar, dated today). */
export async function fetchCloses(symbols: readonly string[], day: string, env: NodeJS.ProcessEnv, get: GetFn): Promise<Map<string, number>> {
  const out = new Map<string, number>();
  const feed = resolveAlpacaFeed(env.ALPACA_DATA_FEED);
  for (const c of chunks(symbols, 200)) {
    const b = await alpacaDataGet(`${DATA_HOST}/v2/stocks/snapshots?symbols=${c.map(encodeURIComponent).join(",")}&feed=${encodeURIComponent(feed)}`, env, get);
    for (const [sym, snap] of Object.entries(b)) {
      const bar = obj(obj(snap).dailyBar), px = Number(bar.c ?? NaN);
      if (etDayOf(bar.t) === day && px > 0) out.set(sym.toUpperCase(), px);
    }
  }
  return out;
}

/** The first report listed for `symbol` in [from, to]; `ok: false` when the
 *  lookup failed, which is never read as "no report" (the rule of
 *  options_scanner._fetch_symbol_earnings_reports). */
export async function fetchFirstReport(symbol: string, from: string, to: string, env: NodeJS.ProcessEnv, get: GetFn): Promise<{ ok: boolean; report: Report | null }> {
  try {
    const r = await get(`https://finnhub.io/api/v1/calendar/earnings?from=${from}&to=${to}&symbol=${encodeURIComponent(symbol)}&token=${encodeURIComponent(env.FINNHUB_KEY || "")}`, { signal: AbortSignal.timeout(GET_TIMEOUT_MS) });
    const list = r.ok ? obj(await r.json()).earningsCalendar : null;
    if (!Array.isArray(list)) return { ok: false, report: null };
    const hits = list.map(obj)
      .filter((x) => String(x.symbol ?? "").toUpperCase() === symbol && /^\d{4}-\d{2}-\d{2}$/.test(String(x.date ?? "")) && String(x.date) >= from && String(x.date) <= to)
      .map((x) => ({ d: String(x.date), h: String(x.hour ?? "").toLowerCase() }))
      .sort((a, b) => (a.d < b.d ? -1 : a.d > b.d ? 1 : 0));
    return { ok: true, report: hits[0] ?? null };
  } catch (e) {
    console.warn(`[optionsPaperLog] earnings lookup ${symbol} failed: ${e instanceof Error ? e.name : "error"}`); // never the URL: it carries the key
    return { ok: false, report: null };
  }
}

/** The day's puts inside the entry window, streamed: a full chain day is far
 *  too many rows to hold, so other lines are dropped before they are parsed. */
export async function readEntryPuts(day: string, baseDir?: string): Promise<ChainRecord[]> {
  const out: ChainRecord[] = [];
  let bad = 0;
  const at = Date.parse(`${day}T00:00:00Z`);
  const ok = await streamJsonlLines(chainDayFile(day, baseDir), false, (line) => {
    const m = /"s":"[A-Z]{1,6}(\d\d)(\d\d)(\d\d)P\d{8}"/.exec(line);
    if (!m) return;
    const dte = Math.round((Date.UTC(2000 + Number(m[1]), Number(m[2]) - 1, Number(m[3])) - at) / DAY_MS);
    if (dte < CSP_SIM_DTE_MIN || dte > CSP_SIM_DTE_MAX) return;
    try { out.push(JSON.parse(line) as ChainRecord); } catch { bad++; }
  });
  if (bad) console.warn(`[optionsPaperLog] ${day}: ${bad} unreadable chain lines skipped`);
  if (!ok) throw new Error(`chain day ${day} unreadable`);
  return out;
}

// ── one trading day ─────────────────────────────────────────────────────────

export interface RunOpts { baseDir?: string; gapMs?: number; get?: GetFn; env?: NodeJS.ProcessEnv }
export interface RunResult { day: string; opened: number; closed: number; summary: string }

/** Mark, open, save. State is written once, at the end: a failure part way
 *  leaves yesterday's file whole and the next tick repeats the day. */
export async function runDay(day: string, withEntries: boolean, opts: RunOpts = {}): Promise<RunResult> {
  const env = opts.env ?? process.env, get = opts.get ?? (fetch as unknown as GetFn), gapMs = opts.gapMs ?? LOOKUP_GAP_MS;
  const st = loadState(opts.baseDir);
  if (st.lastDay !== null && st.lastDay >= day) return { day, opened: 0, closed: 0, summary: "already logged" };

  const open = st.rows.filter((r) => !r.void && !(r.live && r.hold));
  const picks = withEntries && !st.verdict && st.rows.length + MAX_NEW_PER_DAY <= MAX_ROWS
    ? candidates(cspEntryForDay(await readEntryPuts(day, opts.baseDir), day), st.rows, day).slice(0, MAX_LOOKUPS_PER_DAY) : [];
  const symbols = [...new Set([...open, ...picks].map((r) => r.u))];
  const closes = symbols.length ? await fetchCloses(symbols, day, env, get) : new Map<string, number>();
  const quotes = open.length ? await fetchQuotes(open.filter((r) => r.exp > day).map((r) => r.occ), day, env, get) : new Map<string, Quote>();

  for (const r of open) {
    const close = r.exp < day ? await fetchPastClose(r.u, r.exp, env, get) : closes.get(r.u) ?? null;
    markRow(r, day, close, quotes.get(r.occ) ?? null);
  }
  const closed = open.filter((r) => r.live && r.hold).length;

  let opened = 0;
  for (const e of picks) {
    if (opened >= MAX_NEW_PER_DAY) break;
    const close = closes.get(e.u);
    if (close === undefined) { st.skipped.noClose++; continue; }
    const rep = await fetchFirstReport(e.u, day, e.exp as string, env, get);
    if (gapMs > 0) await new Promise((r) => setTimeout(r, gapMs));
    if (!rep.ok) { st.skipped.lookupFailed++; continue; }
    // a report dated today and not "after the close" is already in the quote
    const ahead = rep.report && rep.report.d === day && rep.report.h !== "amc" ? null : rep.report;
    // no session left to close before it: today's rules could not hold this put
    if (ahead && lastSessionBefore(ahead) <= day) { st.skipped.reportDue++; continue; }
    const row = openRow(e, day, close, ahead);
    if (!row) { st.skipped.badIv++; continue; }
    st.rows.push(row);
    opened++;
  }
  st.startedDay ??= day;
  st.lastDay = day;
  st.verdict = takeVerdict(st, day);
  saveState(st, opts.baseDir);
  return { day, opened, closed, summary: statusLine(st, day) };
}

/** One plain line for the Pipeline health page. */
export function statusLine(st: LogState, day: string): string {
  const s = summarize(st, day), t = s.tested;
  if (st.verdict) return `test over on ${st.verdict.day}: ${st.verdict.pass ? "passed" : "not passed"} on ${st.verdict.n} puts, ${s.open} still open`;
  return `${s.rows} puts logged, ${s.open} open; tested rule ${t.n} of ${TARGET_CLOSED} finished`;
}

/** Diag probe body: the reading and, with `rows`, every logged row. */
export function paperLogReport(withRows: boolean, nowMs = Date.now(), env: NodeJS.ProcessEnv = process.env, baseDir?: string) {
  const st = loadState(baseDir);
  const day = st.lastDay ?? etClock(nowMs).etDay;
  return {
    enabled: paperLogEnabled(env), feed: "indicative", orders: "none: log only",
    startedDay: st.startedDay, lastDay: st.lastDay, target: TARGET_CLOSED, endDay: END_DAY,
    verdict: st.verdict, interim: st.verdict === null, skipped: st.skipped, ...summarize(st, day),
    ...(withRows ? { log: st.rows } : {}),
  };
}

/** Should the day run now? After the chain day is published, or once its window
 *  has closed without one (then open rows are still marked, with no entries). */
export function dueNow(lastDay: string | null, captured: boolean, nowMs: number): { run: boolean; day: string } {
  const { mins, etDay } = etClock(nowMs);
  const run = isTradingDay(etDay) && (lastDay === null || lastDay < etDay) && mins >= CHAIN_RUN_AFTER_ET_MINUTES &&
    (captured || mins >= CHAIN_RUN_BEFORE_ET_MINUTES);
  return { run, day: etDay };
}

let timer: ReturnType<typeof setInterval> | null = null;
export function stopPaperLog(): void { if (timer) clearInterval(timer); timer = null; }

export function bootPaperLog(env: NodeJS.ProcessEnv = process.env, intervalMs = CHAIN_TICK_MS): void {
  if (timer || !paperLogEnabled(env)) return;
  let running = false;
  const tick = async () => {
    if (running) return;
    running = true;
    let began = false;
    try {
      const now = Date.now(), captured = isDayCaptured(etClock(now).etDay);
      if (!dueNow(null, captured, now).run) return; // outside the window: the log is not even read
      const { run, day } = dueNow(loadState().lastDay, captured, now);
      if (!run) return;
      began = true;
      beat("options_paper_log", "start");
      const r = await runDay(day, captured, { env });
      const line = `${r.day}: ${r.opened} opened, ${r.closed} closed; ${r.summary}`;
      console.log(`[optionsPaperLog] ${line}`);
      beat("options_paper_log", "finish", "ok", line);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.error("[optionsPaperLog]", msg);
      if (!began) beat("options_paper_log", "start");
      beat("options_paper_log", "finish", "error", `day not logged, retried: ${msg}`);
    } finally { running = false; }
  };
  void tick();
  timer = setInterval(() => void tick(), intervalMs);
  timer.unref?.();
}
