// optionsPaperLog — the log-only sold-put test. Run: npx tsx --test server/optionsPaperLog.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "path";
import { fileURLToPath } from "url";
import {
  bsPut, solveVol, pnl, exitReason, lastSessionBefore, markRow, candidates, openRow, clusterCi, summarize, takeVerdict, matured,
  loadState, logPath, runDay, dueNow, emptyState, paperLogEnabled, fetchFirstReport, fetchQuotes, statusLine, paperLogReport, readEntryPuts,
  PROFIT_TARGET, LOSS_MULT, LIVE_DTE_EXIT, TARGET_CLOSED, END_DAY, MAX_NEW_PER_DAY, type LogRow, type Exit,
} from "./optionsPaperLog";
import type { GetFn } from "./alpacaDataGet";
import type { CspEntryRow } from "./chainCspEntry";
import { chainDayFile } from "./optionsChainArchive";
import { JOB_REGISTRY } from "./jobHeartbeat";
import { DIAG_PROBES } from "./diag";

const here = path.dirname(fileURLToPath(import.meta.url));
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "paperlog-"));
const DAY = "2026-12-01", EXP = "2027-01-15"; // Tuesday; 45 days out
const ENV = { ALPACA_KEY: "k", ALPACA_SECRET: "s", FINNHUB_KEY: "f" } as NodeJS.ProcessEnv;
const near = (a: number, b: number, tol: number, msg?: string) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ""} ${a} vs ${b}`);

const row = (over: Partial<LogRow> = {}): LogRow => ({
  u: "AAA", occ: "AAA270115P00095000", exp: EXP, k: 95, d: DAY, bid: 1.9, ask: 2.1, s0: 100, v: 0.35, ern: null,
  md: DAY, ms: 100, mdl: -0.3, hg: 0, miss: 0, live: null, hold: null, ...over,
});
const entry = (u: string, over: Partial<CspEntryRow> = {}): CspEntryRow => ({
  day: DAY, u, occ: `${u}270115P00095000`, exp: EXP, dte: 45, strike: 95, bid: 1.9, ask: 2.1, mid: 2, spreadPct: 0.1, iv: 0.35, delta: -0.3,
  oi: null, spotImplied: 100, nPuts: 5, nLiquid: 5, reason: "ok", feed: "indicative", ...over,
});

// ── arithmetic against outside numbers ──────────────────────────────────────

test("Black–Scholes put matches an independent value and a finite-difference delta", () => {
  // S 100, K 95, T 0.25, r 4%, vol 35%, computed separately with math.erf in Python
  near(bsPut(100, 95, 0.25, 0.35).px, 4.202253, 1e-4);
  near(bsPut(100, 95, 0.25, 0.35).delta, -0.330785, 1e-5);
  const h = 0.01, fd = (bsPut(100 + h, 95, 0.25, 0.35).px - bsPut(100 - h, 95, 0.25, 0.35).px) / (2 * h);
  near(fd, bsPut(100, 95, 0.25, 0.35).delta, 1e-4);
  assert.deepEqual(bsPut(90, 95, 0, 0.35), { px: 5, delta: -1 });
  assert.deepEqual(bsPut(99, 95, 0, 0.35), { px: 0, delta: 0 });
});

test("solveVol recovers the volatility a price was made with, and refuses an impossible price", () => {
  near(solveVol(100, 95, 0.12, bsPut(100, 95, 0.12, 0.42).px)!, 0.42, 1e-3);
  assert.equal(solveVol(100, 120, 0.12, 5), null, "under intrinsic value: no volatility fits");
});

test("P&L: sold at entry, bought back at exit, at each of the three prices", () => {
  const ex: Exit = { d: "2026-12-10", why: "target", bid: 0.9, ask: 1.1, hg: -12 };
  assert.equal(Math.round(pnl(row(), ex, "mid", false)), 100);
  assert.equal(Math.round(pnl(row(), ex, "limit", false)), 94, "30% of the 10-cent half-spread, twice");
  assert.equal(Math.round(pnl(row(), ex, "full", false)), 80, "sold at the bid, bought at the ask");
  assert.equal(Math.round(pnl(row(), ex, "mid", true)), 88, "the hedge P&L is added");
});

// ── the exit rules ──────────────────────────────────────────────────────────

test("exit constants are the live manager's own", () => {
  const py = fs.readFileSync(path.join(here, "..", "options_manager.py"), "utf8");
  const num = (n: string) => Number(new RegExp(`^${n} = ([\\d.]+)`, "m").exec(py)?.[1]);
  assert.equal(PROFIT_TARGET, num("PROFIT_TARGET_PCT"));
  assert.equal(LOSS_MULT, num("LOSS_LIMIT_MULTIPLIER"));
  assert.equal(LIVE_DTE_EXIT, num("DTE_EXIT_THRESHOLD"));
});

test("both rules take 50% and stop at 2x; only today's rules close at 21 days or before a report", () => {
  const r = row(), q = (m: number) => ({ bid: m - 0.05, ask: m + 0.05 });
  for (const arm of ["live", "hold"] as const) {
    assert.equal(exitReason(arm, r, "2026-12-10", q(0.99)), "target");
    assert.equal(exitReason(arm, r, "2026-12-10", q(1.5)), null);
    assert.equal(exitReason(arm, r, "2026-12-10", q(6.01)), "stop");
    assert.equal(exitReason(arm, r, "2026-12-10", q(5.9)), null);
  }
  assert.equal(exitReason("live", r, "2026-12-24", q(1.5)), null, "22 days left");
  assert.equal(exitReason("live", r, "2026-12-28", q(1.5)), "dte21", "18 days left");
  assert.equal(exitReason("hold", r, "2026-12-28", q(1.5)), null);
  const e = row({ ern: { d: "2026-12-15", h: "bmo" } });
  assert.equal(exitReason("live", e, "2026-12-11", q(1.5)), null);
  assert.equal(exitReason("live", e, "2026-12-14", q(1.5)), "earnings");
  assert.equal(exitReason("hold", e, "2026-12-14", q(1.5)), null);
});

test("the last session before a report: its own when after the close, else the one before, over weekends and holidays", () => {
  assert.equal(lastSessionBefore({ d: "2026-12-15", h: "amc" }), "2026-12-15");
  assert.equal(lastSessionBefore({ d: "2026-12-15", h: "bmo" }), "2026-12-14");
  assert.equal(lastSessionBefore({ d: "2026-12-14", h: "" }), "2026-12-11", "unknown hour is read as before the open; Monday goes back to Friday");
  assert.equal(lastSessionBefore({ d: "2026-11-27", h: "bmo" }), "2026-11-25", "Thanksgiving is not a session");
});

// ── marking ─────────────────────────────────────────────────────────────────

test("markRow: hedge accrues on the old delta, one rule can close while the other keeps going, expiry settles at intrinsic", () => {
  const r = row();
  markRow(r, "2026-12-02", 98, { bid: 2.4, ask: 2.6 });
  assert.equal(r.hg, 60, "short put is long 30 shares; the hedge is short them and gains on a $2 fall");
  assert.equal(r.md, "2026-12-02");
  assert.ok(r.mdl < -0.3, "delta grows as the stock falls");
  assert.equal(r.live, null);
  markRow(r, "2026-12-02", 50, { bid: 9, ask: 9 });
  assert.equal(r.ms, 98, "the same day is never marked twice");
  markRow(r, "2026-12-28", 99, { bid: 1.4, ask: 1.6 });
  assert.equal(r.live?.why, "dte21");
  assert.equal(r.live?.ask, 1.6, "a real quote is stored, not a model price");
  assert.equal(r.hold, null);
  const liveBefore = { ...r.live! };
  markRow(r, EXP, 91, null);
  assert.deepEqual(r.hold, { d: EXP, why: "expiry", bid: 4, ask: 4, hg: r.hg });
  assert.deepEqual(r.live, liveBefore, "a closed rule is not touched again");
  assert.equal(Math.round(pnl(r, r.hold!, "full", false)), 190 - 400, "no spread is paid at expiry");
});

test("markRow: no quote means no decision, no close means the next close carries the move, a split voids the row", () => {
  const r = row();
  markRow(r, "2026-12-28", 99, null);
  assert.equal(r.live, null, "21 days are up but there is no price to close at");
  assert.equal(r.miss, 1);
  markRow(r, "2026-12-29", null, { bid: 0.5, ask: 0.6 });
  assert.equal(r.md, "2026-12-28"); assert.equal(r.miss, 2); assert.equal(r.hold, null);
  const s = row();
  markRow(s, "2026-12-02", 50, null);
  assert.match(s.void!, /split/); assert.equal(s.hg, 0);
  const crash = row();
  markRow(crash, "2026-12-02", 50, { bid: 44, ask: 46 });
  assert.equal(crash.void, undefined, "a real crash still has a quote and must count");
  assert.equal(crash.hold?.why, "stop");
});

test("a perfectly hedged path at the entry volatility nets close to zero (the hedge measures the edge, not the market)", () => {
  // a stock that moves by exactly the entry volatility each session, up and down in turn
  const v = 0.35, step = v / Math.sqrt(365), r = row({ v, bid: 0, ask: 0 });
  const p0 = bsPut(100, 95, 45 / 365, v); r.bid = r.ask = p0.px; r.mdl = p0.delta;
  let s = 100;
  const t0 = Date.parse(`${DAY}T00:00:00Z`);
  for (let i = 1; i <= 44; i++) {
    s *= Math.exp(i % 2 ? step : -step);
    const day = new Date(t0 + i * 86_400_000).toISOString().slice(0, 10), px = bsPut(s, 95, (45 - i) / 365, v).px;
    // hold only: keep the live rule out of the way
    r.live ??= { d: day, why: "dte21", bid: 1, ask: 1, hg: 0 };
    markRow(r, day, s, { bid: px, ask: px });
    if (r.hold) break;
  }
  assert.ok(r.hold);
  const raw = Math.abs(pnl(r, r.hold!, "mid", false)), hedged = Math.abs(pnl(r, r.hold!, "mid", true));
  assert.ok(raw > 60 && hedged < 25, `raw ${raw} hedged ${hedged}`);
});

// ── choosing entries ────────────────────────────────────────────────────────

test("candidates: drawn in an order that ignores price; deep, unusable and recently logged names are cut", () => {
  const es = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"].map((u) => entry(u));
  const a = candidates(es, [], DAY).map((e) => e.u);
  const b = candidates([...es].reverse().map((e) => ({ ...e, bid: 9, ask: 9.5 })), [], DAY).map((e) => e.u);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, candidates(es, [], "2026-12-02").map((e) => e.u), "another day, another order");
  assert.deepEqual(candidates([entry("AAA", { delta: -0.41 }), entry("BBB", { reason: "no_liquid", occ: null })], [], DAY), []);
  assert.deepEqual(candidates([entry("AAA")], [row({ d: "2026-11-27" })], DAY), [], "logged 4 days ago");
  assert.equal(candidates([entry("AAA")], [row({ d: "2026-11-26" })], DAY).length, 1);
});

test("openRow solves the volatility from the quote and refuses a price no volatility fits", () => {
  const r = openRow(entry("AAA"), DAY, 100, null)!;
  near(bsPut(100, 95, 45 / 365, r.v).px, 2, 0.01);
  assert.ok(r.mdl < 0 && r.mdl > -0.5);
  assert.equal(openRow(entry("AAA", { strike: 130 }), DAY, 100, null), null);
});

// ── the reading ─────────────────────────────────────────────────────────────

test("clusterCi: whole weeks are resampled, it repeats exactly, and one week gives no interval", () => {
  const xs = Array.from({ length: 200 }, (_, i) => ({ d: new Date(Date.parse("2026-01-05T00:00:00Z") + Math.floor(i / 10) * 7 * 86_400_000).toISOString().slice(0, 10), x: Math.floor(i / 10) % 2 ? 10 : -10 }));
  const a = clusterCi(xs);
  assert.deepEqual(a, clusterCi(xs));
  assert.equal(a.mean, 0);
  // rows in a week are identical, so the honest interval is that of 20 weeks (about ±4.4), not of 200 rows (±1.4)
  assert.ok(a.hi! > 3 && a.lo! < -3);
  assert.deepEqual(clusterCi(xs.slice(0, 10)), { n: 10, mean: -10, lo: null, hi: null });
  assert.deepEqual(clusterCi([]), { n: 0, mean: null, lo: null, hi: null });
});

test("only rows past expiry are read, so early winners cannot lead the result", () => {
  const win: Exit = { d: "2026-12-05", why: "target", bid: 0.9, ask: 1, hg: 0 };
  const st = emptyState();
  st.rows = [row({ live: win, hold: win }), row({ u: "BBB" }), row({ u: "CCC", void: "x", live: win, hold: win }), row({ u: "DDD", ern: { d: "2026-12-20", h: "amc" }, live: win, hold: win })];
  assert.equal(summarize(st, "2027-01-14").tested.n, 0);
  assert.equal(matured(st.rows, EXP).length, 3);
  const s = summarize(st, EXP);
  assert.equal(s.tested.n, 1, "the report row and the void row are not the tested rule");
  assert.equal(s.withReport.hold.mid.raw.n, 1);
  assert.equal(s.voided, 1); assert.equal(s.open, 1);
  assert.deepEqual(s.exits, { "live:target": 1, "hold:target": 1 });
});

test("the verdict is taken once, needs the full count to pass, and stands", () => {
  const mk = (n: number, x: (i: number) => number) => { const st = emptyState(); st.rows = Array.from({ length: n }, (_, i) => {
    const d = new Date(Date.parse("2026-12-28T00:00:00Z") + (i % 40) * 7 * 86_400_000).toISOString().slice(0, 10);
    const m = 2 - x(i) / 100; const ex: Exit = { d, why: "target", bid: m, ask: m, hg: 0 };
    return row({ d, exp: "2027-10-15", bid: 2, ask: 2, live: ex, hold: ex }); }); return st; };
  const good = mk(TARGET_CLOSED, (i) => 12 + (i % 7) - 3);
  assert.equal(takeVerdict(good, "2027-10-14"), null, "not matured yet");
  const v = takeVerdict(good, "2027-10-15")!;
  assert.equal(v.pass, true); near(v.mean, 12, 0.2);
  good.verdict = v; good.rows = [];
  assert.equal(takeVerdict(good, "2027-11-15"), v, "never re-taken");
  assert.equal(takeVerdict(mk(TARGET_CLOSED, (i) => (i % 40 < 20 ? 100 : -90)), "2027-10-15")!.pass, false, "positive mean, interval across zero");
  const short = mk(100, () => 12);
  assert.equal(takeVerdict(short, "2027-11-01"), null);
  assert.equal(takeVerdict(short, END_DAY)!.pass, false, "the end date closes the test, but too few puts cannot pass");
});

// ── the daily run, over a fake market ───────────────────────────────────────

const etClose = (day: string) => `${day}T20:59:00Z`; // 15:59 ET in winter
interface Fake { close?: Record<string, number>; quote?: Record<string, [number, number]>; day: string; report?: Record<string, unknown[]>; past?: Record<string, number>; failReport?: string[] }
function fakeGet(f: Fake, seen: string[] = []): GetFn {
  const ok = (b: unknown) => ({ ok: true, status: 200, json: async () => b });
  return async (url) => {
    seen.push(url);
    const u = new URL(url);
    if (u.pathname === "/v1beta1/options/snapshots") return ok({ snapshots: Object.fromEntries(u.searchParams.get("symbols")!.split(",").filter((s) => f.quote?.[s]).map((s) => [s, { latestQuote: { bp: f.quote![s][0], ap: f.quote![s][1], t: etClose(f.day) } }])) });
    if (u.pathname === "/v2/stocks/snapshots") return ok(Object.fromEntries(u.searchParams.get("symbols")!.split(",").filter((s) => f.close?.[s]).map((s) => [s, { dailyBar: { c: f.close![s], t: `${f.day}T05:00:00Z` } }])));
    if (u.pathname === "/v2/stocks/bars") { const s = u.searchParams.get("symbols")!; return ok({ bars: f.past?.[s] ? { [s]: [{ c: f.past[s], t: `${u.searchParams.get("start")}T05:00:00Z` }] } : {} }); }
    if (u.hostname === "finnhub.io") { const s = u.searchParams.get("symbol")!; return f.failReport?.includes(s) ? { ok: false, status: 429, json: async () => ({}) } : ok({ earningsCalendar: f.report?.[s] ?? [] }); }
    throw new Error(`unexpected request ${u.hostname}${u.pathname}`);
  };
}
/** a chain day holding one sellable put (delta −0.30) and noise per name */
function writeChain(dir: string, day: string, names: string[]) {
  const fp = chainDayFile(day, dir); fs.mkdirSync(path.dirname(fp), { recursive: true });
  const rec = (u: string, tail: string, delta: number, bid: number, ask: number) => JSON.stringify({ s: `${u}${tail}`, u, t: 1, bid, ask, bsz: 50, asz: 50, iv: 0.35, delta, oi: null, feed: "indicative" });
  fs.writeFileSync(fp, names.flatMap((u) => [rec(u, "270115P00095000", -0.3, 1.9, 2.05), rec(u, "270115C00105000", 0.3, 1.9, 2.05), rec(u, "261204P00095000", -0.3, 1, 1.05)]).join("\n") + "\n{\"s\":\"AAA270115P000950\n");
}

test("runDay: opens the drawn puts, marks them at the next day's real quotes, settles a missed expiry, and only ever reads", async () => {
  const dir = tmp(), names = ["AAA", "BBB", "CCC", "DDD"], seen: string[] = [];
  writeChain(dir, DAY, names);
  assert.equal((await readEntryPuts(DAY, dir)).length, 4, "calls, near expiries and the cut-off line are dropped");
  const close = Object.fromEntries(names.map((n) => [n, 100]));
  const r1 = await runDay(DAY, true, { baseDir: dir, gapMs: 0, env: ENV, get: fakeGet({ day: DAY, close, report: { BBB: [{ symbol: "BBB", date: "2026-12-22", hour: "bmo" }], CCC: [{ symbol: "CCC", date: "2026-12-02", hour: "bmo" }] }, failReport: ["DDD"] }, seen) });
  assert.equal(r1.opened, 2);
  let st = loadState(dir);
  assert.deepEqual(st.rows.map((r) => r.u).sort(), ["AAA", "BBB"]);
  assert.deepEqual(st.rows.find((r) => r.u === "BBB")!.ern, { d: "2026-12-22", h: "bmo" });
  assert.deepEqual(st.skipped, { lookupFailed: 1, noClose: 0, badIv: 0, reportDue: 1 }, "a failed lookup is never read as 'no report'");
  assert.equal((await runDay(DAY, true, { baseDir: dir, gapMs: 0, env: ENV, get: fakeGet({ day: DAY, close }) })).summary, "already logged");

  const d2 = "2026-12-02";
  const r2 = await runDay(d2, false, { baseDir: dir, gapMs: 0, env: ENV, get: fakeGet({ day: d2, close: { AAA: 104, BBB: 103 }, quote: { AAA270115P00095000: [0.9, 1.0], BBB270115P00095000: [1.2, 1.3] } }, seen) });
  assert.equal(r2.closed, 1);
  st = loadState(dir);
  const a = st.rows.find((r) => r.u === "AAA")!;
  assert.equal(a.hold?.why, "target"); assert.equal(a.live?.why, "target");
  assert.deepEqual([a.hold!.bid, a.hold!.ask], [0.9, 1.0]);

  // nothing ran over expiry: the close of the expiry session settles it
  const d3 = "2027-01-19";
  await runDay(d3, false, { baseDir: dir, gapMs: 0, env: ENV, get: fakeGet({ day: d3, close: { BBB: 60 }, past: { BBB: 93 } }, seen) });
  const b = loadState(dir).rows.find((r) => r.u === "BBB")!;
  assert.deepEqual([b.hold!.d, b.hold!.why, b.hold!.bid], [EXP, "expiry", 2]);
  assert.ok(seen.every((u) => /^https:\/\/(data\.alpaca\.markets\/(v1beta1\/options\/snapshots|v2\/stocks\/(snapshots|bars))|finnhub\.io\/api\/v1\/calendar\/earnings)\?/.test(u)), "market data and the earnings calendar only");
  assert.match(statusLine(loadState(dir), d3), /2 puts logged, 0 open; tested rule 1 of 900 finished/);
  const rep = paperLogReport(true, Date.now(), ENV, dir);
  assert.equal(rep.interim, true); assert.equal(rep.log!.length, 2);
  assert.equal(paperLogReport(false, Date.now(), ENV, dir).log, undefined);
});

test("runDay: a failed read saves nothing, so the day is repeated whole; the daily cap holds", async () => {
  const dir = tmp(), names = Array.from({ length: 15 }, (_, i) => `N${String.fromCharCode(65 + i)}`);
  writeChain(dir, DAY, names);
  const bad: GetFn = async () => ({ ok: false, status: 500, json: async () => ({ message: "boom" }) });
  await assert.rejects(runDay(DAY, true, { baseDir: dir, gapMs: 0, env: ENV, get: bad }), /boom/);
  assert.equal(fs.existsSync(logPath(dir)), false);
  const r = await runDay(DAY, true, { baseDir: dir, gapMs: 0, env: ENV, get: fakeGet({ day: DAY, close: Object.fromEntries(names.map((n) => [n, 100])) }) });
  assert.equal(r.opened, MAX_NEW_PER_DAY);
  fs.writeFileSync(logPath(dir), "{broken");
  await assert.rejects(runDay("2026-12-02", false, { baseDir: dir, env: ENV, get: bad }), SyntaxError, "a damaged log is never started over");
});

test("quotes: yesterday's, crossed and offer-less quotes are not today's price; a zero bid is", async () => {
  const snap = (bp: number, ap: number, day = DAY) => ({ latestQuote: { bp, ap, t: etClose(day) } });
  const get: GetFn = async () => ({ ok: true, status: 200, json: async () => ({ snapshots: { A: snap(1, 1.1), B: snap(1, 1.1, "2026-11-30"), C: snap(1.2, 1.1), D: snap(0, 0), E: snap(0, 0.05) } }) });
  assert.deepEqual([...(await fetchQuotes(["A", "B", "C", "D", "E"], DAY, ENV, get)).keys()], ["A", "E"]);
});

test("earnings lookup: first report in the window for that name only; a failure says so", async () => {
  const get = fakeGet({ day: DAY, report: { AAA: [{ symbol: "AAA", date: "2027-01-10", hour: "amc" }, { symbol: "AAA", date: "2026-12-20", hour: "BMO" }, { symbol: "AAAX", date: "2026-12-05" }, { symbol: "AAA", date: "2027-03-01" }] } });
  assert.deepEqual(await fetchFirstReport("AAA", DAY, EXP, ENV, get), { ok: true, report: { d: "2026-12-20", h: "bmo" } });
  assert.deepEqual(await fetchFirstReport("AAA", DAY, EXP, ENV, async () => { throw new Error("net"); }), { ok: false, report: null });
});

// ── when it runs, and what it can touch ─────────────────────────────────────

test("runs once a trading day after the chain day is published, or marks only once that window has closed", () => {
  const at = (iso: string) => Date.parse(iso);
  assert.equal(dueNow(null, false, at("2026-12-01T21:40:00Z")).run, false, "16:40 ET, chain not published");
  assert.deepEqual(dueNow("2026-11-30", true, at("2026-12-01T21:40:00Z")), { run: true, day: DAY });
  assert.equal(dueNow(DAY, true, at("2026-12-01T21:40:00Z")).run, false, "already done");
  assert.equal(dueNow(null, false, at("2026-12-01T23:31:00Z")).run, true, "18:31 ET without a chain day");
  assert.equal(dueNow(null, true, at("2026-12-01T18:00:00Z")).run, false, "13:00 ET");
  assert.equal(dueNow(null, true, at("2026-12-05T22:00:00Z")).run, false, "Saturday");
  assert.equal(dueNow(null, true, at("2026-12-25T22:00:00Z")).run, false, "Christmas");
});

test("off switch and keys; the job registry reads them the same way", () => {
  const job = JOB_REGISTRY.find((j) => j.id === "options_paper_log")!;
  for (const [env, on] of [[ENV, true], [{ ...ENV, VOLTRADE_OPTIONS_PAPER_LOG: "off" }, false], [{ ...ENV, VOLTRADE_OPTIONS_PAPER_LOG: "0" }, false], [{ ...ENV, FINNHUB_KEY: "" }, false], [{}, false]] as Array<[NodeJS.ProcessEnv, boolean]>) {
    assert.equal(paperLogEnabled(env), on);
    assert.equal(job.enabledWhen!(env), on);
  }
});

test("log only: the module holds no order path, and no trading code reads the log", () => {
  const src = ["optionsPaperLog.ts", "alpacaDataGet.ts"].map((f) => fs.readFileSync(path.join(here, f), "utf8")).join("\n");
  const code = src.split("\n").filter((l) => !l.trim().startsWith("//") && !l.trim().startsWith("*")).join("\n");
  assert.doesNotMatch(code, /\/v2\/orders|\/v2\/positions|paper-api|api\.alpaca\.markets|method:|"POST"|"DELETE"|child_process|execPython|pythonRpc/);
  const root = path.join(here, "..");
  const users = [...fs.readdirSync(root).filter((f) => f.endsWith(".py")).map((f) => path.join(root, f)), ...fs.readdirSync(here).filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts")).map((f) => path.join(here, f))]
    .filter((f) => /optionsPaperLog|paper_log\/log|options_paper_log/.test(fs.readFileSync(f, "utf8"))).map((f) => path.basename(f)).sort();
  assert.deepEqual(users, ["bot.ts", "diag.ts", "jobHeartbeat.ts", "optionsPaperLog.ts", "routes.ts"]);
  const bot = fs.readFileSync(path.join(here, "bot.ts"), "utf8");
  assert.equal(bot.split("paperLogReport").length - 1, 2, "bot.ts: the import and the read-only probe, nothing else");
  assert.ok((DIAG_PROBES as readonly string[]).includes("options_paper_log"));
});
