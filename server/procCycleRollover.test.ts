// G.2b battery (2026-12-06): the proactive AIRAC rollover for procedures +
// plates — stage the next cycle to disk, swap at 0901Z from disk while the old
// cycle keeps serving until the new one parses, pre-warm R2 plates under hard
// budgets, expire R2 plates one cycle late.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { cycleAt, type AiracCycle, type CifpStore } from "./cifp";
import { DtppStore, PlateCache, parseDtppMetafile, plateCount } from "./dtpp";
import { decidePlateWork, inPlateNightWindow } from "./plateRolloverFlags";
import { JOB_REGISTRY } from "./jobHeartbeat";
import type { R2Client, R2ListObject } from "./r2Client";
import { createProcRollover, loadAirportRank, prewarmPlan, PREWARM_LIMITS, STAGE_LEAD_MS } from "./procCycleRollover";
import { registerProcedureRoutes } from "./procedures";

const here = path.dirname(fileURLToPath(import.meta.url));
const XML = fs.readFileSync(path.join(here, "__fixtures__", "dtpp_metafile_sample.xml"), "utf-8");
const metaFor = (ident: string) => XML.replace('cycle="2609"', `cycle="${ident}"`);
const A = cycleAt(Date.UTC(2026, 8, 30, 12)); // 2609
const B = cycleAt(A.effectiveMs, 1);            // 2610
const pdf = (n = 1000) => Buffer.concat([Buffer.from("%PDF-1.4\n"), Buffer.alloc(n - 9, 32)]);
const tmp = (tag: string) => fs.mkdtempSync(path.join(os.tmpdir(), `proc-roll-${tag}-`));
// the staging + pre-warm mechanics below are tested inside a window that is always open; the 00:00-04:00 ET
// window itself has its own tests at the end of the file (2026-12-09 replay)
const ALWAYS = () => true;

function dtppFetch(calls: string[], opts: { failAll?: boolean; wrongCycleFor?: string } = {}) {
  return (async (u: string | URL | Request) => {
    const url = String(u);
    calls.push(url);
    if (opts.failAll) return new Response("down", { status: 503 });
    const m = /d-tpp\/(\d{4})\/xml_data/.exec(url);
    if (!m) return new Response("no", { status: 404 });
    return new Response(metaFor(m[1] === opts.wrongCycleFor ? A.ident : m[1]), { status: 200 });
  }) as typeof fetch;
}

/** a CIFP stand-in for the rollover's four calls (the real store is covered in cifp.test.ts) */
function cifpStub(): CifpStore & { staged: string[] } {
  const staged: string[] = [];
  return {
    staged,
    status: () => ({ loaded: false, cycle: null, airports: 0, lastError: null }),
    isLoaded: () => false,
    get: async () => { throw new Error("not loaded in this test"); },
    stage: async (c: AiracCycle) => { staged.push(c.ident); return { ok: true, bytes: 1 }; },
  } as unknown as CifpStore & { staged: string[] };
}

/** an in-memory R2 bucket with the five calls the plate cache uses */
function fakeR2(seed: Record<string, Buffer> = {}) {
  const objs = new Map<string, Buffer>(Object.entries(seed));
  const deleted: string[] = [];
  const puts: string[] = [];
  const heads: string[] = [];
  const client = {
    configured: true,
    async headObject(key: string) { heads.push(key); return { ok: true, exists: objs.has(key), size: objs.get(key)?.length }; },
    async putObject(key: string, body: Buffer | string) { puts.push(key); objs.set(key, Buffer.from(body)); return { ok: true }; },
    async getObject(key: string) { return objs.has(key) ? { ok: true, body: objs.get(key) } : { ok: false, status: 404 }; },
    async listObjects(prefix: string, o: { delimiter?: string } = {}) {
      const keys = Array.from(objs.keys()).filter((k) => k.startsWith(prefix)).sort();
      if (o.delimiter) {
        const pre = Array.from(new Set(keys.map((k) => prefix + k.slice(prefix.length).split(o.delimiter!)[0] + o.delimiter))).filter((p) => p !== prefix + o.delimiter);
        return { ok: true, objects: [], prefixes: pre, truncated: false, pages: 1 };
      }
      return { ok: true, objects: keys.map((k): R2ListObject => ({ key: k, size: objs.get(k)!.length })), prefixes: [], truncated: false, pages: 1 };
    },
    async deleteObjects(keys: string[]) { for (const k of keys) { objs.delete(k); deleted.push(k); } return { ok: true, requested: keys.length, errors: [] }; },
    async getObjectToFile() { throw new Error("unused"); },
    async deleteObject() { throw new Error("unused"); },
  } as unknown as R2Client;
  return { client, objs, deleted, puts, heads };
}

test("rank file: 200 FAA locids in enplanement order, ATL first", () => {
  const r = loadAirportRank();
  assert.equal(r.length, 200);
  assert.equal(r[0], "ATL");
  assert.equal(new Set(r).size, 200);
  const j = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "aircraft", "airport_rank_faa_cy2025.json"), "utf8"));
  assert.match(j.source, /FAA/);
  assert.deepEqual(j.airports.slice(0, 3).map((a: { rank: number }) => a.rank), [1, 2, 3]);
});

test("prewarmPlan: every ranked airport's diagram first, then approaches by rank; deleted charts and unranked airports skipped", () => {
  const idx = parseDtppMetafile(XML);
  const plan = prewarmPlan(idx, ["AUS", "NOPE", "79J"]);
  const iapAus = idx.airports.get("AUS")!.charts.filter((c) => c.code === "IAP").length;
  const iap79 = idx.airports.get("79J")!.charts.filter((c) => c.code === "IAP").length;
  const apd = plan.filter((x) => x.code === "APD");
  assert.deepEqual(apd.map((x) => x.pdf), ["00556AD.PDF"]);
  assert.equal(plan[0].code, "APD");
  assert.equal(plan.length, apd.length + iapAus + iap79);
  const firstIap79 = plan.findIndex((x) => x.airport === "79J" && x.code === "IAP");
  const lastIapAus = plan.map((x) => x.airport === "AUS" && x.code === "IAP").lastIndexOf(true);
  assert.ok(lastIapAus < firstIap79, "approaches follow rank order");
  assert.ok(!plan.some((x) => x.airport === "NOPE"));
  const del = parseDtppMetafile(XML.replace("<pdf_name>00556AD.PDF</pdf_name>\n          <useraction></useraction>", "<pdf_name>00556AD.PDF</pdf_name>\n          <useraction>D</useraction>"));
  assert.ok(!prewarmPlan(del, ["AUS"]).some((x) => x.pdf === "00556AD.PDF"), "a chart deleted this cycle is not warmed");
});

test("stage: the next cycle's metafile goes to disk only after it parses to that cycle; the served index is untouched; idempotent", async () => {
  const dir = tmp("stage");
  const calls: string[] = [];
  const t = Date.parse(A.expires) - 2 * 86_400_000;
  const d = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch(calls, { wrongCycleFor: cycleAt(A.effectiveMs, 2).ident }) });
  d._setIndex(parseDtppMetafile(XML), A);
  const r = await d.stage(B);
  assert.equal(r.ok, true);
  assert.ok(fs.existsSync(path.join(dir, B.ident, "d-tpp_Metafile.xml")));
  assert.equal(d.status().cycle, A.ident, "staging never swaps");
  assert.deepEqual(d.stagedIdents(), [B.ident]);
  assert.deepEqual(await d.stage(B), { ok: true, already: true });
  assert.equal(calls.length, 1, "a staged cycle is not fetched again");
  const C = cycleAt(A.effectiveMs, 2);
  const bad = await d.stage(C);
  assert.equal(bad.ok, false);
  assert.match(String(bad.error), new RegExp(`names cycle ${A.ident}, not ${C.ident}`));
  assert.ok(!fs.existsSync(path.join(dir, C.ident)), "a wrong file is never staged");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("rollover: staged within the lead, swapped from disk after 0901Z with no FAA call, the old cycle served until then", async () => {
  const dir = tmp("swap");
  const calls: string[] = [];
  let t = B.effectiveMs - STAGE_LEAD_MS - 60_000;
  const d = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch(calls) });
  d._setIndex(parseDtppMetafile(XML), A);
  const cifp = cifpStub();
  const plates = new PlateCache({ r2: null, dir: tmp("tmpplates") });
  const roll = createProcRollover({ window: ALWAYS, stores: () => ({ dtpp: d, cifp, plates }), now: () => t, rank: () => ["AUS"], log: () => {}, logError: () => {} });

  await roll.tick();
  assert.equal(roll.status().stage, null, "outside the lead window nothing is staged");
  t += 120_000; // inside the 7-day lead
  await roll.tick();
  assert.equal(roll.status().stage?.cycle, B.ident);
  assert.deepEqual(cifp.staged, [B.ident], "CIFP staged alongside");
  assert.equal(d.status().cycle, A.ident);
  const fetchesBefore = calls.length;

  t = B.effectiveMs + 60_000; // 0902Z on the effective day
  await roll.tick();
  assert.equal(d.status().cycle, B.ident, "swapped");
  assert.equal(calls.length, fetchesBefore, "the swap read the staged file, not the FAA");
  const s = roll.status();
  assert.deepEqual(s.swaps.map((x) => [x.store, x.from, x.to]), [["dtpp", A.ident, B.ident]]);
  assert.equal(s.lastError, null);
  assert.equal(s.prewarm[0].stoppedBy, "no R2: the /tmp plate cache is a small LRU, not pre-warmed");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("rollover: a staged file that does not parse and an unreachable FAA leave the OLD cycle serving, loudly", async () => {
  const dir = tmp("bad");
  fs.mkdirSync(path.join(dir, B.ident), { recursive: true });
  fs.writeFileSync(path.join(dir, B.ident, "d-tpp_Metafile.xml"), `<digital_tpp cycle="${B.ident}"></digital_tpp>`);
  const calls: string[] = [];
  const t = B.effectiveMs + 60_000;
  const d = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch(calls, { failAll: true }) });
  d._setIndex(parseDtppMetafile(XML), A);
  const errs: string[] = [];
  const roll = createProcRollover({ window: ALWAYS,
    stores: () => ({ dtpp: d, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("p") }) }),
    now: () => t, rank: () => ["AUS"], log: () => {}, logError: (m) => errs.push(m),
  });
  await roll.tick();
  assert.equal(d.status().cycle, A.ident, "the old index keeps serving");
  assert.match(String(d.status().lastError?.message), /staged metafile parsed to zero airports/);
  assert.ok(errs.some((m) => m.includes(`d-TPP still serves ${A.ident} after ${B.ident} took effect`)));
  assert.match(String(roll.status().lastError?.message), /still serves/);
  fs.rmSync(dir, { recursive: true, force: true });
});

function warmRig(opts: { seed?: Record<string, Buffer>; pdfFails?: boolean; limits?: Partial<typeof PREWARM_LIMITS>; pdfBytes?: number } = {}) {
  const dir = tmp("warm");
  let t = Date.UTC(2026, 8, 20, 12); // mid-2609, far from the next cycle
  const metaCalls: string[] = [];
  const d = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch(metaCalls) });
  const r2 = fakeR2(opts.seed);
  const pdfCalls: string[] = [];
  const plates = new PlateCache({
    r2: r2.client, dir: tmp("pl"),
    fetchImpl: (async (u: string | URL | Request) => {
      pdfCalls.push(String(u));
      return opts.pdfFails ? new Response("x", { status: 500 }) : new Response(pdf(opts.pdfBytes), { status: 200 });
    }) as typeof fetch,
  });
  const sleeps: number[] = [];
  const roll = createProcRollover({ window: ALWAYS,
    stores: () => ({ dtpp: d, cifp: cifpStub(), plates }),
    now: () => t, rank: () => ["AUS", "79J"],
    sleep: async (ms) => { sleeps.push(ms); t += ms; },
    limits: opts.limits, log: () => {}, logError: () => {},
  });
  return { roll, r2, pdfCalls, metaCalls, sleeps, dir, cur: cycleAt(t) };
}

test("pre-warm: HEAD first, FAA + PUT only for a missing plate, one at a time with a pause; the index is not kept in memory", async () => {
  const held = `plates/${A.ident}/00556AD.PDF`;
  const w = warmRig({ seed: { [held]: pdf(5000) } });
  await w.roll.tick();
  const p = w.roll.status().prewarm.find((x) => x.cycle === A.ident)!;
  const plan = prewarmPlan(parseDtppMetafile(XML), ["AUS", "79J"]);
  assert.equal(p.planned, plan.length);
  assert.equal(p.done, true);
  assert.equal(p.stoppedBy, "plan complete");
  assert.equal(p.held, 1, "the diagram already in R2 is HEADed, not downloaded");
  assert.equal(p.fetched, plan.length - 1);
  assert.equal(w.pdfCalls.length, plan.length - 1);
  assert.ok(!w.pdfCalls.some((u) => u.endsWith("/00556AD.PDF")));
  assert.equal(w.r2.puts.length, plan.length - 1);
  assert.ok(w.r2.puts.every((k) => k.startsWith(`plates/${A.ident}/`)));
  assert.equal(w.sleeps.length, plan.length - 1, "a pause after every FAA fetch");
  assert.ok(w.sleeps.every((ms) => ms === PREWARM_LIMITS.pauseMs));
  await w.roll.tick();
  assert.equal(w.pdfCalls.length, plan.length - 1, "a finished cycle is not warmed again");
  fs.rmSync(w.dir, { recursive: true, force: true });
});

test("pre-warm budgets: bytes per cycle end it; time per run pauses and resumes where it stopped; consecutive errors stop it", async () => {
  const bytes = warmRig({ pdfBytes: 1000, limits: { maxBytesPerCycle: 3000 } });
  await bytes.roll.tick();
  const pb = bytes.roll.status().prewarm[0];
  assert.equal(pb.fetched, 3);
  assert.equal(pb.done, true);
  assert.match(String(pb.stoppedBy), /^byte budget \(3000 bytes\) reached at 3 of/);

  const time = warmRig({ limits: { maxMsPerRun: 1000, pauseMs: 400 } });
  await time.roll.tick();
  const t1 = time.roll.status().prewarm[0];
  assert.equal(t1.fetched, 3, "400 ms pauses: the 4th item would start past the 1000 ms run budget");
  assert.equal(t1.done, false);
  assert.equal(t1.stoppedBy, "time budget for this run; resumes next tick");
  await time.roll.tick();
  const t2 = time.roll.status().prewarm[0];
  assert.equal(t2.fetched, 6);
  assert.equal(t2.pos, 6, "resumed, nothing fetched twice");
  assert.equal(new Set(time.pdfCalls).size, time.pdfCalls.length);

  const errs = warmRig({ pdfFails: true });
  await errs.roll.tick();
  const pe = errs.roll.status().prewarm[0];
  assert.equal(pe.errors, PREWARM_LIMITS.maxConsecutiveErrors);
  assert.equal(pe.done, false);
  assert.match(String(pe.stoppedBy), /5 consecutive errors .*FAA d-TPP HTTP 500/);
  assert.equal(errs.r2.puts.length, 0, "nothing stored on failure");
  for (const w of [bytes, time, errs]) fs.rmSync(w.dir, { recursive: true, force: true });
});

test("expiry: R2 plates of cycles older than the previous one are deleted; previous, current, next and non-cycle keys never", async () => {
  const t = Date.UTC(2026, 8, 20, 12); // in 2609: previous is 2608
  const seed: Record<string, Buffer> = {};
  for (const c of ["2606", "2607", "2608", "2609", "2610"]) for (const n of ["A.PDF", "B.PDF"]) seed[`plates/${c}/${n}`] = pdf(100);
  seed["plates/README.txt"] = Buffer.from("x");
  seed["plates/abcd/A.PDF"] = pdf(100);
  seed["archive/aircraft/2026-09-01/00.jsonl.gz"] = Buffer.from("x");
  const r2 = fakeR2(seed);
  const plates = new PlateCache({ r2: r2.client, dir: tmp("ex") });
  const d = new DtppStore({ dir: tmp("exd"), now: () => t, fetchImpl: dtppFetch([]) });
  const roll = createProcRollover({ window: ALWAYS, env: { VOLTRADE_PLATE_EXPIRY: "1" }, stores: () => ({ dtpp: d, cifp: cifpStub(), plates }), now: () => t, rank: () => [], log: () => {}, logError: () => {} });
  await roll.tick();
  assert.deepEqual(r2.deleted.sort(), ["plates/2606/A.PDF", "plates/2606/B.PDF", "plates/2607/A.PDF", "plates/2607/B.PDF"]);
  const e = roll.status().expiry!;
  assert.equal(e.keepFrom, "2608");
  assert.deepEqual(e.cycles, ["2606", "2607"]);
  assert.equal(e.deleted, 4);
  for (const k of ["plates/2608/A.PDF", "plates/2609/A.PDF", "plates/2610/A.PDF", "plates/README.txt", "plates/abcd/A.PDF", "archive/aircraft/2026-09-01/00.jsonl.gz"]) assert.ok(r2.objs.has(k), k);
  await roll.tick();
  assert.equal(r2.deleted.length, 4, "once a day");
});

test("procedures status reports the rollover (Law V); registration can leave the timer off", async () => {
  const app = express();
  const d = new DtppStore({ dir: tmp("st"), now: () => Date.UTC(2026, 8, 30, 12), fetchImpl: dtppFetch([]) });
  registerProcedureRoutes(app, { dtpp: d, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("stp") }), now: () => Date.UTC(2026, 8, 30, 12), filedPlan: () => null, metar: async () => null }, { rollover: false });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  try {
    const j = await (await fetch(`http://127.0.0.1:${(srv.address() as AddressInfo).port}/api/data/procedures/status`)).json();
    assert.ok(j.rollover);
    assert.equal(typeof j.rollover.cycleInForce, "string");
    assert.equal(j.rollover.lastTickAt, null, "the timer was not started");
    assert.ok(j.rollover.nextCycle.stagesFrom);
    assert.equal(j.rollover.prewarmLimits.airports, 200);
    assert.ok(Array.isArray(j.dtpp.staged));
  } finally {
    srv.close();
  }
});

// ── 2026-12-09 replay (lead review): expiry off by default, the night window, the switch and the heartbeat,
// the shrink guard on a next-cycle metafile ────────────────────────────────────────────────────────────
/** the fixture for `ident`, keeping only the first `keep` chart records (a cut metafile) */
function cutMeta(ident: string, keep: number): string {
  let n = 0;
  return metaFor(ident).replace(/\s*<record>[\s\S]*?<\/record>/g, (m) => (n++ < keep ? m : ""));
}

test("expiry is OFF by default: across a full tick sequence not one delete is issued; status says what it would remove", async () => {
  let t = Date.UTC(2026, 8, 20, 12); // in 2609: previous is 2608
  const seed: Record<string, Buffer> = {};
  for (const c of ["2606", "2607", "2608", "2609"]) for (const n of ["A.PDF", "B.PDF"]) seed[`plates/${c}/${n}`] = pdf(100);
  const r2 = fakeR2(seed);
  const plates = new PlateCache({ r2: r2.client, dir: tmp("exoff") });
  const d = new DtppStore({ dir: tmp("exoffd"), now: () => t, fetchImpl: dtppFetch([]) });
  const roll = createProcRollover({ window: ALWAYS, env: {}, stores: () => ({ dtpp: d, cifp: cifpStub(), plates }), now: () => t, rank: () => [], log: () => {}, logError: () => {} });
  for (let k = 0; k < 6; k++) { await roll.tick(); t += 26 * 3_600_000; } // six ticks over six days: the daily expiry ran each day
  assert.deepEqual(r2.deleted, [], "no delete call with VOLTRADE_PLATE_EXPIRY unset");
  assert.equal(r2.objs.size, 8, "every object is still there");
  const e = roll.status().expiry as { off: true; note: string; wouldRemove: Array<{ cycle: string; objects: number; bytes: number; atLeast: boolean }> };
  assert.equal(e.off, true);
  assert.match(e.note, /^expiry off \(owner decision, VOLTRADE_PLATE_EXPIRY\)$/);
  assert.ok(e.wouldRemove.length >= 2 && e.wouldRemove.every((w) => w.objects === 2 && w.bytes === 200 && !w.atLeast));
  assert.equal(roll.status().switches.VOLTRADE_PLATE_EXPIRY, "off (owner decision)");
  // the same with the switch explicitly off, and a value that is not "on"
  for (const v of ["0", "off", "maybe"]) {
    const r = fakeR2(seed);
    const p = new PlateCache({ r2: r.client, dir: tmp("exoff2") });
    const ro = createProcRollover({ window: ALWAYS, env: { VOLTRADE_PLATE_EXPIRY: v }, stores: () => ({ dtpp: d, cifp: cifpStub(), plates: p }), now: () => t, rank: () => [], log: () => {}, logError: () => {} });
    await ro.tick();
    assert.deepEqual(r.deleted, [], v);
  }
});

test("night window: walking a day in 5-minute steps, staging and pre-warm only 00:00-04:00 ET; the swap check always; off = nothing", () => {
  const midnightEt = Date.parse("2026-12-09T05:00:00Z"); // 00:00 EST
  for (let m = 0; m < 24 * 60; m += 5) {
    const t = midnightEt + m * 60_000;
    const on = decidePlateWork(t, {});
    assert.equal(on.swap, true, `minute ${m}`);
    assert.equal(on.stage, m < 240, `minute ${m}`);
    assert.equal(on.prewarm, m < 240, `minute ${m}`);
    assert.equal(on.expiry, "preview");
    const off = decidePlateWork(t, { VOLTRADE_PLATE_ROLLOVER: "0" });
    assert.deepEqual([off.swap, off.stage, off.prewarm, off.expiry], [false, false, false, "none"]);
  }
  // summer time: 00:00 EDT is 04:00Z
  assert.equal(inPlateNightWindow(Date.parse("2026-07-01T04:00:00Z")), true);
  assert.equal(inPlateNightWindow(Date.parse("2026-07-01T08:00:00Z")), false);
  assert.equal(decidePlateWork(0, { VOLTRADE_PLATE_EXPIRY: "1" }).expiry, "delete");
});

test("a pre-warm run still going at 04:00 ET stops at its next loop check and resumes the next night; nothing runs by day", async () => {
  const dir = tmp("win");
  let t = Date.parse("2026-09-20T07:59:00Z"); // 03:59 EDT, mid-2609
  const d = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch([]) });
  const r2 = fakeR2();
  const pdfCalls: string[] = [];
  const plates = new PlateCache({ r2: r2.client, dir: tmp("winp"), fetchImpl: (async (u: string | URL | Request) => { pdfCalls.push(String(u)); return new Response(pdf(), { status: 200 }); }) as typeof fetch });
  const roll = createProcRollover({
    env: {}, stores: () => ({ dtpp: d, cifp: cifpStub(), plates }), now: () => t, rank: () => ["AUS", "79J"],
    sleep: async (ms) => { t += ms; }, limits: { pauseMs: 30_000 }, log: () => {}, logError: () => {},
  });
  await roll.tick();
  const w1 = roll.status().prewarm[0];
  assert.equal(w1.stoppedBy, "the 00:00-04:00 ET window ended; resumes next night");
  assert.equal(w1.fetched, 2, "03:59 + 2 x 30 s pauses: the third plate would start at 04:00");
  assert.equal(w1.done, false);
  t = Date.parse("2026-09-20T15:00:00Z"); // 11:00 EDT, NYSE open
  await roll.tick();
  assert.equal(pdfCalls.length, 2, "nothing fetched by day");
  t = Date.parse("2026-09-21T04:10:00Z"); // 00:10 EDT the next night
  await roll.tick();
  const w2 = roll.status().prewarm[0];
  assert.ok(w2.fetched > 2 && w2.pos > 2, "resumed where it stopped");
  assert.equal(new Set(pdfCalls).size, pdfCalls.length, "nothing fetched twice");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("switch + heartbeat: off = no timer, no staging, no swap, no guard, and its job row reads off, not missing; on = one beat per night", async () => {
  const { evaluateJob } = await import("./jobHeartbeat");
  const { jobRows } = await import("./freshnessTable");
  const ids = JOB_REGISTRY.map((j) => j.id);
  assert.equal(ids.filter((i) => i === "plate_rollover_nightly").length, 1);
  assert.equal(new Set(ids).size, ids.length);
  const spec = JOB_REGISTRY.find((j) => j.id === "plate_rollover_nightly")!;
  const evening = Date.parse("2026-12-09T23:00:00Z");
  const off = evaluateJob(spec, undefined, evening, { env: { VOLTRADE_PLATE_ROLLOVER: "0" } });
  assert.equal(off.status, "not_due");
  assert.match(off.reason, /^disabled: VOLTRADE_PLATE_ROLLOVER off/);
  assert.equal(jobRows([{ id: spec.id, label: spec.label, status: off.status, disabled: true, last_finish_at: null, schedule: off.schedule }], evening)[0].status, "off");
  assert.equal(evaluateJob(spec, undefined, evening, { env: {} }).status, "missing", "control: on and never run is missing");

  // off: the job does nothing and the store has no guard (as on main before the rollover)
  const dir = tmp("off");
  const calls: string[] = [];
  let t = B.effectiveMs - 2 * 86_400_000; // inside the lead
  const dOff = new DtppStore({ dir, now: () => t, fetchImpl: dtppFetch(calls), shrinkGuard: false });
  dOff._setIndex(parseDtppMetafile(XML), A);
  const beats: string[] = [];
  const rOff = createProcRollover({ window: ALWAYS, env: { VOLTRADE_PLATE_ROLLOVER: "0" }, stores: () => ({ dtpp: dOff, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("offp") }) }), now: () => t, rank: () => ["AUS"], beat: (j, ph) => beats.push(`${j}:${ph}`), log: () => {}, logError: () => {} });
  rOff.start();
  assert.equal(rOff.status().lastTickAt, null, "start() set no timer");
  await rOff.tick();
  assert.equal(calls.length, 0, "no staging fetch");
  assert.equal(rOff.status().stage, null);
  assert.deepEqual(beats, []);
  rOff.stop();

  // on: one start + one finish beat per ET night, however many ticks
  const d = new DtppStore({ dir: tmp("on"), now: () => t, fetchImpl: dtppFetch([]) });
  d._setIndex(parseDtppMetafile(XML), A);
  const rOn = createProcRollover({ window: ALWAYS, env: {}, stores: () => ({ dtpp: d, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("onp") }) }), now: () => t, rank: () => ["AUS"], beat: (j, ph) => beats.push(`${j}:${ph}`), log: () => {}, logError: () => {} });
  await rOn.tick(); t += 5 * 60_000; await rOn.tick(); t += 5 * 60_000; await rOn.tick();
  assert.deepEqual(beats, ["plate_rollover_nightly:start", "plate_rollover_nightly:finish"]);
  t += 86_400_000;
  await rOn.tick();
  assert.equal(beats.length, 4, "the next night beats again");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("shrink guard: a next-cycle metafile with under 90% of the served plates is refused, not staged, and at the change the old cycle stays; the job row says so", async () => {
  const served = parseDtppMetafile(XML);
  const n = plateCount(served);
  const dir = tmp("guard");
  const calls: string[] = [];
  let t = B.effectiveMs - 2 * 86_400_000;
  // the FAA as it would answer: the next cycle's file is the cut one, the served cycle's file is intact
  const cut = (async (u: string | URL | Request) => {
    calls.push(String(u));
    const m = /d-tpp\/(\d{4})\/xml_data/.exec(String(u));
    return new Response(m && m[1] === B.ident ? cutMeta(B.ident, 5) : metaFor(m ? m[1] : A.ident), { status: 200 });
  }) as typeof fetch;
  const d = new DtppStore({ dir, now: () => t, fetchImpl: cut });
  d._setIndex(served, A);
  assert.ok(plateCount(parseDtppMetafile(cutMeta(B.ident, 5))) < 0.9 * n, "the cut file really is under 90%");
  const r = await d.stage(B);
  assert.equal(r.ok, false);
  assert.match(String(r.error), new RegExp(`shrink guard: cycle ${B.ident} lists \\d+ plates, under 90% of the ${n} in served cycle ${A.ident}; the served cycle stays`));
  assert.ok(!fs.existsSync(path.join(dir, B.ident)), "a refused file is never staged");
  const g = d.status().shrinkGuard as { cycle: string; plates: number; servedPlates: number };
  assert.equal(g.cycle, B.ident);
  assert.equal(g.servedPlates, n);
  // at the change, the on-demand load meets the same cut file: the old cycle keeps serving
  t = B.effectiveMs + 60_000;
  const got = await d.get();
  assert.equal(d.status().cycle, A.ident);
  assert.equal(plateCount(got.idx), n, "the old cycle's full index is what serves");
  assert.match(String(d.status().lastError?.message), /shrink guard/);
  // the job row (its finish beat) names the refusal
  const beats: Array<{ phase: string; status?: string; detail?: string }> = [];
  t = B.effectiveMs - 2 * 86_400_000;
  const d2 = new DtppStore({ dir: tmp("guard2"), now: () => t, fetchImpl: cut });
  d2._setIndex(served, A);
  const roll = createProcRollover({ window: ALWAYS, env: {}, stores: () => ({ dtpp: d2, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("gp") }) }), now: () => t, rank: () => ["AUS"], beat: (_j, phase, status, detail) => beats.push({ phase, status, detail }), log: () => {}, logError: () => {} });
  await roll.tick();
  const fin = beats.find((b) => b.phase === "finish")!;
  assert.equal(fin.status, "error");
  assert.match(String(fin.detail), /^shrink guard: cycle/);
  assert.match(JSON.stringify(roll.status().shrinkGuard), /shrink guard/);
  // control: an intact next cycle stages, and with the guard off (switch off) even the cut file loads, as on main
  const d3 = new DtppStore({ dir: tmp("guard3"), now: () => t, fetchImpl: dtppFetch([]) });
  d3._setIndex(served, A);
  assert.equal((await d3.stage(B)).ok, true);
  t = B.effectiveMs + 60_000;
  const d4 = new DtppStore({ dir: tmp("guard4"), now: () => t, fetchImpl: cut, shrinkGuard: false });
  d4._setIndex(served, A);
  await d4.get();
  assert.equal(d4.status().cycle, B.ident);
  assert.equal(d4.status().shrinkGuard, "off");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("a failed swap is retried for two hours after the change, then left to the stores' lazy reload: no fetch or parse by day", async () => {
  // 2612 takes effect 2026-11-26 09:01Z (04:01 EST)
  const C = cycleAt(Date.UTC(2026, 10, 27, 12));
  const P = cycleAt(C.effectiveMs, -1);
  const calls: string[] = [];
  let t = C.effectiveMs + 30 * 60_000; // 04:31 EST
  const d = new DtppStore({ dir: tmp("retry"), now: () => t, fetchImpl: dtppFetch(calls, { failAll: true }) });
  d._setIndex(parseDtppMetafile(XML), P);
  const roll = createProcRollover({ env: {}, stores: () => ({ dtpp: d, cifp: cifpStub(), plates: new PlateCache({ r2: null, dir: tmp("rp") }) }), now: () => t, rank: () => [], log: () => {}, logError: () => {} });
  await roll.tick();
  const atChange = calls.length;
  assert.ok(atChange > 0, "the swap is tried at the change");
  for (const hoursAfter of [6, 7, 9, 11]) { // 10:01 to 15:01 EST, NYSE open
    t = C.effectiveMs + hoursAfter * 3_600_000;
    await roll.tick();
  }
  assert.equal(calls.length, atChange, "no FAA fetch, so no metafile parse, by day");
  assert.equal(d.status().cycle, P.ident, "the old cycle serves until a request or the next night");
});
