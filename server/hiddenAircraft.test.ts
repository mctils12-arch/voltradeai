// An aircraft on the FAA's private list answers like one nobody ever heard. Two made-up
// aircraft: LISTED was received, recorded, filed a plan and landed; NEVER was not. Every
// answer about the first must be the answer about the second, for a visitor and for the
// signed-in owner, whatever was built before the list came in.
import test, { after, before } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import express from "express";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { nNumberToIcao } from "../shared/nNumber";
import { registerAircraftFindRoute, type FindDeps } from "./aircraftFind";
import { filedPlanFromSwim } from "./aircraftFindFiled";
import { publishFixes, subscribeFixes, subscribeWithheldFixes, type FixBatch } from "./aircraftFixBus";
import { registerAircraftDayTraceRoute } from "./aircraftDayTrace";
import { distinctArchivedAircraft, _resetAircraftEntityCache } from "./aircraftEntities";
import { registerAircraftGroupRoute } from "./aircraftGroupFind";
import { mapPointAircraft } from "./aircraftTiling";
import { registerAircraftTrackDataRoutes, scanArchiveForRegs } from "./aircraftTrackData";
import { ArrivalTracker, type ArrivalFix, type Landing } from "./airportArrivals";
import { board, KCLT, landingView } from "./arrivalLog";
import { archiveAircraft, recentTrack, recentTrackCached, streamJsonlLines, type AircraftPoint } from "./datacoreArchive";
import { registerFiledRoute } from "./filedRoute";
import { planHold } from "./filedPlanPrivacy";
import { registerFlightPlanHistoryRoutes } from "./flightPlanHistory";
import { PlanVersionStore } from "./flightPlanVersionStore";
import { DeviationTracker, HistoryIndex, registerFlightPlanRoutes, RouteDbClient, type PlanContext } from "./flightPlans";
import { GlobalSnapshot } from "./globalSnapshot";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { isHidden, nothingHidden, onHiddenChange, shownRows, withheldRows } from "./hiddenAircraft";
import { IndustryLadd, setIndustryLaddForTests } from "./industryLadd";
import { mapOpenSkyStates } from "./openskyGlobal";
import { ownerAccess } from "./ownerAccess";
import { OwnerPlaneView, registerOwnerPlaneRoutes } from "./ownerPlaneView";
import { querySnapshot, queryWindow } from "./queryEngine";
import { SwimCapture } from "./swimCapture";
import { SwimPlanStore, type SwimFlightMessage } from "./swimSfdps";
import { UpstreamGovernor } from "./adsbGovernor";
import { shownTracked, type TrackedPlane } from "./trackedPlanes";
import { TrackedPlaneLog, readTrackedLogRows, trackedLogSummary } from "./trackedPlaneLog";

const T0 = Date.UTC(2026, 11, 29, 18, 0), MIN = 60_000;
const TOKEN = "b".repeat(64), OWNER = { cookie: `session=${TOKEN}` };
const LISTED = "N98765", NEVER = "N98764", OTHER = "N98763", FOREIGN = "ZZTST";
const hex = (n: string) => nNumberToIcao(n) as string;
const HL = hex(LISTED), HN = hex(NEVER), HO = hex(OTHER), HF = "f0f0f1";
const LIST = [...Array.from({ length: 120 }, (_, i) => `ZZ9Q${String(i).padStart(3, "0")}`), LISTED, FOREIGN].join("\n");

const raw = (n: string, h: string, o: Record<string, unknown> = {}) => ({ hex: h, r: n, flight: `${n}  `, t: "GLF6", lat: 35.2, lon: -80.9, alt_baro: 12000, gs: 300, track: 90, seen: 1, seen_pos: 1, ...o });
const point = (n: string, h: string, o: Partial<AircraftPoint> = {}): AircraftPoint => ({ icao24: h, callsign: n, registration: n, lat: 35.2, lon: -80.9, altitude_m: 3600, on_ground: false, velocity_ms: 150, heading: 90, type: "GLF6", category: "A3", ...o } as AircraftPoint);
const msg = (callsign: string, o: Partial<SwimFlightMessage> = {}): SwimFlightMessage => ({
  gufi: `g-${callsign}`, callsign, departure: "KCLT", arrival: "KTEB", cruiseAltFt: 41000, routeText: "KCLT.KILNS3.AUDII..GVE.J75.MXE..KTEB", routePoints: [], messageType: "FH",
  isAmendment: false, isCancellation: false, isCompleted: false, timestamp: T0 - MIN, departureTime: T0 - 30 * MIN, arrivalTime: T0 + 60 * MIN, arrivalTimeActual: false, position: null, flightStatus: "ACTIVE", ...o,
});

let tmp = "", archive = "", ladd: IndustryLadd, server: Server, base = "", swim: SwimPlanStore, snapshot: GlobalSnapshot, log: TrackedPlaneLog, global: ReturnType<typeof registerGlobalAircraftRoutes>;
const realNow = Date.now;
const tracked: TrackedPlane[] = [LISTED, OTHER].map((reg) => ({ reg, added_at: 1, hex: hex(reg), last_seen: null, last_pos: null }) as unknown as TrackedPlane);
/** the owner's saved list as the routes see it */
let saved = tracked;

before(async () => {
  Date.now = () => T0;
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), "hidden-"));
  archive = path.join(tmp, "datacore_archive");
  ladd = new IndustryLadd(path.join(tmp, "private_aircraft"), () => T0);
  setIndustryLaddForTests(ladd);
  assert.equal(nothingHidden(), true);

  // everything that was kept before there was a list
  for (let i = 40; i >= 0; i--) archiveAircraft([LISTED, OTHER].map((n, k) => point(n, hex(n), { lat: 35.2 + k + i / 100, lon: -80.9 - i / 50 })), [], archive, T0 - i * MIN, 1);
  log = new TrackedPlaneLog({ tracked: () => tracked, baseDir: archive, now: () => T0, readFree: () => 50 * 1024 ** 3 } as ConstructorParameters<typeof TrackedPlaneLog>[0]);
  log.ingest({ provider: "adsblol", origin: "tracked", fetchedAt: T0, upstreamNowMs: T0, aircraft: [point(LISTED, HL, { seen_pos: 1 } as Partial<AircraftPoint>)] });
  tracked[0].last_seen = T0 - MIN; tracked[0].last_pos = { la: 35.2, lo: -80.9, al: 3600 };
  const versions = new PlanVersionStore({});
  swim = new SwimPlanStore({ onPlanContent: (p, m, now) => { versions.record(p, m, now); } });
  for (const n of [LISTED, OTHER]) swim.upsert(msg(n), T0 - MIN);
  const hold = planHold(() => ladd.state().ready), isLadd = () => false;
  const ctx: PlanContext = {
    routeDb: new RouteDbClient({ now: () => T0, batchWindowMs: 1, fetchImpl: (async () => new Response("nf", { status: 404 })) as unknown as typeof fetch }),
    history: new HistoryIndex({ now: () => T0, scan: async () => new Map() }), swim, versions, tracker: new DeviationTracker(), now: () => T0,
    recentFixes: async (h) => recentTrackCached("aircraft", h), historyBudgetMs: 200, isLadd, holdPlan: hold,
  };
  onHiddenChange(() => { swim.dropHidden(); versions.dropHidden(); });

  const app = express();
  app.use(express.json());
  const gate: express.RequestHandler = (req, res, next) => { if ((req as unknown as { cookies?: { session?: string } }).cookies?.session === TOKEN || /session=b{64}/.test(req.headers.cookie ?? "")) next(); else res.status(401).json({}); };
  app.use(ownerAccess(gate));
  const upstream = (async (url: string) => new Response(JSON.stringify({ now: T0 / 1000, ac: [raw(LISTED, HL), raw(OTHER, HO)].filter((a) => url.toLowerCase().includes(a.hex) || url.includes(a.r)) }), { status: 200, headers: { "content-type": "application/json" } })) as unknown as typeof fetch;
  global = registerGlobalAircraftRoutes(app, { env: { GLOBAL_SWEEP_ENABLED: "0" } as NodeJS.ProcessEnv, fetchImpl: upstream, sites: [], baseDir: archive, now: () => T0, readFree: () => 50 * 1024 ** 3 });
  snapshot = global.snapshot;
  const find: FindDeps = {
    snapshot, tracked: () => shownTracked(saved), publish: (b) => publishFixes(b), now: () => T0, governor: new UpstreamGovernor({ now: () => T0 } as never), fetchImpl: upstream,
    lastArchived: async (h) => { const t = await recentTrack("aircraft", h, archive); return t.length ? t[t.length - 1] : null; }, filedPlan: filedPlanFromSwim(() => swim, isLadd, () => T0, hold),
  };
  registerAircraftFindRoute(app, find);
  registerAircraftGroupRoute(app, { snapshot, info: () => ({}) } as never);
  registerFiledRoute(app, { store: () => swim, isLadd, hold, now: () => T0 });
  registerFlightPlanRoutes(app, ctx);
  registerFlightPlanHistoryRoutes(app, ctx);
  registerAircraftTrackDataRoutes(app, { baseDir: archive, now: () => T0, env: {} as NodeJS.ProcessEnv, tracked: () => shownTracked(saved), faaByReg: (r) => nNumberToIcao(r) });
  registerAircraftDayTraceRoute(app, { now: () => T0, fetchImpl: (async (u: string) => (u.includes(HL) ? new Response(JSON.stringify({ icao: HL, r: LISTED, timestamp: T0 / 1000 - 600, trace: [[0, 35, -80, 1000], [60, 35.1, -80, 1200]] }), { status: 200 }) : new Response("", { status: 404 }))) as unknown as typeof fetch });
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
after(() => { global.stop(); server.closeAllConnections?.(); server.close(); setIndustryLaddForTests(null); Date.now = realNow; fs.rmSync(tmp, { recursive: true, force: true }); });

const get = async (url: string, headers: Record<string, string> = {}) => { const r = await fetch(base + url, { headers }); return { status: r.status, cache: r.headers.get("cache-control"), text: await r.text() }; };
/** the same words for both aircraft; clocks and counters of the server itself are not about either */
const plain = (s: string, n: string) => s.split(n).join("#REG#").split(hex(n)).join("#HEX#").split(hex(n).toUpperCase()).join("#HEX#").replace(/"(took_ms|ms|elapsed_ms)":[\d.]+/g, '"$1":0')
  .replace(/"fast_lane":\{[^}]*\}/g, '"fast_lane":{}').replace(/"hour_files":(null|\{[^}]*\})/g, '"hour_files":0').replace(/"(at|last_ok_at)":\d+/g, '"$1":0').replace(/"source":"(upstream|cache)"/g, '"source":"asked"');
const same = (a: string, b: string, p: string) => { const x = plain(a, LISTED), y = plain(b, NEVER); let i = 0; while (i < x.length && x[i] === y[i]) i++; assert.ok(x === y, `${p}: ...${x.slice(Math.max(0, i - 60), i + 60)}... / ...${y.slice(Math.max(0, i - 60), i + 60)}...`); };
const PATHS = (n: string) => [
  `/api/data/aircraft/find?q=${n}`, `/api/data/aircraft/find?q=${hex(n)}`, `/api/data/aircraft/live/${hex(n)}`,
  `/api/data/aircraft/filed/${n}`, `/api/data/aircraft/filed/${n}?hex=${hex(n)}`,
  `/api/data/aircraft/plan/${hex(n)}?callsign=${n}&lat=35.2&lon=-80.9&alt=12000`, `/api/data/aircraft/plan/${hex(n)}`,
  `/api/data/aircraft/plan-history/${hex(n)}?callsign=${n}`, `/api/data/aircraft/plan-history/${hex(n)}?callsign=${n}&archive=1`,
  `/api/data/aircraft/track/${hex(n)}`, `/api/data/aircraft/fleet?tails=${n}`, `/api/data/aircraft/fleet?hexes=${hex(n)}`, `/api/data/aircraft/daytrace/${hex(n)}`,
];

test("before the list both answers differ: the checks below can tell the two apart", async () => {
  snapshot.ingest({ provider: "adsblol", origin: "sweep", fetchedAt: T0, upstreamNowMs: T0, aircraft: [point(LISTED, HL), point(OTHER, HO)] }, T0);
  let differ = 0;
  for (let i = 0; i < PATHS(LISTED).length; i++) {
    const a = await get(PATHS(LISTED)[i], OWNER), b = await get(PATHS(NEVER)[i], OWNER);
    if (plain(a.text, LISTED) !== plain(b.text, NEVER)) differ++;
  }
  assert.ok(differ >= 9, `only ${differ} answers told the two apart`);
  assert.ok((await recentTrack("aircraft", HL, archive)).length > 5);
});

test("the list comes in: every answer about a listed aircraft is the one about an aircraft never heard, for everybody", async () => {
  assert.equal(ladd.install({ published: "2026-12-29", list: LIST }).ready, true);
  for (const who of [{}, OWNER]) {
    // a visitor can't tell that it is on the owner's list either; the owner is told what is on it
    saved = who === OWNER ? [tracked[1]] : tracked;
    ladd.install({ published: "2026-12-29", list: LIST }); // and what was kept for the last one asking is dropped
    for (let i = 0; i < PATHS(LISTED).length; i++) {
      const a = await get(PATHS(LISTED)[i], who), b = await get(PATHS(NEVER)[i], who);
      assert.equal(a.status, b.status, PATHS(LISTED)[i]);
      same(a.text, b.text, PATHS(LISTED)[i]);
      assert.equal(a.cache, b.cache);
    }
  }
  saved = tracked;
});

test("answers about many aircraft leave it out and keep the others", async () => {
  for (const p of ["/api/data/aircraft/global", "/api/data/aircraft/global?bbox=-90,30,-70,40", "/api/data/aircraft/group?prefix=N98"]) {
    for (const who of [{}, OWNER]) assert.doesNotMatch((await get(p, who)).text, new RegExp(`${HL}|${LISTED}`, "i"), p);
  }
  const fleet = JSON.parse((await get("/api/data/aircraft/fleet", OWNER)).text).aircraft as Array<{ tail: string; flights: unknown[]; archive: { fixes: number }; live: unknown; tracked: { last_seen_t: number | null } }>;
  const mine = fleet.find((x) => x.tail === LISTED)!;
  assert.deepEqual([mine.flights.length, mine.archive.fixes, mine.live, mine.tracked.last_seen_t], [0, 0, null, null]);
  assert.match((await get("/api/data/aircraft/global")).text, new RegExp(HO));
});

test("live rows are dropped at the door of each source, and reach no subscriber or store", () => {
  const seen: string[] = [], held: string[] = [];
  const off = [subscribeFixes((b) => seen.push(...b.aircraft.map((a) => a.icao24))), subscribeWithheldFixes((b) => held.push(...b.aircraft.map((a) => a.icao24)))];
  const rows = mapPointAircraft({ ac: [raw(LISTED, HL), raw(OTHER, HO), raw(FOREIGN, HF)] }, "ac", "adsblol") as AircraftPoint[];
  assert.deepEqual(rows.map((r) => r.icao24), [HO]);
  assert.doesNotMatch(JSON.stringify(rows), new RegExp(`${HL}|${LISTED}`));
  assert.deepEqual(Object.keys({ ...rows }), ["0"], "what was taken out is not on the rows' own keys");
  assert.equal(withheldRows(rows.slice()).length, 0, "nor on a copy");
  publishFixes({ provider: "adsblol", origin: "sweep", fetchedAt: T0, aircraft: rows });
  publishFixes({ provider: "adsblol", origin: "sweep", fetchedAt: T0, aircraft: [point(LISTED, HL), point(OTHER, HO)] });
  off.forEach((f) => f());
  assert.deepEqual(seen, [HO, HO]);
  assert.deepEqual(held.sort(), [HF, HL, HL].sort());
  assert.equal(snapshot.get(HL), undefined);
  assert.equal(shownRows([point(OTHER, HO)]).length, 1);
  const s = (h: string, c: string) => [h, c, "X", T0 / 1000, T0 / 1000, -80, 35, 3000, false, 100, 90, 0, null, 3000, null, false, 0, 1];
  assert.deepEqual(mapOpenSkyStates({ time: T0 / 1000, states: [s(HL, LISTED), s(HO, OTHER)] }).map((r) => r.icao24), [HO]);
});

test("recorded data: track, area and hour questions, the list of aircraft, a search by tail, the kept log", async () => {
  assert.deepEqual(await recentTrack("aircraft", HL, archive), []);
  assert.ok((await recentTrack("aircraft", HO, archive)).length > 5);
  const day = path.join(archive, "aircraft"), f = fs.readdirSync(day).map((x) => path.join(day, x));
  let shown = 0, whole = 0;
  for (const x of f) { await streamJsonlLines(x, x.endsWith(".gz"), (l) => { if (l.includes(HL)) shown++; }); await streamJsonlLines(x, x.endsWith(".gz"), (l) => { if (l.includes(HL)) whole++; }, { whole: true }); }
  assert.equal(shown, 0); assert.ok(whole > 0, "the daily roll-up still reads whole files, so nothing is lost if a mark comes off");
  const win = JSON.stringify(await queryWindow({ layer: "aircraft", lat: 35.3, lon: -81, radius_km: 250, days: 1 } as never, archive));
  assert.doesNotMatch(win, new RegExp(HL));
  assert.doesNotMatch(JSON.stringify(await querySnapshot("aircraft", new Date(T0 - 5 * MIN).toISOString(), "-90,30,-70,40", archive as never).catch((e: Error) => e.message)), new RegExp(HL));
  _resetAircraftEntityCache();
  const ids = (await distinctArchivedAircraft(archive)).map((h) => h.i);
  assert.ok(ids.includes(HO)); assert.ok(!ids.includes(HL));
  assert.doesNotMatch(JSON.stringify(await scanArchiveForRegs([LISTED] as never, { baseDir: archive, nowSec: T0 / 1000 } as never).then((r) => (r instanceof Map ? Array.from(r) : r), (e: Error) => e.message)), new RegExp(HL));
  assert.equal((await trackedLogSummary(archive, HL)).bytes, 0);
  assert.equal((await readTrackedLogRows(archive, HL, 0, T0 / 1000 + 60).then((r) => JSON.stringify(r), String)).includes(HL), false);
});

test("the owner's saved list keeps the plane it was given, with nothing that was heard of it", () => {
  const [a, b] = shownTracked(tracked);
  assert.equal(a.reg, LISTED); assert.equal(a.hex, null); assert.equal(a.last_seen, null); assert.equal(a.last_pos, null);
  assert.doesNotMatch(JSON.stringify(a), /35\.2|80\.9/);
  assert.equal(b, tracked[1]);
});

test("landings: no line, no place on the board and no count for it", () => {
  const land = (n: string): Landing => ({ hex: hex(n), reg: n, type: "GLF6", callsign: n, runway: "18C", down_at: T0 - 30 * MIN, down_err_s: 2, side_at: null, side_seen: true, parked_at: T0 - 20 * MIN, place: "Ramp", area: null, taxi_s: 600, note: null });
  const tr = new ArrivalTracker(KCLT), without = new ArrivalTracker(KCLT);
  tr.restore([land(LISTED), land(OTHER)]); without.restore([land(OTHER)]);
  for (const all of [true, false]) assert.deepEqual(board(tr, T0, all), board(without, T0, all));
  assert.equal(landingView(tr, HL, T0), null);
  const f = (h: string, n: string, t: number, o: Partial<ArrivalFix>): ArrivalFix => ({ hex: h, reg: n, type: null, callsign: n, t, lat: KCLT.runways[0].lat, lon: KCLT.runways[0].lon, altFt: 900, onGround: false, gsKt: 130, trk: 180, vsFpm: -700, ...o });
  tr.push(f(HL, LISTED, T0 - 5000, {}));
  assert.equal(tr.callsign(HL), null); assert.equal(tr.onFinal(HL, T0), null);
});

test("a plan filed after the list came in is not held either, by call sign or by the tail it names", () => {
  swim.upsert(msg(LISTED), T0); swim.upsert(msg("ZZZ786", { registration: LISTED } as Partial<SwimFlightMessage>), T0);
  assert.equal(swim.lookup(LISTED, T0), null); assert.equal(swim.lookup("ZZZ786", T0), null);
  assert.ok(swim.lookup(OTHER, T0));
});

test("raw samples of a feed leave out a message that names it", () => {
  const cap = new SwimCapture("TFMS");
  cap.observe(`<a><b>${LISTED}</b></a>`, T0); cap.observe(`<a><b>${OTHER}</b></a>`, T0);
  assert.deepEqual(cap.samplesView().map((s) => s.payload), [`<a><b>${OTHER}</b></a>`]);
});

test("the owner's own switch: locked, for nobody else, and what it could show stays in its own answers", async () => {
  const dir = path.join(tmp, "owner"), batch: FixBatch = { provider: "adsblol", origin: "sweep", fetchedAt: T0, upstreamNowMs: T0, aircraft: [point(LISTED, HL, { lat: 34.4321 }), point(FOREIGN, HF, { lat: 34.4321 })] };
  const app = express(); app.use(express.json());
  const as = { owner: false }; const gate: express.RequestHandler = (_q, res, next) => { if (as.owner) next(); else res.status(403).json({ error: "Owner only" }); };
  const serve = async (v: OwnerPlaneView, fn: (ask: (m: string, p: string, b?: unknown) => Promise<{ status: number; cache: string | null; text: string }>) => Promise<void>) => {
    const a = express(); a.use(express.json()); registerOwnerPlaneRoutes(a, gate, v);
    const s = a.listen(0, "127.0.0.1"); await new Promise<void>((r) => s.once("listening", () => r()));
    try { await fn(async (m, p, b) => { const r = await fetch(`http://127.0.0.1:${(s.address() as AddressInfo).port}/api/account/private-planes${p}`, { method: m, headers: { "content-type": "application/json" }, body: b ? JSON.stringify(b) : undefined }); return { status: r.status, cache: r.headers.get("cache-control"), text: await r.text() }; }); }
    finally { s.closeAllConnections?.(); s.close(); }
  };
  // as it ships: locked. Neither a stored "on" nor a request turns it on, and nothing is kept.
  fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(path.join(dir, "owner_view.json"), '{"on":true}');
  const locked = new OwnerPlaneView({ dir, now: () => T0 });
  assert.equal(locked.locked(), true); assert.equal(locked.shows(), false);
  await serve(locked, async (ask) => {
    for (const [m, p] of [["GET", "/state"], ["POST", "/state"], ["GET", ""], ["GET", `/trail?hex=${HL}`], ["POST", "/list"]]) { const r = await ask(m, p, m === "POST" ? { on: true } : undefined); assert.equal(r.status, 403); assert.equal(r.cache, "private, no-store"); }
    as.owner = true;
    assert.equal((await ask("POST", "/state", { on: true })).status, 423);
    locked.ingest(batch);
    assert.deepEqual(JSON.parse((await ask("GET", "")).text).rows, []);
    assert.deepEqual(JSON.parse((await ask("GET", `/trail?hex=${HL}`)).text).points, []);
    const bad = await ask("POST", "/list", { published: "2026-12-29", list: `${LISTED} SECRET-NAME` });
    assert.equal(bad.status, 400); assert.doesNotMatch(bad.text, new RegExp(`${LISTED}|SECRET`));
    as.owner = false;
  });
  // after an answer that allows it: off by default, on for the owner's own answers only
  fs.rmSync(path.join(dir, "owner_view.json"));
  const v = new OwnerPlaneView({ dir, now: () => T0, answer: "allowed" });
  assert.equal(v.shows(), false); v.ingest(batch); assert.equal(v.live().length, 0);
  await serve(v, async (ask) => {
    as.owner = true;
    assert.equal((await ask("POST", "/state", { on: true })).status, 200);
    v.ingest(batch);
    assert.match((await ask("GET", "")).text, new RegExp(HL));
    assert.equal(JSON.parse((await ask("GET", `/trail?hex=${HL}`)).text).points.length, 1);
    for (const p of [...PATHS(LISTED), "/api/data/aircraft/global"]) assert.doesNotMatch((await get(p, OWNER)).text, /34\.4321/, `${p} carries what only the switch may show`);
    for (let i = 0; i < PATHS(LISTED).length; i++) same((await get(PATHS(LISTED)[i])).text, (await get(PATHS(NEVER)[i])).text, PATHS(LISTED)[i]);
    as.owner = false;
    assert.equal((await ask("GET", "")).status, 403, "the next person at the same browser");
    as.owner = true;
    await ask("POST", "/state", { on: false });
    assert.equal(v.live().length, 0, "off: forgotten at once"); assert.equal(v.one(HL), null);
    as.owner = false;
  });
  // the place for a direction in writing: empty, and a mark in it counts only with its date, only here
  const d = new OwnerPlaneView({ dir, now: () => T0 });
  d.ingest(batch); assert.equal(d.live().length, 0);
  fs.writeFileSync(path.join(dir, "directed.json"), JSON.stringify({ marks: [{ mark: FOREIGN, written: "2026-12-30" }, { mark: LISTED }] }));
  d.ingest(batch); assert.deepEqual(d.live().map((r) => r.hex), [HF]);
  for (const bad of ["{ cut", "[]", '{"marks":[null,5,"ZZTST"]}']) {
    fs.writeFileSync(path.join(dir, "directed.json"), bad);
    const x = new OwnerPlaneView({ dir, now: () => T0 }); x.ingest(batch); assert.equal(x.live().length, 0, bad);
    assert.equal(d.live().length, 0, "and one that held a mark lets go of it");
  }
  assert.equal(isHidden({ hex: HF, registration: FOREIGN }), true, "hidden everywhere else all the same");
});

test("a list that can't be read or is out of date opens nothing: private plans are held for the owner too", async () => {
  let t = T0;
  const old = new IndustryLadd(path.join(tmp, "private_aircraft"), () => t);
  setIndustryLaddForTests(old);
  t = T0 + 40 * 86_400_000;
  assert.equal(old.state().ready, false);
  assert.equal(isHidden({ registration: LISTED }), true);
  const { holdFor } = await import("./filedPlanPrivacy");
  const hold = planHold(() => old.state().ready), req = {}; ownerAccess((_q, _r, n) => n())(Object.assign(req, { headers: { cookie: OWNER.cookie }, path: "/x" }) as never, {} as never, () => {});
  assert.equal(holdFor(req, hold)?.(OTHER), true); assert.equal(holdFor(req, hold)?.("AAL123"), false);
  setIndustryLaddForTests(ladd);
});
