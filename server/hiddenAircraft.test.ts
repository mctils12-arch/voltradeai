// By source: what public receivers heard of an aircraft on the FAA's private list stays for
// everybody; what came from the FAA's feeds, or can't say where it came from, is gone. Made-up
// aircraft: LISTED and TWIN were heard alike, minute by minute, and LISTED also filed plans. Once
// the list is in, every answer about LISTED must be the answer about TWIN: not less, and not more.
import test, { after, before } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import zlib from "zlib";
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
import { archiveAircraft, archiveAircraftAt, recentTrack, recentTrackCached, rollupDayAsync, streamJsonlLines, type AircraftPoint } from "./datacoreArchive";
import { registerFiledRoute } from "./filedRoute";
import { planHidden, planHold, tailKnown } from "./filedPlanPrivacy";
import { registerFlightPlanHistoryRoutes } from "./flightPlanHistory";
import { PlanVersionArchive, PlanVersionStore } from "./flightPlanVersionStore";
import { DeviationTracker, HistoryIndex, registerFlightPlanRoutes, RouteDbClient, type PlanContext } from "./flightPlans";
import { GlobalSnapshot } from "./globalSnapshot";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { fromReceivers, isHidden, lineFilter, nothingHidden, onHiddenChange, RECEIVERS } from "./hiddenAircraft";
import { keepLivePositions } from "./livePositionsStore";
import { AIRCRAFT_PROVIDERS } from "./providers/aircraft/index";
import { IndustryLadd, setIndustryLaddForTests } from "./industryLadd";
import { mapOpenSkyStates } from "./openskyGlobal";
import { ownerAccess } from "./ownerAccess";
import { OwnerPlaneView, registerOwnerPlaneRoutes } from "./ownerPlaneView";
import { querySnapshot, queryWindow } from "./queryEngine";
import { SwimCapture } from "./swimCapture";
import { SwimPlanStore, type SwimFlightMessage } from "./swimSfdps";
import { UpstreamGovernor } from "./adsbGovernor";
import type { TrackedPlane } from "./trackedPlanes";

const T0 = Date.UTC(2026, 11, 29, 18, 0), MIN = 60_000;
const TOKEN = "b".repeat(64), OWNER = { cookie: `session=${TOKEN}` };
const LISTED = "N98765", TWIN = "N98764", OTHER = "N98763", FOREIGN = "ZZTST", CHARTER = "ZZA786", CHARTER_TWIN = "ZZA787";
const hex = (n: string) => nNumberToIcao(n) as string;
const HL = hex(LISTED), HT = hex(TWIN), HO = hex(OTHER), HF = "f0f0f1";
const LIST = [...Array.from({ length: 120 }, (_, i) => `ZZ9Q${String(i).padStart(3, "0")}`), LISTED, FOREIGN].join("\n");

const raw = (n: string, h: string, o: Record<string, unknown> = {}) => ({ hex: h, r: n, flight: `${n}  `, t: "GLF6", lat: 35.2, lon: -80.9, alt_baro: 12000, gs: 300, track: 90, seen: 100, seen_pos: 100, ...o });
const point = (n: string, h: string, o: Partial<AircraftPoint> = {}): AircraftPoint => ({ icao24: h, callsign: n, registration: n, lat: 35.2, lon: -80.9, altitude_m: 3600, on_ground: false, velocity_ms: 150, heading: 90, type: "GLF6", category: "A3", ...o } as AircraftPoint);
const msg = (callsign: string, o: Partial<SwimFlightMessage> = {}): SwimFlightMessage => ({
  gufi: `g-${callsign}`, callsign, departure: "KCLT", arrival: "KTEB", cruiseAltFt: 41000, routeText: "KCLT.KILNS3.AUDII..GVE.J75.MXE..KTEB", routePoints: [], messageType: "FH",
  isAmendment: false, isCancellation: false, isCompleted: false, timestamp: T0 - MIN, departureTime: T0 - 30 * MIN, arrivalTime: T0 + 60 * MIN, arrivalTimeActual: false, position: null, flightStatus: "ACTIVE", ...o,
});

let tmp = "", archive = "", ladd: IndustryLadd, server: Server, base = "", swim: SwimPlanStore, versions: PlanVersionStore, snapshot: GlobalSnapshot, view: OwnerPlaneView, tracker: DeviationTracker, global: ReturnType<typeof registerGlobalAircraftRoutes>;
const realNow = Date.now;
const tracked = [OTHER].map((reg) => ({ reg, added_at: 1, hex: hex(reg), last_seen: null, last_pos: null }) as unknown as TrackedPlane);
let tick = 0;
/** both, heard alike by a receiver a second later, on their own call sign or a charter's */
const heard = (cs: [string, string] = [LISTED, TWIN]) => snapshot.ingest({ provider: "adsblol", origin: "sweep", fetchedAt: T0, upstreamNowMs: T0 - MIN + 1000 * ++tick, aircraft: [point(LISTED, HL, { callsign: cs[0] }), point(TWIN, HT, { callsign: cs[1] }), point(OTHER, HO)] }, T0);

before(async () => {
  Date.now = () => T0;
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), "hidden-"));
  archive = path.join(tmp, "datacore_archive");
  ladd = new IndustryLadd(path.join(tmp, "private_aircraft"), () => T0);
  setIndustryLaddForTests(ladd);
  assert.equal(nothingHidden(), true);

  // everything that was kept before there was a list
  for (let i = 40; i >= 0; i--) archiveAircraft([LISTED, TWIN, OTHER].map((n) => point(n, hex(n), { lat: 35.2 + i / 100, lon: -80.9 - i / 50, provider: "adsblol" })), [], archive, T0 - i * MIN, 1);
  versions = new PlanVersionStore({ archive: new PlanVersionArchive({ baseDir: archive, now: () => T0, readFreeBytes: () => 50 * 1024 ** 3 } as never) });
  swim = new SwimPlanStore({ onPlanContent: (p, m, now) => { versions.record(p, m, now); }, onRemoved: (k, why) => versions.planRemoved(k, why, T0) });
  const file = (o: Partial<SwimFlightMessage>, at: number) => { swim.upsert(msg(LISTED, o), at); swim.upsert(msg(CHARTER, { registration: LISTED, ...o }), at); swim.upsert(msg(OTHER, o), at); };
  file({}, T0 - 30 * MIN);
  file({ routeText: "KCLT.KILNS3.AUDII..SECRT..KTEB", cruiseAltFt: 43000 }, T0 - MIN); // a change: written to disk
  versions.archive?.flush();
  const hold = planHold(() => ladd.state().ready), isLadd = () => false;
  tracker = new DeviationTracker();
  const ctx: PlanContext = {
    routeDb: new RouteDbClient({ now: () => T0, batchWindowMs: 1, fetchImpl: (async () => new Response("nf", { status: 404 })) as unknown as typeof fetch }),
    history: new HistoryIndex({ now: () => T0, scan: async () => new Map() }), swim, versions, tracker, now: () => T0,
    recentFixes: async (h) => recentTrackCached("aircraft", h, archive, T0), historyBudgetMs: 200, isLadd, holdPlan: hold,
  };
  onHiddenChange(() => { swim.dropHidden(); versions.dropHidden(); ctx.tracker.clear(); });

  const app = express();
  app.use(express.json());
  const gate: express.RequestHandler = (req, res, next) => { if ((req as unknown as { cookies?: { session?: string } }).cookies?.session === TOKEN || /session=b{64}/.test(req.headers.cookie ?? "")) next(); else res.status(401).json({}); };
  app.use(ownerAccess(gate));
  const upstream = (async (url: string) => new Response(JSON.stringify({ now: T0 / 1000, ac: [raw(LISTED, HL), raw(TWIN, HT), raw(OTHER, HO)].filter((a) => url.toLowerCase().includes(a.hex) || url.includes(a.r)) }), { status: 200, headers: { "content-type": "application/json" } })) as unknown as typeof fetch;
  global = registerGlobalAircraftRoutes(app, { env: { GLOBAL_SWEEP_ENABLED: "0" } as NodeJS.ProcessEnv, fetchImpl: upstream, sites: [], baseDir: archive, now: () => T0, readFree: () => 50 * 1024 ** 3 });
  snapshot = global.snapshot;
  const find: FindDeps = {
    snapshot, tracked: () => tracked, publish: (b) => publishFixes(b), now: () => T0, governor: new UpstreamGovernor({ now: () => T0 } as never), fetchImpl: upstream,
    lastArchived: async (h) => { const t = await recentTrack("aircraft", h, archive); return t.length ? t[t.length - 1] : null; }, filedPlan: filedPlanFromSwim(() => swim, isLadd, () => T0, hold),
  };
  registerAircraftFindRoute(app, find);
  registerAircraftGroupRoute(app, { snapshot, info: () => ({}) } as never);
  registerFiledRoute(app, { store: () => swim, isLadd, hold, now: () => T0 });
  registerFlightPlanRoutes(app, ctx);
  registerFlightPlanHistoryRoutes(app, ctx);
  registerAircraftTrackDataRoutes(app, { baseDir: archive, now: () => T0, env: {} as NodeJS.ProcessEnv, tracked: () => tracked, faaByReg: (r) => nNumberToIcao(r) });
  registerAircraftDayTraceRoute(app, { now: () => T0, fetchImpl: (async (u: string) => { const h = [HL, HT].find((x) => u.includes(x)); return h ? new Response(JSON.stringify({ icao: h, r: h === HL ? LISTED : TWIN, timestamp: T0 / 1000 - 600, trace: [[0, 35, -80, 1000], [60, 35.1, -80, 1200]] }), { status: 200 }) : new Response("nf", { status: 404 }); }) as unknown as typeof fetch });
  view = new OwnerPlaneView({ dir: path.join(tmp, "owner_live"), now: () => T0, unlocked: true });
  view.start();
  registerOwnerPlaneRoutes(app, gate, view);
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  heard();
});
after(() => { global.stop(); server.closeAllConnections?.(); server.close(); setIndustryLaddForTests(null); Date.now = realNow; fs.rmSync(tmp, { recursive: true, force: true }); });

const get = async (url: string, headers: Record<string, string> = {}) => { const r = await fetch(base + url, { headers }); return { status: r.status, cache: r.headers.get("cache-control"), text: await r.text() }; };
/** the same words for both aircraft; clocks and counters of the server itself are not about either */
const plain = (s: string, n: string) => [[n, "#REG#"], [hex(n), "#HEX#"], [hex(n).toUpperCase(), "#HEX#"], [n === LISTED ? CHARTER : CHARTER_TWIN, "#CS#"]].reduce((x, [a, b]) => x.split(a).join(b), s).replace(/"(took_ms|ms|elapsed_ms)":[\d.]+/g, '"$1":0')
  .replace(/"fast_lane":\{[^}]*\}/g, '"fast_lane":{}').replace(/"hour_files":(null|\{[^}]*\})/g, '"hour_files":0').replace(/"(at|last_ok_at)":\d+/g, '"$1":0').replace(/"source":"(upstream|cache)"/g, '"source":"asked"').replace(/"samples":\d+/g, '"samples":0').replace(/"requests":\d+,"ok":\d+/g, '"requests":0,"ok":0');
const same = (a: string, b: string, p: string) => { const x = plain(a, LISTED), y = plain(b, TWIN); let i = 0; while (i < x.length && x[i] === y[i]) i++; assert.ok(x === y, `${p}: ...${x.slice(Math.max(0, i - 60), i + 60)}... / ...${y.slice(Math.max(0, i - 60), i + 60)}...`); };
/** nothing that only the filed plans said */
const FILED_ONLY = /SECRT|KILNS|AUDII|FILED_FAA|(?<!\d)43,?000(?!\d)|"cruiseAltFt":4[13]000/;
const PLAN_PATHS = (n: string) => {
  const c = n === LISTED ? CHARTER : CHARTER_TWIN;
  return [
    `/api/data/aircraft/find?q=${n}`, `/api/data/aircraft/find?q=${hex(n)}`, `/api/data/aircraft/find?q=${c}`,
    `/api/data/aircraft/filed/${n}`, `/api/data/aircraft/filed/${n}?hex=${hex(n)}`, `/api/data/aircraft/filed/${c}`, `/api/data/aircraft/filed/${c}?hex=${hex(n)}`, `/api/data/aircraft/filed/${c}?hex=abc123`,
    `/api/data/aircraft/plan/${hex(n)}?callsign=${n}&lat=33.1&lon=-85.9&alt=12000`, `/api/data/aircraft/plan/${hex(n)}`, `/api/data/aircraft/plan/${hex(n)}?callsign=${c}`, `/api/data/aircraft/plan/abc123?callsign=${c}`, `/api/data/aircraft/plan/abc123?callsign=${n}`,
    `/api/data/aircraft/plan-history/${hex(n)}?callsign=${n}`, `/api/data/aircraft/plan-history/${hex(n)}?callsign=${n}&archive=1`, `/api/data/aircraft/plan-history/${hex(n)}?callsign=${c}&archive=1`, `/api/data/aircraft/plan-history/abc123?callsign=${c}&archive=1`,
  ];
};
const HEARD_PATHS = (n: string) => [
  `/api/data/aircraft/live/${hex(n)}`, `/api/data/aircraft/track/${hex(n)}`, `/api/data/aircraft/fleet?tails=${n}`, `/api/data/aircraft/fleet?hexes=${hex(n)}`, `/api/data/aircraft/daytrace/${hex(n)}`,
];
const PATHS = (n: string) => [...PLAN_PATHS(n), ...HEARD_PATHS(n)];
const alike = async (who: Record<string, string>) => {
  for (let i = 0; i < PATHS(LISTED).length; i++) {
    const p = PATHS(LISTED)[i], a = await get(p, who), b = await get(PATHS(TWIN)[i], who);
    assert.equal(a.status, b.status, p); assert.equal(a.cache, b.cache, p);
    same(a.text, b.text, p);
    assert.equal(FILED_ONLY.exec(a.text)?.[0] ? a.text.slice(Math.max(0, FILED_ONLY.exec(a.text)!.index - 60), FILED_ONLY.exec(a.text)!.index + 40) : null, null, p);
  }
};

test("every source has been asked about: a new one is not taken for a receiver", () => {
  assert.deepEqual(AIRCRAFT_PROVIDERS.map((p) => p.key).filter((k) => !fromReceivers(k)), [], "add a provider to RECEIVERS only when receivers of its own heard what it sends");
  assert.equal(RECEIVERS.size, AIRCRAFT_PROVIDERS.length);
  for (const x of [null, undefined, "", "usreports", "swim", "faa"]) assert.equal(fromReceivers(x), false);
});

test("before the list the plans tell the two apart: the checks below can fail", async () => {
  // the plan's own events: off the filed route, then a change of it
  for (let i = 0; i < 6; i++) await get(`/api/data/aircraft/plan/${HL}?callsign=${LISTED}&lat=${33 + i / 10}&lon=-85.9&alt=12000&t=${T0 - (6 - i) * MIN}`, OWNER);
  let differ = 0, said = 0;
  for (let i = 0; i < PLAN_PATHS(LISTED).length; i++) {
    const a = await get(PLAN_PATHS(LISTED)[i], OWNER), b = await get(PLAN_PATHS(TWIN)[i], OWNER);
    if (plain(a.text, LISTED) !== plain(b.text, TWIN)) differ++;
    if (FILED_ONLY.test(a.text)) said++;
  }
  assert.ok(differ >= 13 && said >= 11, `${differ} answers differ, ${said} hold a filed value`);
});

test("the list comes in: everything receivers heard stays, everything filed is as if nobody had filed it", async () => {
  assert.equal(ladd.install({ published: "2026-12-29", list: LIST }).ready, true);
  for (const who of [{}, OWNER]) for (const cs of [[LISTED, TWIN], [CHARTER, CHARTER_TWIN]] as Array<[string, string]>) {
    ladd.install({ published: "2026-12-29", list: LIST }); heard(cs); // and nothing is left from the last one asking
    await alike(who);
  }
  heard();
  // and it really is there
  assert.match((await get(`/api/data/aircraft/find?q=${LISTED}`)).text, /"state":"live"/);
  assert.match((await get(`/api/data/aircraft/live/${HL}`)).text, new RegExp(LISTED));
  assert.ok(JSON.parse((await get(`/api/data/aircraft/fleet?tails=${LISTED}`)).text).aircraft[0].archive.fixes > 5);
  for (const p of ["/api/data/aircraft/global", "/api/data/aircraft/global?bbox=-90,30,-70,40", "/api/data/aircraft/group?prefix=N98"]) for (const who of [{}, OWNER]) assert.match((await get(p, who)).text, new RegExp(`${HL}|"${LISTED}"`), p);
  // the plan of an aircraft that is not on the list is shown, now that the list can be asked
  assert.match((await get(`/api/data/aircraft/filed/${OTHER}`)).text, /SECRT/);
});

test("a charter's flight number: shown when its aircraft is known and not listed, else held, alike for a listed one", async () => {
  const at = `/api/data/aircraft/filed/ZZA900`;
  swim.upsert(msg("ZZA900"), T0);
  assert.equal(tailKnown("ZZA900"), false);
  const unknown = JSON.parse((await get(at)).text);
  assert.equal(unknown.source, "NONE"); assert.match(unknown.honesty, /says nothing about whether a plan exists/);
  heard(["ZZA900", TWIN]); // the live map says who flies it: the listed one
  assert.equal(planHidden({ callsign: "ZZA900" }), true);
  assert.doesNotMatch((await get(at)).text, FILED_ONLY); assert.doesNotMatch((await get(`/api/data/aircraft/plan/abc123?callsign=ZZA900`)).text, FILED_ONLY);
  heard([LISTED, "ZZA900"]);
  assert.equal(JSON.parse((await get(at)).text).source, "FILED_FAA");
  swim.upsert(msg("ZZA901", { registration: TWIN }), T0);
  assert.equal(JSON.parse((await get("/api/data/aircraft/filed/ZZA901")).text).source, "FILED_FAA");
  heard();
  swim.dropHidden(); for (const c of ["ZZA900", "ZZA901"]) swim.upsert(msg(c, { isCancellation: true }), T0);
});

test("live rows: a receiver's go on to every store; any other source's, or a nameless one's, to none", () => {
  const seen: string[] = [], held: string[] = [];
  const off = [subscribeFixes((b) => seen.push(...b.aircraft.map((a) => `${a.icao24}/${a.provider ?? b.provider}`))), subscribeWithheldFixes((b) => held.push(...b.aircraft.map((a) => `${a.icao24}/${a.provider ?? b.provider}`)))];
  const rows = mapPointAircraft({ ac: [raw(LISTED, HL), raw(OTHER, HO), raw(FOREIGN, HF)] }, "ac", "adsblol") as AircraftPoint[];
  assert.deepEqual(rows.map((r) => r.icao24), [HL, HO, HF]);
  publishFixes({ provider: "adsblol", origin: "sweep", fetchedAt: T0, upstreamNowMs: T0 - 3 * MIN, aircraft: rows });
  assert.deepEqual(seen.splice(0), [HL, HO, HF].map((h) => `${h}/adsblol`)); assert.deepEqual(held, []);
  // one batch that mixes sources: decided row by row
  publishFixes({ provider: "usreports", origin: "swim", fetchedAt: T0, upstreamNowMs: T0 - 3 * MIN, aircraft: [point(LISTED, HL), point(LISTED, HL, { provider: "adsbfi" }), point(FOREIGN, HF), point(OTHER, HO)] } as FixBatch);
  publishFixes({ provider: "", origin: "?", fetchedAt: T0, upstreamNowMs: T0 - 3 * MIN, aircraft: [point(LISTED, HL)] } as unknown as FixBatch);
  off.forEach((f) => f());
  assert.deepEqual(seen, [`${HL}/adsbfi`, `${HO}/usreports`]); assert.deepEqual(held, [`${HL}/usreports`, `${HF}/usreports`, `${HL}/`]);
});

test("the archive is the receivers' alone: another source's row is never written, whoever sends it", async () => {
  const dir = path.join(tmp, "only"), p = (o: Partial<AircraftPoint>) => point(OTHER, HO, o);
  assert.equal(archiveAircraftAt([{ ...p({ provider: "usreports" }), tSec: T0 / 1000 }, { ...p({ provider: "adsbfi" }), tSec: T0 / 1000 }], dir), 1);
  archiveAircraft([point(TWIN, HT, { provider: "usreports" })], [], dir, T0, 1);
  const all = fs.readdirSync(path.join(dir, "aircraft")).map((f) => fs.readFileSync(path.join(dir, "aircraft", f), "utf8")).join("");
  assert.match(all, /"pv":"adsbfi"/); assert.doesNotMatch(all, new RegExp(`usreports|${HT}`));
});

test("old files: a line that names a receiver is read; one that names none, or the feed, is not, for a listed aircraft only", async () => {
  const dir = path.join(tmp, "old", "aircraft"); fs.mkdirSync(dir, { recursive: true });
  const day = "2026-12-29", f = path.join(dir, `${day}-15.jsonl`), t = T0 / 1000 - 9000;
  const line = (h: string, o: object) => JSON.stringify({ t, i: h, la: 35, lo: -80, ...o });
  const rows = [HL, HO].flatMap((h) => [line(h, { pv: "adsblol", k: 1 }), line(h, { ft: 1, k: 2 }), line(h, { k: 3 }), line(h, { pv: "usreports", k: 4 })]);
  fs.writeFileSync(f, rows.concat(line(HF, { rg: FOREIGN, k: 3 }), line(HF, { k: 3 })).join("\n") + "\n");
  const got: string[] = []; await streamJsonlLines(f, false, (l) => { const r = JSON.parse(l); got.push(`${r.i}:${r.k}`); });
  assert.deepEqual(got, [`${HL}:1`, `${HL}:2`, `${HO}:1`, `${HO}:2`, `${HO}:3`, `${HO}:4`]);
  let whole = 0; await streamJsonlLines(f, false, () => { whole++; }, { whole: true });
  assert.equal(whole, 10, "the day's own roll-up still reads whole files");
  // a day's summary says which networks it was made from, and one that can't is hidden for a listed aircraft
  const roll = async () => { assert.equal((await rollupDayAsync("aircraft", day, path.join(tmp, "old")))?.length, 1); return zlib.gunzipSync(fs.readFileSync(path.join(tmp, "old", "aircraft_tracks", `${day}.jsonl.gz`))).toString().trim().split("\n"); };
  const out = await roll();
  const sum = (h: string) => out.find((l) => l.includes(h)) as string;
  assert.doesNotMatch(sum(HL), /"pv"/);
  fs.writeFileSync(f, [line(HL, { pv: "adsblol" }), line(HL, { ft: 1, t: t + 9 }), line(HL, { pv: "adsbfi", t: t + 5 })].join("\n") + "\n");
  const named = (await roll())[0];
  assert.deepEqual(JSON.parse(named).pv, ["adsbfi", "adsblol"]);
  const tracks = lineFilter("/x/aircraft_tracks/2026-12-28.jsonl.gz")!;
  assert.equal(tracks(sum(HL)), false); assert.equal(tracks(named), true); assert.equal(tracks(sum(HO)), true);
  assert.equal(tracks(named.replace('"adsbfi"', '"usreports"')), false, "one line of it was enough");
  // events against a plan, and the plans' own versions
  const ev = lineFilter("/x/flight_events/2026-12-28.jsonl")!, e = (o: object) => JSON.stringify({ t: T0, hex: HL, cs: LISTED, type: "REPLANNED", detail: "x", ...o });
  assert.deepEqual([e({ src: "HISTORY_PREDICTED" }), e({ src: "ROUTE_DB_PREDICTED" }), e({ src: "FILED_FAA" }), e({}), e({ src: "HISTORY_PREDICTED", type: "PLAN_AMENDED" })].map(ev), [true, true, false, false, false]);
  assert.equal(ev(e({ src: "FILED_FAA", hex: HO, cs: OTHER })), true);
  const v = lineFilter("/x/flight_plan_versions/2026-12-28T10.jsonl")!;
  assert.equal(v(JSON.stringify({ k: "gufi:1", cs: CHARTER, rg: LISTED, n: 1, t: T0 })), false); assert.equal(v(JSON.stringify({ k: "gufi:2", cs: OTHER, n: 1, t: T0 })), true);
  assert.equal(lineFilter("/x/vessels/2026-12-28T10.jsonl"), null);
});

test("recorded data of a listed aircraft is whole: track, area and hour questions, the list of aircraft, a search by tail", async () => {
  assert.ok((await recentTrack("aircraft", HL, archive)).length > 5);
  assert.deepEqual((await recentTrack("aircraft", HL, archive)).length, (await recentTrack("aircraft", HT, archive)).length);
  assert.match(JSON.stringify(await queryWindow({ layer: "aircraft", lat: 35.3, lon: -81, radius_km: 250, days: 1 } as never, archive)), new RegExp(HL));
  await querySnapshot("aircraft", new Date(T0 - 5 * MIN).toISOString(), "-90,30,-70,40", archive as never).catch(() => null);
  _resetAircraftEntityCache();
  const ids = (await distinctArchivedAircraft(archive)).map((h) => h.i);
  assert.ok(ids.includes(HL) && ids.includes(HT));
  assert.equal((await scanArchiveForRegs(new Set([LISTED]), archive)).found.get(LISTED)?.hex, HL);
  assert.equal(mapOpenSkyStates({ time: T0 / 1000, states: [[HL, LISTED, "X", T0 / 1000, T0 / 1000, -80, 35, 3000, false, 100, 90, 0, null, 3000, null, false, 0, 1]] }).length, 1);
});

test("a plan filed after the list came in is not held, by call sign or by the tail it names; one restored from disk neither", () => {
  swim.upsert(msg(LISTED), T0); swim.upsert(msg("ZZZ786", { registration: LISTED } as Partial<SwimFlightMessage>), T0);
  assert.equal(swim.lookup(LISTED, T0), null); assert.equal(swim.lookup("ZZZ786", T0), null); assert.equal(versions.forCallsign("ZZZ786"), null);
  assert.ok(swim.lookup(OTHER, T0));
  const own = new SwimPlanStore({ own: true }); own.upsert(msg("ZZZ786", { registration: LISTED }), T0);
  const back = new SwimPlanStore(); assert.equal(back.restorePlans(JSON.parse(JSON.stringify(own.exportPlans())), T0), 0);
});

test("procedures: the filed departure and arrival routes are a plan's too", async () => {
  const { defaultFiledPlan } = await import("./procedures"), { getFlightPlanContext } = await import("./flightPlans");
  const store = getFlightPlanContext().swim; // the process's own
  store.upsert(msg("AAL9876", { registration: TWIN }), T0); store.upsert(msg("AAL9875"), T0);
  assert.equal(defaultFiledPlan("AAL9876", {})?.arrival, "KTEB");
  heard(["AAL9875", TWIN]);
  assert.equal(defaultFiledPlan("AAL9875", {}), null, "the listed one is flying it");
  heard();
});

test("raw samples of a feed leave out a message that names it", () => {
  const cap = new SwimCapture("TFMS");
  cap.observe(`<a><b>${LISTED}</b></a>`, T0); cap.observe(`<a><b>${OTHER}</b></a>`, T0);
  assert.deepEqual(cap.samplesView().map((s) => s.payload), [`<a><b>${OTHER}</b></a>`]);
});

test("the owner's own switch: locked, for nobody else, and what it shows stays in the owner's answers", async () => {
  const dir = path.join(tmp, "owner"), batch = { provider: "usreports", origin: "swim", fetchedAt: T0, upstreamNowMs: T0, aircraft: [point(LISTED, HL, { lat: 34.4321 }), point(FOREIGN, HF, { lat: 34.4321 })] } as FixBatch;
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
  assert.equal(locked.locked(), true); assert.equal(locked.shows(), false); assert.equal(locked.plans(), null);
  await serve(locked, async (ask) => {
    for (const [m, p] of [["GET", "/state"], ["POST", "/state"], ["GET", ""], ["GET", `/trail?hex=${HL}`], ["POST", "/list"]]) { const r = await ask(m, p, m === "POST" ? { on: true } : undefined); assert.equal(r.status, 403); assert.equal(r.cache, "private, no-store"); }
    as.owner = true;
    assert.equal((await ask("POST", "/state", { on: true })).status, 423);
    locked.ingest(batch); locked.takePlan(msg(LISTED), T0);
    assert.equal(locked.plans(), null);
    assert.deepEqual(JSON.parse((await ask("GET", "")).text).rows, []);
    assert.deepEqual(JSON.parse((await ask("GET", `/trail?hex=${HL}`)).text).points, []);
    const bad = await ask("POST", "/list", { published: "2026-12-29", list: `${LISTED} SECRET-NAME` });
    assert.equal(bad.status, 400); assert.doesNotMatch(bad.text, new RegExp(`${LISTED}|SECRET`));
    as.owner = false;
  });
  // unlocked: off by default, and off keeps nothing (`view` is the one the site's routes above answer from)
  const file = () => { for (const n of [LISTED, CHARTER]) swim.upsert(msg(n, { registration: LISTED, routeText: "KCLT.KILNS3.AUDII..SECRT..KTEB", cruiseAltFt: 43000 }), T0); publishFixes(batch); };
  assert.equal(view.shows(), false); file(); await alike(OWNER);
  assert.equal((await get("/api/account/private-planes/state")).status, 401);
  const flip = (on: boolean, headers: Record<string, string>) => fetch(`${base}/api/account/private-planes/state`, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: JSON.stringify({ on }) }).then((r) => r.status);
  assert.equal(await flip(true, {}), 401); assert.equal(view.shows(), false);
  assert.equal(await flip(true, OWNER), 200); file();
  // on: the owner's own answers hold the plan, in the same card, by tail, address and charter number
  const own = PLAN_PATHS(LISTED).filter((p) => !p.includes("find?q=") && !p.includes("&archive=1"));
  for (const p of own) { const r = await get(p, OWNER); assert.match(r.text, /SECRT/, p); assert.equal(r.cache, "no-store", p); }
  assert.match((await get(`/api/data/aircraft/find?q=${CHARTER}`, OWNER)).text, /KTEB/); // not in the air under that number: Find names the plan
  assert.match((await get("/api/account/private-planes", OWNER)).text, new RegExp(HL));
  assert.equal(JSON.parse((await get(`/api/account/private-planes/trail?hex=${HL}`, OWNER)).text).points.length, 1);
  // and nobody else's do: a visitor, a wrong session, an API key, a link that names it, an answer kept from the owner's
  for (const who of [{}, { cookie: `session=${"c".repeat(64)}` }, { authorization: "Bearer vt_key", "x-api-key": "vt_key" }]) await alike(who);
  for (const p of [...PATHS(LISTED), "/api/data/aircraft/global", `/api/data/aircraft/group?prefix=N98`]) for (const who of [{}, OWNER]) assert.doesNotMatch((await get(p, who)).text, /34\.4321/, `${p} carries a position no receiver sent`);
  // nor any store or file of the site
  assert.equal(swim.lookup(LISTED, T0), null); assert.equal(versions.forCallsign(LISTED), null); assert.equal(swim.lookup(CHARTER, T0), null);
  assert.doesNotMatch(JSON.stringify(swim.exportPlans()), new RegExp(LISTED));
  const kept = fs.readdirSync(archive, { recursive: true }).map((x) => path.join(archive, String(x))).filter((x) => fs.statSync(x).isFile() && !x.includes("flight_plan_versions"));
  for (const x of kept) assert.doesNotMatch(fs.readFileSync(x, "utf8"), /SECRT|34\.4321/, x);
  // off: forgotten at once, for the owner too
  assert.equal(await flip(false, OWNER), 200);
  assert.equal(view.plans(), null); assert.equal(view.live().length, 0); assert.equal(view.one(HL), null);
  ladd.install({ published: "2026-12-29", list: LIST }); heard(); await alike(OWNER);
  await flip(true, OWNER); assert.equal(view.plans()?.swim.size, 0, "on again starts empty"); await flip(false, OWNER);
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

// last: a second set of live routes takes over the first one's look-ups
test("the live map and its saved copy: a listed row no receiver sent goes when the list comes in, and is never written", async () => {
  const at = { fetchedAt: T0, upstreamNowMs: T0 }, dir = path.join(tmp, "kept");
  const g = registerGlobalAircraftRoutes(express(), { env: { GLOBAL_SWEEP_ENABLED: "0" } as NodeJS.ProcessEnv, fetchImpl: (async () => new Response("{}")) as unknown as typeof fetch, sites: [], baseDir: archive, now: () => T0, readFree: () => 0 });
  g.snapshot.ingest({ provider: "usreports", origin: "swim", ...at, aircraft: [point(LISTED, HL), point(OTHER, HO)] }, T0);
  g.snapshot.ingest({ provider: "adsblol", origin: "sweep", ...at, aircraft: [point(FOREIGN, HF)] }, T0);
  ladd.install({ published: "2026-12-29", list: LIST });
  assert.deepEqual(g.snapshot.rows().map((r) => r.hex).sort(), [HO, HF].sort());
  const { partHidden } = await import("./hiddenAircraft");
  g.snapshot.ingest({ provider: "usreports", origin: "swim", ...at, aircraft: [point(LISTED, HL)] }, T0); // past every door
  const kept = keepLivePositions(g.snapshot, { dir, env: {}, now: () => T0, isPrivate: (h, callsign, registration, src) => partHidden(src, { hex: h, callsign, registration }) });
  kept.save?.(); kept.stop(); g.stop();
  const files = fs.existsSync(dir) ? fs.readdirSync(dir, { recursive: true }).map((f) => path.join(dir, String(f))).filter((f) => fs.statSync(f).isFile()) : [];
  for (const f of files) assert.ok(!fs.readFileSync(f).includes(HL), f);
});
