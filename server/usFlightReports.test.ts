// US flights from the SWIM feed: positions read as sent, private aircraft
// never shown, nothing shown at all without the monthly list, one mark per
// plane, nothing archived.
// Run: npx tsx --test server/usFlightReports.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { applyBy, firstThursday, IndustryLadd, LADD_MIN_ENTRIES, LADD_RECHECK_MS, oldestAllowedPublication, parseIndustryLadd } from "./industryLadd";
import { LaddRegistry } from "./laddRegistry";
import { GlobalSnapshot, US_REPORTS_PROVIDER } from "./globalSnapshot";
import { createUsFlightReports, readIdentity, readPosition, SILENT_AFTER_MS } from "./usFlightReports";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { registerAircraftViewportRoute } from "./aircraftViewportRoute";
import { publishFixes } from "./aircraftFixBus";
import { handleSfdpsPayload, SwimPlanStore } from "./swimSfdps";
import { commercialModeReadout, clearedForCommercialUse, AIRCRAFT_PROVIDERS } from "./providers/aircraft/index";
import { nNumberToIcao } from "../shared/nNumber";

const NOW = Date.UTC(2027, 0, 20, 18, 0, 0);
const iso = (t: number) => new Date(t).toISOString();
const day = (t: number) => iso(t).slice(0, 10);

const head = (source: string, callsign: string, gufi: string) =>
  `<flight xsi:type="ns5:NasFlightType" centre="ZDC" source="${source}" system="SLC" timestamp="${iso(NOW)}">`
  + `<flightIdentification aircraftIdentification="${callsign}" computerId="123"/><flightStatus fdpsFlightStatus="ACTIVE"/><gufi codeSpace="urn:uuid">${gufi}</gufi>`;
/** a track message, in the shape of the published sample */
const track = (o: { cs: string; gufi: string; at?: number; lat?: number; lon?: number; x?: number; y?: number; attrs?: string }) =>
  head("TH", o.cs, o.gufi)
  + `<enRoute xsi:type="ns5:NasEnRouteType"><position xsi:type="ns5:NasAircraftPositionType" targetPositionTime="${iso((o.at ?? NOW) - 9_000)}" positionTime="${iso(o.at ?? NOW)}" reportSource="SURVEILLANCE"${o.attrs ?? ""}>`
  + `<actualSpeed><surveillance uom="KNOTS">488.0</surveillance></actualSpeed><altitude uom="FEET">35000.0</altitude>`
  + `<targetPosition srsName="urn:ogc:def:crs:EPSG::4326"><pos>1.0 2.0</pos></targetPosition>`
  + `<position xsi:type="ns2:LocationPointType"><location srsName="urn:ogc:def:crs:EPSG::4326"><pos>${o.lat ?? 37.898333} ${o.lon ?? -79.169722}</pos></location></position>`
  + `<targetAltitude uom="FEET">34900.0</targetAltitude><trackVelocity><x uom="KNOTS">${o.x ?? 487.0}</x><y uom="KNOTS">${o.y ?? 30.0}</y></trackVelocity></position></enRoute></flight>`;
/** a flight plan message naming the aircraft */
const plan = (cs: string, gufi: string, reg: string | null, address: string | null, type = "B738") =>
  head("FH", cs, gufi) + `<departure departurePoint="KDCA"/><arrival arrivalPoint="KBTR"/>`
  + `<aircraftDescription xsi:type="ns5:NasAircraftType" equipmentQualifier="L"${address ? ` aircraftAddress="${address}"` : ""}${reg ? ` registration="${reg}"` : ""} wakeTurbulence="M"><aircraftType><icaoModelIdentifier>${type}</icaoModelIdentifier></aircraftType></aircraftDescription></flight>`;
const wrap = (...f: string[]) => `<ns5:MessageCollection xmlns:ns5="http://www.faa.aero/nas/3.0">${f.map((x) => `<message xsi:type="ns5:FlightMessageType">${x}</message>`).join("")}</ns5:MessageCollection>`;

const filler = Array.from({ length: LADD_MIN_ENTRIES }, (_, i) => `ZZ${1000 + i}`);
const listText = (published: string, ...ids: string[]) => `published ${published}\n${[...ids, ...filler].join("\n")}\n`;

function rig(o: { list?: string | null; env?: NodeJS.ProcessEnv; community?: LaddRegistry } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "usrep-"));
  const file = path.join(dir, "ladd.txt");
  const clock = { t: NOW };
  const now = () => clock.t;
  if (o.list !== null) fs.writeFileSync(file, o.list ?? listText("2027-01-07"));
  const industry = new IndustryLadd(file, now);
  const snapshot = new GlobalSnapshot();
  const reports = createUsFlightReports({ snapshot, now, env: o.env ?? {}, industry, ladd: o.community ?? new LaddRegistry({ now }) });
  const store = new SwimPlanStore();
  const send = (...f: string[]) => handleSfdpsPayload(wrap(...f), store, clock.t);
  return { dir, file, clock, industry, snapshot, reports, store, send };
}
const adsb = (r: ReturnType<typeof rig>, hex: string, callsign: string, seenAt: number, extra: object = {}) =>
  r.snapshot.ingest({ provider: "adsbfi", origin: "sweep-disc", fetchedAt: r.clock.t,
    aircraft: [{ icao24: hex, callsign, lat: 40, lon: -80, altitude_m: 10_000, on_ground: false, velocity_ms: 200, heading: 90, seen_at_ms: seenAt, ...extra }] }, r.clock.t);

test("a track message's own position, height, speed, heading and time are read; the radar target's are not", () => {
  const p = readPosition(track({ cs: "UAL1634", gufi: "g1" }));
  assert.ok(typeof p === "object");
  assert.deepEqual([p.lat, p.lon, p.altFt, p.gsKt, p.at], [37.898333, -79.169722, 35_000, 488, NOW]);
  assert.ok(Math.abs(p.trk! - 86.5) < 0.1, String(p.trk));
  const west = readPosition(track({ cs: "A1", gufi: "g", x: -300, y: 0 }));
  assert.ok(typeof west === "object" && west.trk === 270);
  assert.equal(readPosition(plan("UAL1634", "g1", "N1", null)), "none");
  assert.equal(readPosition(track({ cs: "A1", gufi: "g", attrs: ' coastIndicator="COASTED"' })), "coasted");
  assert.equal(readPosition(track({ cs: "A1", gufi: "g", lat: 137 })), "unreadable");
});

test("a flight plan message names the aircraft", () => {
  assert.deepEqual(readIdentity(plan("EJA5", "g", "N-123AB", "A0B1C2", "C68A")), { hex: "a0b1c2", registration: "N123AB", type: "C68A" });
  assert.equal(readIdentity(track({ cs: "UAL1", gufi: "g" })), null);
});

test("the list's calendar: first Thursday, in use within five business days, never older", () => {
  assert.equal(day(firstThursday(NOW)), "2027-01-07");
  assert.equal(day(firstThursday(Date.UTC(2026, 9, 20))), "2026-10-01"); // a month that starts on a Thursday
  assert.equal(iso(applyBy(firstThursday(NOW))), "2027-01-15T00:00:00.000Z"); // the whole of Thursday 14 January still counts
  assert.equal(day(oldestAllowedPublication(Date.UTC(2027, 0, 14, 23))), "2026-12-03");
  assert.equal(day(oldestAllowedPublication(Date.UTC(2027, 0, 15))), "2027-01-07");
  assert.throws(() => parseIndustryLadd(filler.join("\n")), /published/);
  assert.throws(() => parseIndustryLadd("published 2027-01-07\nN1\nN2"), /2 entries/);
  assert.throws(() => parseIndustryLadd("published 2027-01-07\n<html>"), /neither/);
});

test("no list, a list out of date, a cut-off list or the switch: nothing is read, held or shown, and the reason is said", () => {
  for (const [o, why] of [
    [{ list: null }, /has not been put in place/],
    [{ list: listText("2026-12-03") }, /out of date/],
    [{ list: listText("2027-06-03") }, /future/],
    [{ list: "published 2027-01-07\nN1\n" }, /could not be used/],
    [{ env: { US_FLIGHT_REPORTS: "0" } }, /switched off/],
  ] as const) {
    const r = rig(o as never);
    r.send(plan("UAL1", "g1", "N12345", null), track({ cs: "UAL1", gufi: "g1" }));
    assert.equal(r.reports.publish(), 0);
    const s = r.reports.status();
    assert.equal(s.state, "off");
    assert.match(String(s.note), why);
    assert.deepEqual([s.positions_read, s.flights, s.identities_held, r.snapshot.size], [0, 0, 0, 0]);
    assert.ok(r.store.lookup("UAL1", NOW), "the filed plan is still kept");
    r.reports.stop();
  }
});

test("a flight is drawn under its own address, with registration and type from its plan, and moves with the next report", () => {
  const r = rig();
  r.send(plan("UAL1634", "g1", "N12345", "FFFFFF"), track({ cs: "UAL1634", gufi: "g1" }));
  assert.equal(r.reports.publish(), 1);
  const hex = nNumberToIcao("N12345")!; // the registration decides, not the address typed into the plan
  const row = r.snapshot.get(hex)!;
  assert.deepEqual([row.lat, row.lon, row.altFt, row.gsKt, row.callsign, row.type, row.reg, row.src, row.seenAt],
    [37.8983, -79.1697, 35_000, 488, "UAL1634", "B738", "N12345", US_REPORTS_PROVIDER, NOW]);
  assert.equal(r.reports.publish(), 0, "nothing new, nothing written");
  r.clock.t += 12_000;
  r.send(track({ cs: "UAL1634", gufi: "g1", at: r.clock.t, lat: 38 }));
  assert.equal(r.reports.publish(), 1);
  assert.equal(r.snapshot.get(hex)!.lat, 38);
  r.send(track({ cs: "UAL1634", gufi: "g1", at: NOW + 1_000, lat: 10 })); // an older report from another center
  assert.equal(r.reports.publish(), 0);
  assert.equal(r.reports.status().state, "on");
  r.clock.t += SILENT_AFTER_MS + 1;
  assert.equal(r.reports.status().state, "silent");
  assert.match(String(r.reports.status().note), /interrupted/);
  r.reports.stop();
});

test("private aircraft are never shown: by registration, by call sign, by address, by the community registry", () => {
  const community = new LaddRegistry({ now: () => NOW });
  community.note([{ icao24: nNumberToIcao("N400DD")! }]);
  const r = rig({ list: listText("2027-01-07", "N100AA", "EJA222", "N300CC", "C-GXYZ"), community });
  r.send(
    plan("FLX1", "g1", "N100AA", null), track({ cs: "FLX1", gufi: "g1" }), // listed registration under another call sign
    plan("EJA222", "g2", "N200BB", null), track({ cs: "EJA222", gufi: "g2" }), // listed call sign
    plan("FLX3", "g3", null, nNumberToIcao("N300CC")!), track({ cs: "FLX3", gufi: "g3" }), // only the address of a listed registration
    plan("FLX4", "g4", "N400DD", null), track({ cs: "FLX4", gufi: "g4" }), // the community registry knows it
    track({ cs: "N100AA", gufi: "g5" }), // the registration is the call sign
    plan("FLX6", "g6", "CGXYZ", "C01234"), track({ cs: "FLX6", gufi: "g6" }),
    plan("UAL7", "g7", "N700GG", null), track({ cs: "UAL7", gufi: "g7" }),
  );
  assert.equal(r.reports.publish(), 1);
  assert.deepEqual(r.snapshot.rows().map((x) => x.callsign), ["UAL7"]);
  assert.equal(r.reports.status().hidden_private, 6);
  // the feed's filed plans ask the same list
  assert.equal(new LaddRegistry({ now: () => NOW, industry: () => r.industry }).isLadd(nNumberToIcao("N100AA"), null), true);
  r.reports.stop();
});

test("an aircraft that joins the list is hidden as soon as the new list is in place", () => {
  const r = rig();
  r.send(plan("UAL7", "g7", "N700GG", null), track({ cs: "UAL7", gufi: "g7" }));
  assert.equal(r.reports.publish(), 1);
  fs.writeFileSync(r.file, listText("2027-01-07", "N700GG") + "\n");
  r.clock.t += LADD_RECHECK_MS;
  r.send(track({ cs: "UAL7", gufi: "g7", at: r.clock.t }));
  assert.equal(r.reports.publish(), 0);
  assert.equal(r.reports.status().hidden_private, 1);
  r.reports.stop();
});

test("a flight whose registration nobody knows cannot be checked, so it is counted and not shown", () => {
  const r = rig();
  r.send(track({ cs: "UAL1", gufi: "g1" }), plan("DLH2", "g2", null, "3C6444"), track({ cs: "DLH2", gufi: "g2" }));
  assert.equal(r.reports.publish(), 0);
  assert.equal(r.reports.status().hidden_no_registration, 2);
  // another source hears the same call sign: now the aircraft is known
  adsb(r, "a4b5c6", "UAL1", NOW - 120_000);
  assert.equal(r.reports.publish(), 1);
  assert.equal(r.snapshot.get("a4b5c6")!.src, US_REPORTS_PROVIDER);
  assert.equal(r.snapshot.size, 1, "one plane, one mark");
  r.reports.stop();
});

test("a receiver's fresh fix keeps its place; the report takes over once that is 30 s old, and keeps the type", () => {
  const r = rig();
  const hex = nNumberToIcao("N12345")!;
  adsb(r, hex, "UAL1", NOW - 20_000, { type: "B39M", category: "A3" });
  r.send(plan("UAL1", "g1", "N12345", null, "B738"), track({ cs: "UAL1", gufi: "g1" }));
  r.reports.publish();
  assert.equal(r.snapshot.get(hex)!.src, "adsbfi");
  assert.equal(r.reports.status().another_source_is_fresher, 1);
  r.clock.t += 40_000;
  r.send(track({ cs: "UAL1", gufi: "g1", at: r.clock.t }));
  r.reports.publish();
  assert.equal(r.snapshot.get(hex)!.src, US_REPORTS_PROVIDER);
  assert.equal(r.snapshot.get(hex)!.cat, "A3");
  adsb(r, hex, "UAL1", r.clock.t + 2_000);
  assert.equal(r.snapshot.get(hex)!.src, "adsbfi", "the receiver is back");
  assert.equal(r.snapshot.rows({ lawfulOnly: true }).length, 0);
  r.reports.stop();
});

test("a reader that fails never costs the filed plan", () => {
  const r = rig();
  r.industry.state = () => { throw new Error("boom"); };
  r.send(plan("UAL9", "g9", "N900HH", null));
  assert.ok(r.store.lookup("UAL9", NOW));
  r.reports.stop();
});

test("it may be shown on a site that charges, and commercial mode does not count it as lost", () => {
  assert.equal(clearedForCommercialUse(AIRCRAFT_PROVIDERS.find((p) => p.key === US_REPORTS_PROVIDER)!), true);
  assert.equal(commercialModeReadout({ usreports: 900, adsbfi: 100 }, {} as NodeJS.ProcessEnv).rows_from_not_asked, 100);
});

test("the worldwide and the zoomed-in answers carry the rows, say what they are, and archive none of them", async () => {
  const r = rig();
  r.reports.stop();
  const live = Date.now();
  const nowMs = () => live;
  fs.writeFileSync(r.file, listText(day(firstThursday(live, live >= firstThursday(live) ? 0 : 1))));
  const app = express();
  const h = registerGlobalAircraftRoutes(app, {
    env: { GLOBAL_SWEEP: "0", GLOBAL_SWEEP_ARCHIVE: "1", AIRCRAFT_FAST_LANE: "0" } as NodeJS.ProcessEnv, sites: [], baseDir: r.dir, now: nowMs,
    readFree: () => 1e12, industry: new IndustryLadd(r.file, nowMs), ladd: new LaddRegistry({ now: nowMs }),
    fetchImpl: (async () => { throw new Error("no network in tests"); }) as unknown as typeof fetch,
  });
  const archived: string[] = [];
  registerAircraftViewportRoute(app, {
    sites: [], backoffActive: () => false, backoffBump: () => {}, backoffClear: () => {}, backoffUntil: () => 0, env: {} as NodeJS.ProcessEnv,
    fetchImpl: (async () => new Response(JSON.stringify({ now: live, ac: [{ hex: "abc123", flight: "DAL5", lat: 38, lon: -79, alt_baro: 30000, gs: 400, track: 10, seen_pos: 1, seen: 1 }] }), { status: 200 })) as unknown as typeof fetch,
    budgets: () => null, gapFill: { fillDisc: async (_p: unknown, a: unknown[]) => ({ aircraft: a, added: 0 }) } as never,
    archiveAircraft: (a) => { archived.push(...a.map((x) => x.icao24)); }, heldRows: (b) => h.snapshot.rows({ bbox: b }),
  } as never);
  const srv = http.createServer(app);
  await new Promise<void>((ok) => srv.listen(0, ok));
  const get = async (q: string) => (await fetch(`http://127.0.0.1:${(srv.address() as { port: number }).port}${q}`)).json() as Promise<any>;
  try {
    handleSfdpsPayload(wrap(plan("UAL1", "g1", "N12345", null), track({ cs: "UAL1", gufi: "g1", at: live })), new SwimPlanStore(), live);
    h.usReports.publish();
    const world = await get("/api/data/aircraft/global");
    assert.equal(world.count, 1);
    assert.equal(world.coverage.us_reports.state, "on");
    assert.match(world.honesty, /not for navigation or flight safety/);
    const src = world.coverage.sources.find((s: { key: string }) => s.key === US_REPORTS_PROVIDER);
    assert.deepEqual([src.label, src.commercial_ok, src.rows], ["US en-route position reports", true, 1]);
    assert.doesNotMatch(src.label, /FAA/);
    const q = "/api/data/aircraft?lamin=37&lamax=39&lomin=-80&lomax=-78";
    for (let i = 0; i < 50; i++) { const a = await get(q); if (!a.partial) break; await new Promise((ok) => setTimeout(ok, 20)); }
    const near = await get(q);
    assert.deepEqual(near.aircraft.map((a: { provider?: string }) => a.provider).sort(), ["adsblol", US_REPORTS_PROVIDER]);
    assert.match(near.source, /US en-route position reports/);
    assert.deepEqual([...new Set(archived)], ["abc123"]);
    publishFixes({ provider: "adsblol", origin: "scopes", aircraft: [], fetchedAt: live });
    assert.ok(!fs.existsSync(path.join(r.dir, "aircraft")), "nothing of it reached the archive");
  } finally { srv.close(); h.stop(); }
});
