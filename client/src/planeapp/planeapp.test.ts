import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { backSteps } from "./back";
import { airportFeatures, airportLayers } from "./airportNames";
import { airportName, airportRows, fieldsJson, filedEnds, findAirports, shortCode, type AirportRow } from "./airports";
import { legOf, legWords, myFleet, openTrip, recorded, stops, tripState, tripTime, tripWords, type MyPlane } from "./myFleet";
import { AIR_MODEL_IDS } from "../lib/models/airTypes";
import { pictureOf, typeOfModel } from "./pictures";
import { SCREENS } from "./screens";
import { planePageHtml } from "../../../script/planePage";
import { PLANES_FIRST_VISIT, PLANES_LAYERS, PLANES_VIEW_KEY, bootPlanesView, flightAt, planesOnly, planesStore } from "@/lib/planesPage";
import { MAP_VIEW_KEY } from "@/lib/mapViewMemory";
import type { FlightRow } from "@/lib/air/pastFlight";

// ── the page is the site's map ──
const memory = () => { const m = new Map<string, string>(); return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) }; };
test("the plane page lists and opens only what goes with planes, all of it on the site's own list", () => {
  const all = (JSON.parse(readFileSync("datacore/layers.json", "utf8")) as { layers: { id: string }[] }).layers, ids = new Set(all.map((l) => l.id));
  for (const id of PLANES_LAYERS) assert.ok(ids.has(id), id);
  assert.equal(planesOnly(all).length, PLANES_LAYERS.size); assert.ok(PLANES_FIRST_VISIT.every((id) => PLANES_LAYERS.has(id)) && PLANES_FIRST_VISIT.includes("aircraft"));
});
test("what is on here and what is on the main map never change each other", () => {
  const s = memory(), opts = { allOff: false, safe: false };
  s.setItem(MAP_VIEW_KEY, JSON.stringify({ v: 1, layers: ["cables", "vessels"], camera: null }));
  assert.deepEqual(Object.keys(bootPlanesView(s, opts).layers).sort(), [...PLANES_FIRST_VISIT].sort(), "the main map's ships don't open here");
  planesStore(s).setItem(MAP_VIEW_KEY, JSON.stringify({ v: 1, layers: ["aircraft", "vessels", "weather"], camera: { lng: -81, lat: 35, zoom: 9, bearing: 0, pitch: 40 } }));
  assert.match(s.m.get(MAP_VIEW_KEY)!, /cables/); assert.ok(s.m.has(PLANES_VIEW_KEY));
  const v = bootPlanesView(s, opts); assert.deepEqual(Object.keys(v.layers), ["aircraft", "weather"]); assert.equal(v.camera!.zoom, 9); assert.ok(v.restored);
  // after a crash neither the layers nor the place are trusted
  assert.equal(bootPlanesView(s, { allOff: false, safe: true }).camera, null); assert.ok(bootPlanesView(s, { allOff: false, safe: true }).layers.aircraft);
  assert.deepEqual(bootPlanesView(s, { allOff: true, safe: false }).layers, { imagery: true });
  assert.ok(bootPlanesView({ getItem: () => { throw new Error("blocked"); }, setItem: () => {} }, opts).layers.aircraft);
});
test("a tapped flight is found in the card's log, whose own record names its start a little differently", () => {
  const row = (start_t: number, end_t: number) => ({ start_t, end_t, duration_s: end_t - start_t, callsigns: [], from: null, to: null, startMissing: false, endMissing: false, source: "recorded" }) as FlightRow;
  const rows = [row(50_000, 57_000), row(20_000, 26_000), row(1000, 9000)];
  assert.equal(flightAt(rows, 50_600), rows[0]); assert.equal(flightAt(rows, 19_000), rows[1]); assert.equal(flightAt(rows, 5000), rows[2], "first heard an hour into it");
  assert.equal(flightAt(rows, 35_000), null); assert.equal(flightAt([], 1), null);
});
test("the page has a name, an icon and a manifest of its own for a home screen, and is written by the site's build", () => {
  const h = planePageHtml(readFileSync("client/index.html", "utf8")), m = JSON.parse(readFileSync("client/planeapp/public/manifest.json", "utf8"));
  assert.match(h, /<title>Plane Tracker<\/title>/); assert.match(h, /rel="manifest" href="\/planeapp\/manifest\.json"/); assert.doesNotMatch(h, /manifest\.webmanifest/);
  assert.equal(m.display, "standalone"); assert.equal(m.scope, "/planeapp/"); assert.equal(m.start_url, "/planeapp/");
  for (const i of m.icons) assert.ok(existsSync(`client/planeapp/public/${i.src}`), i.src);
  assert.throws(() => planePageHtml("<title>x</title>"), /no longer has/);
  assert.match(readFileSync("script/build.ts", "utf8"), /await writePlanePage\("dist\/public"\)/); assert.match(readFileSync("client/src/App.tsx", "utf8"), /path="\/planeapp\/:rest\*" component=\{PlanesRoute\}/); assert.match(readFileSync("client/src/App.tsx", "utf8"), /const PlanesRoute = \(\) => <RequireAccount leave>/);
  for (const id of ["fleet", "schedule", "planes", "stops", "days", "addForm"]) assert.ok(SCREENS.includes(`id="${id}"`), id);
});

test("the phone's back button closes what is open, one press each, and then leaves the page", async () => {
  const entries: unknown[] = [null]; let at = 0; const open: string[] = [], jobs: (() => void)[] = [];
  const run = () => { while (jobs.length) jobs.shift()!(); };
  const h = { get state() { return entries[at]; }, pushState(s: unknown) { entries.splice(++at, entries.length, s); }, go(d: number) { at += d; jobs.push(() => back.popped(entries[at])); } };
  const back = backSteps(h, () => open.length, () => { open.pop(); back.changed(); }, (f) => { jobs.push(f); });
  const press = () => { if (at === 0) return "left"; h.go(-1); run(); return "stayed"; };
  open.push("card"); back.changed(); run(); open.push("search"); back.changed(); run();
  assert.equal(at, 2);
  assert.equal(press(), "stayed"); assert.deepEqual(open, ["card"]);
  assert.equal(press(), "stayed"); assert.deepEqual(open, []);
  assert.equal(press(), "left");
  // a search that turns into a card is one step, and closing it on the page takes the step back
  open.push("search"); back.changed(); run(); open.pop(); back.changed(); open.push("card"); back.changed(); run();
  assert.equal(at, 1);
  open.pop(); back.changed(); run();
  assert.equal(at, 0); assert.equal(press(), "left");
  // a page that reloads itself with its card open keeps the step it had
  open.push("card"); back.changed(); run();
  const again = backSteps(h, () => open.length, () => { open.pop(); }, (f) => { jobs.push(f); });
  again.changed(); run(); assert.equal(at, 1);
});

// ── airports ──
const PORTS: AirportRow[] = [["KCLT", "Charlotte", 35.2, -80.9, 2], ["KCHS", "Charleston", 32.9, -80, 1], ["KRIC", "Richmond", 37.5, -77.3, 1], ["K14A", "Lake Norman Airpark", 35.6, -80.9, 0]];
test("airports go by the name people use, and are found by it or by either code", () => {
  const said: [string, string, string][] = [
    ["KCLT", "Charlotte Douglas International Airport", "Charlotte"], ["KIPJ", "Lincolnton Lincoln County Regional Airport", "Lincolnton"], ["KLKR", "Lancaster County-Mc Whirter Field", "Lancaster County"],
    ["KUZA", "Rock Hill - York County Airport", "Rock Hill"], ["KEHO", "Shelby-Cleveland County Regional Airport", "Shelby"], ["KRDU", "Raleigh Durham International Airport", "Raleigh Durham"], ["KVUJ", "Stanly County Airport", "Stanly County"],
  ];
  for (const [code, official, name] of said) assert.equal(airportName(code, official), name);
  assert.deepEqual(findAirports(PORTS, "char").map((a) => a[0]), ["KCLT", "KCHS"]);
  assert.equal(findAirports(PORTS, "clt")[0][0], "KCLT"); assert.equal(findAirports(PORTS, "KCLT")[0][0], "KCLT"); assert.deepEqual(findAirports(PORTS, "ch"), []); assert.equal(shortCode("KCLT"), "CLT"); assert.equal(shortCode("MKJS"), "MKJS");
});
test("an airport with a new code is found by both, and one the list lacks shows its bare code", () => {
  const all = JSON.parse(readFileSync("datacore/aircraft/airports_min.json", "utf8")).airports as { id: string; n: string; la: number; lo: number; ty: string; ic?: string }[], rows = airportRows(all);
  for (const code of ["KDJT", "DJT", "KPBI", "PBI"]) assert.equal(findAirports(rows, code)[0][1], "Palm Beach", code);
  assert.equal(findAirports(rows, "SPJC")[0][0], "SPIM"); assert.equal(rows.find((r) => r[0] === "KCLT")!.length, 5);
  assert.deepEqual(filedEnds("FILED — US flight plan KDFW→KXYZ (route text only)"), ["KDFW", "KXYZ"]); assert.deepEqual(filedEnds("FILED — US flight plan KDFW→?"), ["KDFW", ""]); assert.deepEqual(filedEnds("PREDICTED"), ["", ""]);
  const dfw = { icao: "KDFW", name: "Dallas/Fort Worth International Airport", lat: 32.9, lon: -97 }, plane = { reg: "N1", hex: "a00001", state: "air", lat: 33, lon: -95, gsMs: 200, trackDeg: 90, seenMs: 1, flights: [] } as unknown as MyPlane;
  const leg = legOf(plane, { hex: "a00001", source: "FILED_FAA", label: "FILED — US flight plan KDFW→KXYZ", origin: dfw, destination: null, points: [{ lat: 32.9, lon: -97 }, { lat: 33, lon: -90 }] }, 2)!;
  assert.equal(legWords(leg), "Dallas/Fort Worth to KXYZ"); assert.equal(leg.landsMs, null);
});
test("every field of the site's list is on the map: the large ones by name first, small ones closer, no helipads", () => {
  const all = (JSON.parse(readFileSync("datacore/aircraft/airports_min.json", "utf8")) as { airports: { id: string; n: string; la: number; lo: number; ty: string }[] }).airports;
  const small = JSON.parse(fieldsJson(all)).features as { properties: { c: string; n: string } }[], big = airportRows(all);
  assert.equal(small.length + big.length, all.filter((a) => a.ty !== "H").length); assert.ok(small.every((f) => f.properties.n && f.properties.c));
  assert.deepEqual(airportFeatures(PORTS).features[0].properties, { c: "CLT", n: "Charlotte", size: 2 });
  const layers = airportLayers() as { id: string; minzoom?: number }[], from = (id: string) => layers.find((l) => l.id === id)!.minzoom!;
  assert.ok(from("planes-airports-dot") <= 2 && from("planes-airports-name") < from("planes-fields-name") && from("planes-fields-name") < from("planes-fields-strips"));
  assert.equal(layers[layers.length - 1].id, "planes-airports-name", "the busiest claim their room first");
});

// ── the owner's planes (made-up tail numbers) ──
const port = (id: string, n: string, la: number, lo: number) => ({ id, n, la, lo }), CLTP = port("KCLT", "Charlotte Douglas International Airport", 35.21, -80.94), DFWP = port("KDFW", "Dallas Fort Worth International Airport", 32.9, -97.04), LGAP = port("KLGA", "LaGuardia Airport", 40.78, -73.87);
const rec = (start_t: number, end_t: number, quality: string, from_airport: unknown, to_airport: unknown, from = [0, 0], to = [0, 0]) => ({ start_t, end_t, duration_s: end_t - start_t, is_flight: true, callsigns: ["TST1"], quality, from_airport, to_airport, from: { la: from[0], lo: from[1] }, to: { la: to[0], lo: to[1] } });
test("a recording that starts or stops in the air never passes for the whole flight", () => {
  const [late, early, whole] = recorded([rec(1000, 9000, "complete", DFWP, CLTP), rec(100000, 102000, "signal_lost_airborne", CLTP, LGAP), rec(200000, 202500, "partial_start", LGAP, DFWP, [33.9, -94.9])]);
  // the site names the airport nearest the first fix, even when the plane was high above it
  assert.equal(late.from_airport, null); assert.equal(tripWords(late), "To Dallas/Fort Worth"); assert.match(tripTime(late), /^Landed \d/); assert.match(tripState(late), /^Landed\. First seen \d/);
  assert.equal(early.to_airport, null); assert.equal(tripWords(early), "From Charlotte"); assert.match(tripTime(early), /^Left \d/); assert.match(tripState(early), /^Landing not recorded/);
  assert.equal(tripWords(whole), "Dallas/Fort Worth to Charlotte"); assert.match(tripTime(whole), /^2 h 13 min$/);
});
test("pieces of one flight are joined, and a flight first heard beside the airport the plane last landed at left from there", () => {
  const joined = recorded([rec(1000, 4000, "signal_lost_airborne", DFWP, null), rec(6000, 9000, "partial_start", null, CLTP)]); assert.equal(joined.length, 1); assert.equal(tripWords(joined[0]), "Dallas/Fort Worth to Charlotte"); assert.ok(joined[0].began && joined[0].ended);
  const next = recorded([rec(1000, 9000, "complete", DFWP, CLTP), rec(50000, 60000, "partial_start", null, LGAP, [35.3, -80.8])])[0]; assert.equal(tripWords(next), "Charlotte to LaGuardia"); assert.match(tripTime(next), /^Landed/, "when it left is still not known");
  assert.equal(tripWords(recorded([rec(1000, 9000, "complete", DFWP, CLTP), rec(50000, 60000, "partial_start", null, LGAP, [37, -80])])[0]), "To LaGuardia");
});
test("the fleet: the public gets no list, the owner's planes come flying first with where they are going", () => {
  assert.equal(myFleet({ planes: [], owner_only: true }, null, () => ""), null);
  const now = 2_000_000_000, tracked = { planes: [{ reg: "N1TEST", hex: "a00001", last_seen: now - 9e6 }, { reg: "N2TEST", hex: "a00002", last_seen: now }] };
  const f = myFleet(tracked, { aircraft: [{ tail: "N1TEST", hex: "a00001", live: null, flights: [rec(1000, 9000, "complete", DFWP, CLTP)] }, { tail: "N2TEST", hex: "a00002", live: { seen_t: now / 1000, lat: 36, lon: -85, alt_m: 11000, on_ground: false, gs_ms: 230, track_deg: 60, callsign: "TST2" }, flights: [rec(now / 1000 - 5000, now / 1000 - 60, "signal_lost_airborne", DFWP, null)] }] }, () => "FA7X")!;
  assert.deepEqual(f.map((p) => p.reg), ["N2TEST", "N1TEST"]); assert.ok(openTrip(f[0]));
  assert.equal(myFleet({ planes: [{ reg: "N1TEST", hex: "a00001" }] }, { aircraft: [{ tail: "N1TEST", type: "FA7X" }] }, () => "")![0].type, "FA7X", "a parked plane's type from its last flights");
  const plan = { hex: "a00002", callsign: "TST2", source: "FILED_FAA", label: "FILED", origin: { icao: "KDFW", iata: "DFW", name: "Dallas", lat: 32.9, lon: -97.04, elevM: 0 }, destination: { icao: "KLGA", iata: "LGA", name: "LaGuardia Airport", lat: 40.78, lon: -73.87, elevM: 0 }, cruiseAltFt: 36000, points: [{ lat: 32.9, lon: -97.04, altM: 0 }, { lat: 40.78, lon: -73.87, altM: 0 }], events: [], deviation: { state: "ON_PLAN" } };
  const leg = legOf(f[0], plan, now)!; assert.equal(legWords(leg), "Dallas/Fort Worth to LaGuardia"); assert.ok(leg.landsMs! > now && leg.landsMs! < now + 3 * 3600e3);
  const s = stops(f, new Map([["N2TEST", leg]]), [{ reg: "N1TEST", hex: "a00001", from: "Charlotte", to: "LaGuardia", leavesMs: now + 3600e3, landsMs: null }]); assert.deepEqual(s.map((x) => x.state), ["done", "air", "filed"]);
});
test("each flight once, from take-off to landing: the time parked between two of them belongs to neither", () => {
  // as the site sent them on Dec 28: the arrival ran on until the next take-off
  const [out, home] = recorded([{ ...rec(1000, 17000, "partial_start", null, LGAP), off_t: 1000, on_t: 9000 }, { ...rec(17000, 19000, "signal_lost_airborne", LGAP, null), off_t: 17000, on_t: 19000 }]);
  assert.equal(home.end_t, 9000); assert.equal(out.start_t, 17000); assert.equal(home.duration_s, 8000);
  // silent over the sea for two hours, then heard again under the same flight number: still that flight
  const now = 2_000_000_000, S = now / 1000, fleetOf = (cs: string) => myFleet({ planes: [{ reg: "N1TEST", hex: "a00001" }] }, { aircraft: [{ tail: "N1TEST", hex: "a00001", live: { seen_t: S, lat: 20, lon: -80, alt_m: 11000, on_ground: false, gs_ms: 230, track_deg: 160, callsign: cs }, flights: [rec(S - 10000, S - 8500, "signal_lost_airborne", CLTP, null)] }] }, () => "")!;
  const s = stops(fleetOf("TST1"), new Map(), []); assert.equal(s.length, 1); assert.equal(s[0].t, now - 10_000_000); assert.equal(s[0].state, "air"); assert.equal(stops(fleetOf("OTHER"), new Map(), []).length, 2);
});
test("each picture a card can ask for is there", () => {
  assert.deepEqual(AIR_MODEL_IDS.filter((id) => !existsSync(`client/planeapp/public/craft/${id}.webp`)), [], "a new model needs its picture: npx tsx --tsconfig tsconfig.json scripts/planeapp_pictures.ts <id>");
  for (const t of ["FA7X", "GLF6", "GA6C", "PC12", "A321", "B38M", "C172", "H60"]) { const p = pictureOf(t); if (p) assert.ok(existsSync(`client/planeapp/public/${p.replace("/planeapp/", "")}`), `${t}: ${p}`); }
  assert.ok(pictureOf("FA7X") && pictureOf("GLF6") && pictureOf("PC12")); assert.equal(pictureOf(""), null); assert.equal(typeof typeOfModel("Falcon 7X"), "string");
});
