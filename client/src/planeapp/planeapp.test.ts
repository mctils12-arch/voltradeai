import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { FLEET_EASE_SEC, FLEET_GLIDE_SEC, PLANE_STRIDE, FleetCore, drawnAt, matchPlanes, packFleet, type FleetFrame } from "./fleetCore";
import { FLEET_FRAG, FLEET_VERT, FleetLayer, iconPx, keepShare, maxFeatures, sideBySide, vramBudget } from "./fleetLayer";
import { ahead, arc, bow, buildFlight, currentFlight, decodeTrack, fillFixes, gapDashes, gapLines, leadIn, noRoute, profilePaths, trackGeometry, zoneCrossings } from "./data";
import { computeTzCrossings } from "@/lib/air/tzCrossings";
import { GlobeTransform, LngLat } from "@/lib/orbital/mapTransformForTests";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { verifyLayerContract } from "@/render/layerContract";
import { Quality, SLOW_FRAME_MS } from "./quality";
import { scriptOf } from "./update";
import { backSteps } from "./back";
import { airportName, airportRows, fieldsJson, filedEnds, findAirports, shortCode, type AirportRow } from "./airports";
import { CREDITS, CREDIT_LINE } from "./credits";
import { STATE_LABELS, coverPoints, detailLayers } from "./details";
import { flying, legOf, legWords, myFleet, openTrip, pastEnds, recorded, restsAt, stops, tripState, tripTime, tripWords, type MyPlane } from "./myFleet";
import { pictureOf, typeOfModel } from "./pictures";
import { PLAN_HELD_NOTE } from "../../../server/filedPlanPrivacy";
import { LADD_WITHHELD_NOTE } from "../../../server/laddRegistry";
import type { AdaptedAircraft } from "@/lib/air/globalFeed";

const plane = (o: Partial<AdaptedAircraft>): AdaptedAircraft => ({ icao24: "ab8c8e", callsign: "SBD843", registration: "N843S", lon: -80.9, lat: 35.2, altitude_m: 11000, on_ground: false, velocity_ms: 240, heading: 90, type: "FA7X", category: "A2", provider: null, seen_pos: 5, stale: false, ...o });
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("the plane icons are put side by side at whatever size the website draws them, and cut at its edge", () => {
  const pic = (v: number, size = 3) => ({ width: size, data: new Uint8ClampedArray(size * size * 4).fill(v) });
  const { size, px } = sideBySide([pic(1), pic(2)]);
  assert.equal(size, 3);
  assert.equal(px.length, 2 * 3 * 3 * 4);
  for (let y = 0; y < 3; y++) for (let x = 0; x < 6; x++) assert.equal(px[(y * 6 + x) * 4 + 3], x < 3 ? 1 : 2, `${x},${y}`);
  assert.match(FLEET_FRAG, /\(d - 0\.75\)/, "alpha 0.75 is the edge of a registry symbol");
});

test("a new fix never makes a plane jump: it starts where it was drawn and eases to the new line", () => {
  const a = packFleet([plane({})], 100, 100);
  const b = packFleet([plane({ lon: -80.86, lat: 35.21, seen_pos: 2 })], 110, 110, { inst: a.inst, at: 100, index: a.index });
  const before = drawnAt(a.inst, 0, 110, 100), after = drawnAt(b.inst, 0, 110, 110);
  assert.ok(Math.abs(before.x - after.x) < 1e-7 && Math.abs(before.y - after.y) < 1e-7);
  const done = drawnAt(b.inst, 0, 110 + FLEET_EASE_SEC, 110), clean = drawnAt(packFleet([plane({ lon: -80.86, lat: 35.21, seen_pos: 2 })], 110, 110).inst, 0, 110 + FLEET_EASE_SEC, 110);
  assert.ok(Math.abs(done.x - clean.x) < 1e-9);
  // the same fix sent again changes nothing
  const c = packFleet([plane({ seen_pos: 15 })], 110, 110, { inst: a.inst, at: 100, index: a.index });
  assert.ok(Math.abs(c.inst[9]) < 1e-7 && Math.abs(c.inst[10]) < 1e-7);
});
test("a plane is carried only so long without a fix; parked and old ones stand still", () => {
  const p = packFleet([plane({}), plane({ icao24: "a00001", on_ground: true }), plane({ icao24: "a00002", stale: true, seen_pos: 400, altitude_m: 500 }), plane({ icao24: "a00003", stale: true, seen_pos: 200, altitude_m: 500 })], 0, 0);
  assert.equal(drawnAt(p.inst, 0, FLEET_GLIDE_SEC, 0).x, drawnAt(p.inst, 0, 9e4, 0).x);
  for (const i of [1, 2, 3]) assert.equal(drawnAt(p.inst, i, 0, 0).x, drawnAt(p.inst, i, 60, 0).x);
  assert.deepEqual([0, 1, 2, 3].map((i) => p.inst[i * PLANE_STRIDE + 3]), [2, 0, 4, 1], "cruise, ground, low and dimmed, and low without a fix for a few minutes"); assert.equal(p.up, 3);
});
test("the owner's planes are placed on the map with no plane open, and not on the far side of the globe", () => {
  type T = InstanceType<typeof GlobeTransform> & { getProjectionDataForCustomLayer(globe: boolean): unknown; locationToScreenPoint(p: unknown): { x: number; y: number } };
  for (const [zoom, pitch] of [[3.35, 40], [6.5, 20], [9, 0]]) {
    const t = new GlobeTransform() as T; t.resize(412, 780); t.setZoom(zoom); t.setPitch(pitch); t.setCenter(new LngLat(-81, 35));
    const layer = new FleetLayer(() => 0), at = (lon: number, lat: number) => { const m = lonLatToMercator(lon, lat); return layer.spot(m.x, m.y, 412, 780); };
    assert.equal(at(-81, 35), null, "nothing is drawn yet"); layer.onAdd({} as never, {} as never);
    layer.render({} as never, { defaultProjectionData: t.getProjectionDataForCustomLayer(true) } as never);
    for (const [lon, lat] of [[-81, 35], [-80.7, 35.3], [-81.5, 34.6]]) { const want = t.locationToScreenPoint(new LngLat(lon, lat)), got = at(lon, lat)!; assert.ok(Math.hypot(got.x - want.x, got.y - want.y) < 0.6, `${zoom}: ${JSON.stringify([got, want])}`); }
    assert.equal(at(100, -30), null, "behind the globe");
  }
});
test("sizes and thinning follow the website's map", () => {
  assert.equal(iconPx(2), 40 * 0.32); assert.equal(iconPx(5), 40 * 0.42); assert.equal(iconPx(9), 40 * 0.55);
  assert.equal(keepShare(3), 0.35); assert.ok(keepShare(5) > 1);
});
test("shader stages agree and the layer keeps the website's layer contract", () => {
  const v = FLEET_VERT("", "");
  for (const [, , name] of FLEET_FRAG.matchAll(/uniform (highp )?float (u_\w+)/g)) if (new RegExp(`uniform float [^;]*\\b${name}\\b`).test(v)) assert.match(FLEET_FRAG, new RegExp(`uniform highp float ${name}`), `${name}: a uniform both stages use needs one precision`);
  assert.deepEqual(verifyLayerContract("fleet", { maxFeatures, vramBudget, dispose: FleetLayer.prototype.dispose }), []);
});
test("the area feed takes over when zoomed in, and asks again soon after a partial answer", async () => {
  const calls: string[] = [], out: (FleetFrame | null)[] = [];
  const core = new FleetCore(async (p) => { calls.push(p); return { partial: true, retry_after_ms: 1500, aircraft: [plane({ lat: 35.2, lon: -80.9 }), plane({ icao24: "a00003", lat: 35.3 })] }; }, Date.now(), (f) => out.push(f));
  core.view = { bounds: { north: 35.6, south: 34.8, east: -80.6, west: -81.3 }, zoom: 9, lat: 35.2, lon: -80.9 };
  core.tick(10_000); await wait(5);
  assert.equal(calls[0], "/api/data/aircraft?lamin=34.5&lamax=36&lomin=-81.5&lomax=-80"); assert.equal(out[0]!.count, 2); assert.equal(out[0]!.airGroups.reduce((n, g) => n + g.count, 0), 2);
  core.tick(11_000); assert.equal(calls.length, 1); core.tick(11_600); await wait(5); assert.equal(calls.length, 2);
  core.hide("ab8c8e"); const f = out[out.length - 1]!; assert.equal(f.count, 1); assert.equal(core.row(f.seq, "fleet", 0)!.icao24, "a00003");
});
test("search puts an exact tail number first", () => assert.deepEqual(matchPlanes([plane({ registration: "N12", callsign: "X" }), plane({ callsign: "Y" }), plane({ registration: "N84", callsign: "N843SX" })], "n843s").map((a) => a.registration), ["N843S", "N84"]));

/** a flight west across three time zone borders, a fix every 6 s, with a hole */
const flown = (gap = false) => decodeTrack({ fields: ["t", "lat", "lon", "alt_m", "alt_baro_m", "on_ground"], rows: Array.from({ length: 2400 }, (_, i) => [1798380000 + i * 6, 35 + i * 0.0022, -81 - i * 0.0155, null, Math.min(11000, 300 + i * 12), false]).filter((_, i) => !gap || i < 900 || i > 1000) });
test("time zone crossings: a tenth of the lookups, the same answer", () => {
  const s = buildFlight(flown())!.samples, fast = zoneCrossings(s), full = computeTzCrossings(s);
  assert.ok(full.length >= 1); assert.deepEqual(fast.map((c) => [c.idx, c.label]), full.map((c) => [c.idx, c.label]));
});
test("a signal gap stays blank in the line, the chart and the 3D shape, and is joined by a dashed line", () => {
  const f = buildFlight(flown(true))!; assert.equal(f.gaps.length, 1);
  // the recorded pieces come first, with one empty place between them; then dashes at height, with no wall under them
  const t3 = trackGeometry(f), dash = gapDashes(f), n = t3.altM.length - dash.length - 1, kept = [...t3.altM].slice(0, n);
  assert.equal(kept.filter(Number.isNaN).length, 1); assert.ok(Number.isNaN(t3.altM[n]) && dash.length >= 9 && t3.altM.length <= 2048);
  dash.forEach((d, i) => { assert.equal(Number.isNaN(t3.altM[n + 1 + i]), i % 3 === 2); if (d) { assert.equal(t3.groundZ[n + 1 + i], t3.altM[n + 1 + i]); assert.ok(d.altM >= f.samples[f.breaks[0] - 1].altM - 1 && d.altM <= f.samples[f.breaks[0]].altM + 1); } });
  assert.match(profilePaths(f, 320, 92).gap, /^M[\d. ]+L[\d. ]+$/); assert.equal(profilePaths(buildFlight(flown())!, 320, 92).gap, "");
  assert.equal((profilePaths(f, 320, 92).line.match(/M/g) ?? []).length, 2);
  const g = gapLines(f), end = f.samples[f.breaks[0]]; assert.equal(g.length, 1); assert.ok(Math.abs(g[0][g[0].length - 1][0] - end.lon) < 1e-6, "the dashed line ends where the signal came back");
});
test("quality steps down only when frames stay slow, and is remembered", () => {
  const kept = new Map<string, string>(), store = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) }, got: number[] = [];
  const run = (q: Quality, ms: number, n: number, moving = true) => { let t = 0; for (let i = 0; i < n; i++) q.frame((t += ms), moving); };
  run(new Quality((r) => got.push(r), store), 9, 500); run(new Quality((r) => got.push(r), store), SLOW_FRAME_MS + 9, 500, false); assert.deepEqual(got, []);
  run(new Quality((r) => got.push(r), store), SLOW_FRAME_MS + 9, 100); assert.deepEqual(got, [1.75]); assert.equal(new Quality(() => {}, store).ratio, 1.75);
});
test("the page can be added to a home screen and is part of the site build", () => {
  const html = readFileSync("client/planeapp/index.html", "utf8"), m = JSON.parse(readFileSync("client/planeapp/public/manifest.json", "utf8"));
  assert.match(html, /rel="manifest" href="\.\/manifest\.json"/); assert.equal(m.display, "standalone"); assert.equal(m.scope, "/planeapp/");
  for (const i of m.icons) assert.ok(existsSync(`client/planeapp/public/${i.src}`), i.src);
  assert.match(readFileSync("script/build.ts", "utf8"), /vite\.planeapp\.config\.ts/);
  assert.equal(scriptOf('<script type="module" crossorigin src="/planeapp/assets/index-CeMoBMSG.js">'), "assets/index-CeMoBMSG.js");
});

// a flight along the 35th parallel at 250 m/s, one fix a minute
const eastward = (from: number, to: number, alt: (i: number) => number | null, t0 = 0) => Array.from({ length: to - from }, (_, k) => ({ t: t0 + (from + k) * 60, la: 35, lo: -80 + (from + k) * 0.1644, al: alt(from + k) }));
const CLT = { lat: 35, lon: -80 };
test("a flight first heard in the air is drawn back to its departure airport, along the filed route", () => {
  const f = buildFlight(eastward(100, 160, () => 11000))!, route = arc(CLT, { lat: 35, lon: -50 }).map(([lon, lat]) => ({ lon, lat }));
  const line = leadIn(f, CLT, route)!;
  assert.deepEqual(line[0], [-80, 35]); const end = line[line.length - 1];
  assert.ok(Math.abs(end[0] - f.samples[0].lon) < 1e-6 && Math.abs(end[1] - 35) < 1e-6);
  for (let i = 1; i < line.length; i++) assert.ok(line[i][0] > line[i - 1][0], "never doubles back");
  assert.ok(line.some((p) => p[1] > 35.05), "follows the route, not a ruler");
});
test("a plane cleared off its filed line gets one smooth line to where it was first heard, without a turn back", () => {
  const f = buildFlight(eastward(100, 160, () => 11000))!, first = f.samples[0];
  // the filed line runs 1.2 degrees north of what was flown
  const route = Array.from({ length: 40 }, (_, i) => ({ lon: -80 + i, lat: 35 + Math.min(1.2, i * 0.3) })), line = leadIn(f, CLT, route)!;
  const end = line[line.length - 1]; assert.ok(Math.abs(end[0] - first.lon) < 1e-6 && Math.abs(end[1] - first.lat) < 1e-6);
  for (let i = 1; i < line.length; i++) { assert.ok(line[i][0] > line[i - 1][0]); assert.ok(Math.abs(line[i][1] - line[i - 1][1]) < 0.35, "no corner"); }
  // from far out the filed route starts at the plane
  const rest = ahead(route, { lon: -60.2, lat: 35.4 }); assert.equal(rest.points[0].lon, -60.2); assert.ok(rest.points.slice(1).every((p) => p.lon > -60.2));
  assert.equal(ahead(route, null).points.length, 40);
});
test("no line is made up when the recording shows the departure, or a departure from somewhere else", () => {
  const climb = (i: number) => (i === 0 ? null : Math.min(11000, i * 600));
  assert.equal(leadIn(buildFlight(eastward(0, 60, climb)), CLT, []), null);
  assert.equal(leadIn(buildFlight(eastward(1, 60, climb)), { lat: 45, lon: -100 }, []), null);
  assert.equal(leadIn(buildFlight(eastward(100, 160, () => 11000)), null, []), null);
});
test("a flight goes on across an ocean without receivers, but not across a landing", () => {
  const before = eastward(0, 100, (i) => (i === 0 ? null : Math.min(11000, i * 600)));
  assert.equal(currentFlight(before.concat(eastward(300, 360, () => 11000)))[0].t, 0);
  // the same silence 50 minutes longer for the same distance: it stopped somewhere on the way
  const slow = eastward(300, 360, () => 11000).map((p) => ({ ...p, t: p.t + 3000 }));
  assert.equal(currentFlight(before.concat(slow))[0].t, slow[0].t);
});
test("a second recording only fills what the first one misses", () => {
  const main = eastward(10, 20, () => 9000), extra = eastward(0, 30, () => 9100).map((p) => ({ ...p, t: p.t + 7 }));
  const all = fillFixes(main, extra);
  assert.equal(all.length, 10 + 9 + 9); assert.ok(all.every((p, i) => !i || p.t > all[i - 1].t));
  assert.equal(fillFixes([], extra).length, 30); assert.equal(fillFixes(main, []).length, 10);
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

test("a filed route the server holds back is never called missing", () => {
  assert.match(noRoute(`x ${PLAN_HELD_NOTE}`), /airline flights only/);
  assert.match(noRoute(`x ${LADD_WITHHELD_NOTE}`), /owner keeps/);
  assert.match(noRoute("nothing on file"), /No filed route/);
});

// ── airports, names and lines ──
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
  const small = JSON.parse(fieldsJson(all)).features as { properties: { c: string; n: string } }[], big = all.filter((a) => a.ty === "L" || a.ty === "M");
  assert.equal(small.length + big.length, all.filter((a) => a.ty !== "H").length); assert.ok(small.every((f) => f.properties.n && f.properties.c));
  const layers = detailLayers() as { id: string; minzoom?: number }[], at = (id: string) => layers.findIndex((l) => l.id === id);
  assert.ok(layers[at("airports-dot")].minzoom! <= 2); assert.ok(at("airports-name") > at("home-state") && at("home-state") > at("places-city"), "airports claim their room before states and towns"); assert.equal(at("cover"), layers.length - 1);
  assert.ok(at("strips-name") < at("places-city") && layers[at("strips-name")].minzoom! >= 10, "a private strip never takes a town's room");
  assert.ok(layers.filter((l) => l.id.includes("road")).length >= 2 && layers.filter((l) => l.id.includes("road")).every((l) => l.minzoom! >= 6), "no roads while a whole flight is on the screen");
});
test("all 50 states and the 13 provinces and territories have a name", () => {
  assert.equal(STATE_LABELS.length, 63); assert.equal(new Set(STATE_LABELS.map((s) => s.short)).size, 63);
  assert.ok(STATE_LABELS.every((s) => s.name && s.at.every(Number.isFinite) && s.at[0] < -50 && s.at[1] > 18));
});
test("the closer lines hold the borders on land and the states, fine enough to follow the line south of Charlotte", () => {
  const f = JSON.parse(readFileSync("client/planeapp/public/lines.json", "utf8")).features as { properties: { k: string }; geometry: { coordinates: [number, number][][] } }[];
  assert.deepEqual(f.map((x) => x.properties.k), ["border", "state"]);
  assert.ok(f[1].geometry.coordinates.flat().filter(([x, y]) => x > -81.1 && x < -80.7 && y > 34.8 && y < 35.2).length > 12);
});
test("clear squares fill a label's box, so no name of the map shares it", () => {
  const p = coverPoints([[10, 10, 80, 26]]); assert.ok(p.length >= 3 && p.every(([x, y]) => x >= 10 && x <= 80 && y === 18)); assert.ok(p[0][0] - 12 <= 10 && p[p.length - 1][0] + 12 >= 80);
});
test("the sources that ask for credit get it", () => { assert.match(CREDIT_LINE, /Powered by Esri/); assert.match(CREDIT_LINE, /adsb\.fi/); for (const who of [/esri/i, /adsb\.fi/, /adsb\.lol/, /OpenStreetMap|openstreetmap/, /GeoNames/i]) assert.ok(CREDITS.some((c) => who.test(`${c.who} ${c.url}`)), String(who)); });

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
  assert.deepEqual(f.map((p) => p.reg), ["N2TEST", "N1TEST"]); assert.deepEqual(flying(f).map((p) => p.reg), ["N2TEST"]); assert.ok(openTrip(f[0])); assert.equal(restsAt(f[1])!.lat, 35.21); assert.equal(pastEnds(f).length, 1);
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
test("the height chart starts and ends on the ground when the plane was heard there", () => {
  const rows = Array.from({ length: 60 }, (_, i) => [1000 + i * 10, 35 + i * 0.01, -81, i < 5 || i > 54 ? null : 3000, i < 5 || i > 54]), f = buildFlight(decodeTrack({ fields: ["t", "lat", "lon", "alt_m", "on_ground"], rows }), { trim: false })!;
  assert.equal(f.off, 1040); assert.equal(f.on, 1550); const g = profilePaths(f, 320, 92).gap; assert.match(g, /^M0 92L[\d.]+ 92L[\d.]+ [\d.]+M[\d.]+ [\d.]+L[\d.]+ 92L320 92$/);
  assert.equal(buildFlight(decodeTrack({ fields: ["t", "lat", "lon", "alt_m", "on_ground"], rows: rows.slice(5, 55) }), { trim: false })!.off, null);
});
test("a past trip is one clean curve between its two airports", () => {
  const l = bow({ lat: 32.9, lon: -97 }, { lat: 40.8, lon: -73.9 }); assert.ok(Math.abs(l[0][0] + 97) < 1e-9 && Math.abs(l[24][1] - 40.8) < 1e-6); const mid = l[12]; assert.ok(mid[1] > 37.5, "bowed to the north");
  const back = bow({ lat: 40.8, lon: -73.9 }, { lat: 32.9, lon: -97 }); assert.ok(back[12][1] > 37.5);
});
test("the owner's planes leave the ordinary icons, and stay among the close 3D shapes", async () => {
  const out: (FleetFrame | null)[] = [], core = new FleetCore(async () => ({ aircraft: [plane({ lat: 35.2, lon: -80.9 }), plane({ icao24: "a00003", lat: 35.3 })] }), Date.now(), (f) => out.push(f));
  core.view = { bounds: { north: 35.6, south: 34.8, east: -80.6, west: -81.3 }, zoom: 9, lat: 35.2, lon: -80.9 }; core.tick(10_000); await wait(5);
  core.hide(null, ["ab8c8e"]); const f = out[out.length - 1]!; assert.equal(f.count, 1); assert.equal(f.up, 2, "still counted as in the air"); assert.equal(f.airGroups.reduce((n, g) => n + g.count, 0), 2);
  const n = out.length; core.hide(null, ["ab8c8e"]); assert.equal(out.length, n, "the same list again does no work");
});
test("each picture a card can ask for is there", () => {
  for (const t of ["FA7X", "GLF6", "GA6C", "PC12", "A321", "B38M", "C172", "H60"]) { const p = pictureOf(t); if (p) assert.ok(existsSync(`client/planeapp/public/${p.replace("/planeapp/", "")}`), `${t}: ${p}`); }
  assert.ok(pictureOf("FA7X") && pictureOf("GLF6") && pictureOf("PC12")); assert.equal(pictureOf(""), null); assert.equal(typeof typeOfModel("Falcon 7X"), "string");
});
