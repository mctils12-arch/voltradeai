import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { FLEET_EASE_SEC, FLEET_GLIDE_SEC, PLANE_STRIDE, FleetCore, drawnAt, matchPlanes, packFleet, type FleetFrame } from "./fleetCore";
import { FLEET_FRAG, FLEET_VERT, FleetLayer, iconPx, keepShare, maxFeatures, vramBudget } from "./fleetLayer";
import { ahead, arc, buildFlight, currentFlight, decodeTrack, fillFixes, gapLines, leadIn, noRoute, profilePaths, trackGeometry, zoneCrossings } from "./data";
import { computeTzCrossings } from "@/lib/air/tzCrossings";
import { verifyLayerContract } from "@/render/layerContract";
import { Quality, SLOW_FRAME_MS } from "./quality";
import { scriptOf } from "./update";
import { backSteps } from "./back";
import { PLAN_HELD_NOTE } from "../../../server/filedPlanPrivacy";
import { LADD_WITHHELD_NOTE } from "../../../server/laddRegistry";
import type { AdaptedAircraft } from "@/lib/air/globalFeed";

const plane = (o: Partial<AdaptedAircraft>): AdaptedAircraft => ({ icao24: "ab8c8e", callsign: "SBD843", registration: "N843S", lon: -80.9, lat: 35.2, altitude_m: 11000, on_ground: false, velocity_ms: 240, heading: 90, type: "FA7X", category: "A2", provider: null, seen_pos: 5, stale: false, ...o });
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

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
  const p = packFleet([plane({}), plane({ icao24: "a00001", on_ground: true }), plane({ icao24: "a00002", stale: true, altitude_m: 500 })], 0, 0);
  assert.equal(drawnAt(p.inst, 0, FLEET_GLIDE_SEC, 0).x, drawnAt(p.inst, 0, 9e4, 0).x);
  for (const i of [1, 2]) assert.equal(drawnAt(p.inst, i, 0, 0).x, drawnAt(p.inst, i, 60, 0).x);
  assert.deepEqual([0, 1, 2].map((i) => p.inst[i * PLANE_STRIDE + 3]), [2, 0, 4], "cruise, ground, low and dimmed"); assert.equal(p.up, 2);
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
  assert.equal([...trackGeometry(f).merc].filter(Number.isNaN).length, 2); assert.equal((profilePaths(f, 320, 92).line.match(/M/g) ?? []).length, 2);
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
