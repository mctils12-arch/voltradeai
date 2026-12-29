import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ROLLOUT_SEC, comingDown, groundSeconds, landingClimb, heightAfter, secondsToField, touchdownSec, usableClimb } from "./gapFlight.js";
import { FleetMotion, type FleetRow } from "./fleetMotion.js";
import { createPlaneMotion, planeMotionWord, retargetPlaneMotion, setMotionField, stepPlaneMotion, type MotionFix } from "./planeMotion.js";
import { AirLayer, buildAircraftInstances } from "./airLayer.js";
import { distMeters } from "./trackModel.js";

const FPM = 0.00508;

test("the climb rate is carried on; noise around level flight and faults are not", () => {
  assert.equal(usableClimb(1800 * FPM), 1800 * FPM);
  assert.equal(usableClimb(-200 * FPM), 0, "under 300 fpm the height holds");
  assert.equal(usableClimb(-9000 * FPM), 0);
  assert.equal(usableClimb(-1200 * FPM, true), 0, "on the ground");
  assert.equal(usableClimb(null), 0);
});

test("a descent ends at the field, and the plane rolls to a stop there", () => {
  const touch = secondsToField(228 + 300, -5, 228);
  assert.equal(touch, 60);
  assert.equal(heightAfter(528, -5, 40, touch), 328);
  assert.equal(heightAfter(528, -5, 100, touch), 228, "never below it");
  assert.equal(groundSeconds(50, touch), 50);
  assert.equal(groundSeconds(60 + ROLLOUT_SEC, touch), 75, "half the way it would have flown");
  assert.equal(groundSeconds(500, touch), 75, "and it stands");
  assert.equal(secondsToField(528, 5, 228), Infinity);
  assert.equal(secondsToField(528, -5, null), Infinity, "ground not known: no landing is made up");
  assert.equal(secondsToField(200, -5, 228), 0, "a report below the field's own height stays put");
  assert.equal(heightAfter(200, -5, 30, 0), 200);
});

// the tapped plane
const fix = (o: Partial<MotionFix> = {}): MotionFix => ({ lon: -81, lat: 35, altM: 1500, headingDeg: 0, speedMs: 100, climbMs: 8, onGround: false, ...o });
const run = (m: ReturnType<typeof createPlaneMotion>, from: number, to: number) => { let o = stepPlaneMotion(m, from); for (let t = from; t <= to; t += 100) o = stepPlaneMotion(m, t); return o; };

test("the tapped plane climbs on through a gap, for 2 minutes and no longer", () => {
  const m = createPlaneMotion(fix(), 0, 0);
  assert.ok(Math.abs(run(m, 0, 60_000).altM! - 1980) < 5);
  const end = run(m, 60_000, 400_000);
  assert.ok(Math.abs(end.altM! - 2460) < 1, `${end.altM}`);
  assert.equal(end.phase, "held");
});

test("the tapped plane comes down to the field, says so, and stays on the spot it rolled to", () => {
  const m = createPlaneMotion(fix({ altM: 528, climbMs: -5, speedMs: 70 }), 0, 0);
  setMotionField(m, 228, 0);
  assert.equal(run(m, 0, 55_000).down, false);
  const o = run(m, 55_000, 95_000), at = o.lat;
  assert.equal(o.down, true);
  assert.ok(Math.abs(o.altM! - 228) < 1);
  setMotionField(m, 180, 95_000); // rolling over lower ground does not make it fly again
  const p = run(m, 95_000, 119_000);
  assert.ok(Math.abs(p.altM! - 228) < 1 && Math.abs(p.lat - at) < 1e-9);
});

test("over the runway a plane levels off: one that came down to the field lands, though its last rate says level", () => {
  assert.deepEqual([comingDown(false, 300, 250, 0), comingDown(true, 250, 251, 0), comingDown(true, 250, 300, 0), comingDown(false, undefined, 250, -200 * FPM), comingDown(true, 300, 0, 0, true)], [true, true, false, true, false]);
  assert.deepEqual([landingClimb(0, 245, 228, true), landingClimb(-5, 245, 228, true), landingClimb(0, 245, 228, false), landingClimb(0, 300, 228, true), landingClimb(3, 245, 228, true), landingClimb(0, 245, null, true)], [-4.25, -5, 0, 0, 3, 0]);
  // the tapped plane: 11 m up at 70 m/s, 100 ft/min down, then nothing more
  const m = createPlaneMotion(fix({ altM: 260, climbMs: -4, speedMs: 70 }), 0, 0);
  setMotionField(m, 228, 0); run(m, 0, 5000);
  retargetPlaneMotion(m, fix({ lat: 35 + 350 / 111320, altM: 239, climbMs: -0.5, speedMs: 70 }), 5000, 5000);
  const a = run(m, 5000, 60_000), b = run(m, 60_000, 124_000), ran = (b.lat - 35) * 111320 - 350;
  assert.ok(a.down && Math.abs(b.altM! - 228) < 1 && b.lat === a.lat, "it stands");
  assert.ok(ran > 1000 && ran < 1400, `${ran} m from its last report: on the runway, not 8 km off it`);
  // every other plane, by the same rule; one that never came down (low along the coast) flies on
  const f = new FleetMotion(), r = (o: object) => row({ velocity_ms: 70, vertical_rate_ms: 0, heading: 0, ...o }), o = { ageMs: age, fieldAt: () => 228, carry: true };
  f.take([r({ altitude_m: 270, vertical_rate_ms: -4 })], 0, o); f.drawn(5000); f.take([r({ lat: 35 + 350 / 111320, altitude_m: 239 })], 5000, o);
  assert.equal(at(f, 60_000).altM, 228); assert.equal(at(f, 60_000).lat, at(f, 120_000).lat);
  const low = new FleetMotion(); low.take([r({ altitude_m: 239 })], 0, o);
  assert.ok(at(low, 100_000).lat > at(low, 60_000).lat && at(low, 100_000).altM === 239);
  // taking off is not landing: the height goes up, or the report before it was from the ground
  const up = new FleetMotion(); up.take([r({ on_ground: true, altitude_m: 0 })], 0, o); up.take([r({ altitude_m: 232 })], 5000, o);
  assert.equal(at(up, 60_000).altM, 232);
});

test("a field on a hill: the descent ends on it, not in the valley short of it", () => {
  // 90 m short of the edge at 62 m/s; the valley is 300 m down, the field at 2,767 m (Telluride's shape)
  const M = 1 / 111320, edge = 35, ground = (_lon: number, lat: number) => (lat < edge ? 2467 : 2767);
  const f = new FleetMotion(), o = { ageMs: age, fieldAt: ground, carry: true };
  const r = (m: number, alt: number) => row({ lat: edge + m * M, altitude_m: alt, heading: 0, velocity_ms: 62, vertical_rate_ms: -3.3 });
  f.take([r(-400, 2797)], 0, o); f.drawn(5000); f.take([r(-90, 2780)], 5000, o);
  const end = at(f, 100_000), ran = (end.lat - edge) / M;
  assert.ok(end.down && Math.abs(end.altM! - 2767) < 1, `${end.altM}`);
  assert.ok(ran > 700 && ran < 1200, `${ran} m along the runway`);
  // and it is drawn on the ground there: a runway rises and falls along its length
  const p = f.placed(r(-90, 2780), 100_000);
  assert.deepEqual([p.on_ground, f.placed(r(-90, 2780), 6000).on_ground], [true, false]);
});

test("when a descent meets the ground: a few looks, and none that is not needed", () => {
  let looks = 0; const flat = (h: number) => () => { looks++; return h; };
  assert.ok(Math.abs(touchdownSec(528, -5, 120, flat(228)) - 60) < 1e-6);
  assert.ok(looks <= 10, `${looks}`);
  looks = 0; assert.equal(touchdownSec(9000, -8, 120, flat(0)), Infinity); assert.equal(looks, 1, "too high to reach it");
  assert.equal(touchdownSec(528, -5, 120, () => null), Infinity);
  assert.equal(touchdownSec(528, 5, 120, flat(228)), Infinity);
  assert.equal(touchdownSec(200, -5, 120, flat(228)), 0, "a report below the field stays put");
  assert.ok(Math.abs(touchdownSec(300, -5, 120, (t) => 200 - t) - 25) < 0.1, "ground falling away under it");
});

test("the signal is back: height closes on the new report without a step", () => {
  const m = createPlaneMotion(fix(), 0, 0);
  let was = run(m, 0, 40_000).altM!;
  assert.equal(retargetPlaneMotion(m, fix({ lat: 35.036, altM: 1700, climbMs: 0 }), 40_000, 40_000), "eased");
  for (let t = 40_016; t < 44_000; t += 16) { const a = stepPlaneMotion(m, t).altM!; assert.ok(Math.abs(a - was) < 6, `${a - was} m in one frame`); was = a; }
  assert.ok(Math.abs(was - 1700) < 1);
});

test("the words: nothing while live, estimated in a gap, last known past it", () => {
  assert.equal(planeMotionWord("live", "3s ago"), null);
  assert.equal(planeMotionWord("estimated", "48s ago"), "Estimated, last heard 48s ago");
  assert.equal(planeMotionWord("held", "3m ago"), "Last known position, heard 3m ago");
});

// every other plane
const row = (o: Partial<FleetRow> = {}): FleetRow => ({ icao24: "a1", lon: -81, lat: 35, altitude_m: 3000, heading: 90, velocity_ms: 200, vertical_rate_ms: 0, on_ground: false, seen_pos: 0, ...o });
const age = (r: FleetRow) => (r.seen_pos ?? 0) * 1000;
const at = (f: FleetMotion, t: number, id = "a1") => ({ ...f.at(id, t)! });

test("a report is flown on from its own time, and an answer moves nothing in one step", () => {
  const f = new FleetMotion();
  f.take([row({ seen_pos: 10 })], 0, { ageMs: age, carry: true });
  assert.ok(Math.abs(distMeters(35, -81, at(f, 0).lat, at(f, 0).lon) - 2000) < 10, "10 s old: 2 km on");
  let p = at(f, 0);
  const steps: number[] = [];
  const fly = (from: number, to: number) => { for (let t = from; t <= to; t += 300) { f.drawn(t); const q = at(f, t); steps.push(distMeters(p.lat, p.lon, q.lat, q.lon)); assert.ok(q.lon >= p.lon - 1e-9, "never backward"); p = q; } };
  fly(300, 15_000);
  // the next report: 400 m behind where it was drawn, 60 m higher
  const lonAt = (m: number) => -81 + m / (111_320 * Math.cos((35 * Math.PI) / 180));
  f.take([row({ lon: lonAt(5000 - 400), altitude_m: 3060, seen_pos: 0 })], 15_000, { ageMs: age, carry: true });
  assert.ok(Math.abs(at(f, 15_000).altM! - 3000) < 0.01 && distMeters(p.lat, p.lon, at(f, 15_000).lat, at(f, 15_000).lon) < 0.5);
  fly(15_300, 30_000);
  assert.ok(Math.max(...steps) < 200 * 0.3 * 1.8, `largest step ${Math.max(...steps).toFixed()} m`);
  assert.ok(Math.abs(distMeters(35, -81, p.lat, p.lon) - (4600 + 200 * 15)) < 10 && Math.abs(p.altM! - 3060) < 0.1, "and it is where the report says");
});

test("one that drops out flies on until its report is 2 minutes old, climbs with it, and is marked", () => {
  const f = new FleetMotion();
  f.take([row({ vertical_rate_ms: 8 }), row({ icao24: "b2", on_ground: true, velocity_ms: 5 })], 0, { ageMs: age, carry: true });
  const now = f.take([row({ icao24: "c3" })], 60_000, { ageMs: (r) => age(r) + 2000, carry: true });
  assert.deepEqual(now.map((r) => [r.icao24, !!r.gap]), [["c3", false], ["a1", true]], "a parked one is not carried");
  assert.equal(now[1].seen_pos, 58, "its age in the answer's own clock");
  assert.ok(Math.abs(at(f, 60_000).altM! - 3480) < 0.1);
  assert.equal(f.take([], 121_000, { ageMs: age, carry: true }).length, 1, "c3 only");
  assert.equal(f.at("a1", 121_000), null);
  f.take([], 122_000, { ageMs: age, carry: false });
  assert.equal(f.size, 0);
});

test("the same report again keeps its time, an older one is no news, a long absence is put right at once", () => {
  const f = new FleetMotion();
  f.take([row()], 0, { ageMs: age, carry: true }); f.drawn(10_000);
  const want = at(f, 10_000).lon;
  f.take([row()], 10_000, { ageMs: () => 9_000, carry: true });
  assert.equal(at(f, 10_000).lon, want);
  f.take([row({ lon: -82, seen_pos: 40 })], 10_100, { ageMs: age, carry: true });
  assert.ok(at(f, 10_100).lon > -81);
  f.take([row({ lon: -79 })], 60_000, { ageMs: age, carry: true }); // no step drawn for 50 s: a hidden tab
  assert.equal(at(f, 60_000).lon, -79);
});

test("coming down it stops at the field; with the ground not known it holds no landing", () => {
  const f = new FleetMotion(), down = row({ altitude_m: 528, vertical_rate_ms: -5, velocity_ms: 70 });
  f.take([down], 0, { ageMs: age, fieldAt: () => 228, carry: true });
  assert.equal(at(f, 100_000).altM, 228);
  assert.equal(at(f, 100_000).lon, at(f, 119_000).lon);
  const p = f.placed(down, 100_000);
  assert.equal(p.altitude_m, 228);
  assert.equal(down.altitude_m, 528, "the report itself is left as it was");
});

test("a plane first seen when its report is already too old is drawn where it was", () => {
  const f = new FleetMotion();
  f.take([row({ seen_pos: 200 })], 0, { ageMs: age, carry: true });
  assert.equal(at(f, 0).lon, -81);
});

test("wiring: the page flies the fleet, steps it on the existing tick, and leaves the worldwide view alone", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /transformData: \(d\) => flyFleet\(applyAirlineFilter\(d, airFilter\)\)/);
  assert.match(page, /if \(!d \|\| d\.global === true[^\n]+fleet\.clear\(\); return d; \}/);
  assert.match(page, /g == null \? null : g \+ 1 - mslOf\(1, lon, lat\)/, "the field is compared in heights as sent");
  assert.match(page, /glideRepaintTick\(fleet\.size \? stepFleet : undefined\)/);
  assert.match(page, /x\.icao24 === fid && !x\.gap/, "the tapped plane never takes our own reckoning for a report");
  assert.match(page, /className="vt-flight-est" data-testid="plane-estimate" title=\{planeNote\}/);
});

test("the 3D layer draws stepped planes without failing, and picks its models once a step, not twice", () => {
  class GL2 {} // enough of the drawing context for the layer's own code to run; nothing is drawn
  const g = globalThis as any, had = g.WebGL2RenderingContext; g.WebGL2RenderingContext = GL2;
  try {
    const gl = new Proxy(new GL2(), { get: (_t, k) => {
      const s = String(k);
      if (s === "drawingBufferWidth") return 1920; if (s === "drawingBufferHeight") return 1080;
      if (/^[A-Z_0-9]+$/.test(s)) return 1; if (s === "getAttribLocation") return () => 1;
      return /get(Program|Shader)Parameter/.test(s) ? () => true : /create|Location/.test(s) ? () => ({}) : () => {};
    } });
    let clock = 0;
    const map = { getZoom: () => 9, getCenter: () => ({ lng: -74, lat: 40.7 }), getCanvas: () => ({ clientWidth: 1920, clientHeight: 1080 }), triggerRepaint: () => {}, getTerrain: () => null, getPitch: () => 0, transform: {}, getProjection: () => null };
    const I = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const args = { farZ: 1, shaderData: { variantName: "mercator", vertexShaderPrelude: "", define: "" }, defaultProjectionData: { mainMatrix: I, fallbackMatrix: I, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0 } };
    const layer = new AirLayer({ now: () => clock }); layer.onAdd(map as unknown as Parameters<typeof layer.onAdd>[0], gl as unknown as WebGL2RenderingContext);
    const b = buildAircraftInstances([{ icao24: "a", type: "B738", category: "A3", lon: -74, lat: 40.7, altitude_m: 9000, heading: 90, velocity_ms: 230, on_ground: false } as any]);
    layer.setInstances(b.inst, b.groups, b.models); layer.setTickTime();
    const plans = new Set<number>(); let steps = 0;
    for (let f = 0; f <= 180; f++) {
      clock = 1000 + (f * 1000) / 60;
      if (f % 18 === 0) layer.glideRepaintTick(() => { steps++; });
      layer.render(gl as unknown as WebGL2RenderingContext, args as unknown as Parameters<typeof layer.render>[1]); plans.add((layer as any).craftPlanAt);
    }
    assert.equal(layer.getRenderFailed(), false); assert.equal((layer as any).failStreak, 0);
    assert.equal(plans.size, steps);
  } finally { g.WebGL2RenderingContext = had; }
});
