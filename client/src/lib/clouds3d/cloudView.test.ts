// The 3D clouds on the map: the camera, what is asked for and when, the words, the teardown.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { mat4 } from "gl-matrix";
import { flatPose, globePose, groundAt, invert4, under, type CloudPose } from "./camera";
import { cloudCard, cloudHeight, cloudNote, rainWords } from "./cloudCard";
import { BASE_FROM } from "./column";
import { EARTH_KM, dirOf, frameAt, kmBetween, lonLatOf, type V3 } from "./geo";
import { NOISE_SIZE, noiseTexels } from "./noise";
import { BUDGET, megabytes, movedKm, spread, sunOnFlat } from "./renderer";
import { CLOUD_FRAG, JOIN, SHELL_KM, SMOOTH } from "./shader";
import { CloudView, maxFeatures, vramBudget, type CloudTimes, type WorkerLike } from "./view";
import { CloudDesk, RAIN_WIDE, type Ask, type SpotReading, type Told } from "./worker";

const R = Math.PI / 180, near = (a: number, b: number, tol: number, what = ""): void => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);
/** a globe matrix like MapLibre's (x to 90E, y north, z to 0E), looking down at (lat, lon) from `km` up */
function globe(lat: number, lon: number, km: number, aspect = 1.6): Float64Array {
  const d = 1 + km / EARTH_KM, c = Math.cos(lat * R), v = mat4.create(), p = mat4.create(), m = mat4.create();
  mat4.lookAt(v, [c * Math.sin(lon * R) * d, Math.sin(lat * R) * d, c * Math.cos(lon * R) * d], [0, 0, 0], [0, 1, 0]);
  mat4.perspective(p, 36.87 * R, aspect, km / EARTH_KM / 50, 10);
  return Float64Array.from(mat4.multiply(m, p, v));
}
/** the flat map's (mercator x, y down, z up, a unit = the Earth's girth) looking north and down from (lon, lat) */
function flat(lat: number, lon: number, km: number): Float64Array {
  const x = lon / 360 + 0.5, y = 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * R) / 2)) / (2 * Math.PI), z = km / (2 * Math.PI * EARTH_KM * Math.cos(lat * R)), v = mat4.create(), p = mat4.create(), m = mat4.create();
  mat4.lookAt(v, [x, y, z], [x, y - z, 0], [0, 0, 1]);
  mat4.perspective(p, 36.87 * R, 1.6, z / 100, z * 1000);
  mat4.scale(p, p, [-1, 1, 1]); // MapLibre's flat map is left-handed: y runs south
  return Float64Array.from(mat4.multiply(m, p, v));
}

test("the globe's matrix gives back where the camera is and what it looks at", () => {
  for (const [lat, lon, km] of [[0, 0, 9000], [41, -125, 600], [-33, 151, 12], [70, 20, 40000]] as const) {
    const p = globePose(globe(lat, lon, km))!, [x, y] = under(p);
    near(x, lon, 1e-3); near(y, lat, 1e-3); near(p.heightKm, km, km * 1e-3 + 0.01, "height");
    near(kmBetween(groundAt(p, 0, 0)!, dirOf(lon, lat)), 0, km * 0.002 + 0.2, "straight down");
    assert.ok(lonLatOf(groundAt(p, 0, 0.3)!)[1] > lat || lat > 60, "up the screen is north");
  }
  assert.equal(groundAt(globePose(globe(0, 0, 40000))!, 1, 1), null, "past the edge of the Earth is sky");
  assert.equal(globePose(new Float64Array(16)), null, "no camera, no picture");
});
test("the flat map's matrix gives the same: place, height, and the ground ahead", () => {
  const p = flatPose(flat(41, -125, 3))!, [x, y] = under(p);
  near(x, -125, 1e-4); near(y, 41, 1e-4); near(p.heightKm, 3, 1e-3);
  const [gx, gy] = lonLatOf(groundAt(p, 0, 0)!); near(gx, -125, 1e-4); assert.ok(gy > 41.02 && gy < 41.04, `45 degrees down from 3 km lands 3 km north: ${gy}`);
  assert.equal(p.flat, true); assert.ok(p.up[2] > 0, "up the screen goes up");
  const m = flat(41, -125, 3), i = invert4(m)!, one = mat4.multiply(mat4.create() as never, m as never, i as never) as unknown as number[];
  for (let k = 0; k < 16; k++) near(one[k], k % 5 ? 0 : 1, 1e-3);
});
test("sliding the last picture: the move is this camera less that one, and the sun stands where it does", () => {
  const a = globePose(globe(10, 20, 500))!, b = globePose(globe(10, 21, 500))!; near(Math.hypot(...movedKm(a, b)), (EARTH_KM + 500) * R * Math.cos(10 * R), 0.5);
  const f = flatPose(flat(0, 30, 5))!; const s = sunOnFlat(f, dirOf(30, 0)); near(s[2], 1, 1e-6, "overhead"); near(sunOnFlat(f, dirOf(120, 0))[0], 1, 1e-6, "in the east"); near(sunOnFlat(f, dirOf(0, 90))[1], -1, 1e-6, "north is minus south");
});

test("pictures and memory: what is declared is what is made", () => {
  assert.equal(maxFeatures, 1); assert.equal(vramBudget, Math.ceil(megabytes(BUDGET.wide)));
  assert.ok(megabytes(BUDGET.wide) < 40 && megabytes(BUDGET.narrow) < 16, `${megabytes(BUDGET.wide)} ${megabytes(BUDGET.narrow)}`);
  for (const b of Object.values(BUDGET)) { assert.equal(b.world % 128, 0, "halves cleanly down to a few dots"); assert.equal(b.close % 128, 0); assert.ok(b.moving < b.pixels && b.movingSteps < b.steps); }
  const four = Uint8Array.from({ length: 16 }, (_, i) => i), big = spread(four, 2, 4); assert.deepEqual([...big.slice(0, 16)], [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]);
  const n = noiseTexels(); assert.equal(n.length, NOISE_SIZE ** 3 * 4); let sum = 0; for (let i = 0; i < n.length; i += 4) sum += n[i]; near(sum / (n.length / 4), 127.5, 4, "billows add as much as they take");
});
test("the drawing is at true height: nothing in the shader stretches it, and both maps have their own walk", () => {
  assert.equal(SHELL_KM, 18.5);
  for (const f of [false, true]) { assert.equal(/#define FLAT/.test(CLOUD_FRAG(f)), f); assert.equal(/#define FLAT/.test(JOIN(f)), f); }
  assert.ok(!/exagger/i.test(CLOUD_FRAG(false) + JOIN(false) + SMOOTH));
});

// ── the words ───────────────────────────────────────────────────────────────

const zulu = { mode: "zulu" } as const, now = Date.UTC(2026, 11, 29, 20, 50), t0 = (o: Partial<CloudTimes> = {}): CloudTimes => ({ skyMs: Date.UTC(2026, 11, 29, 20), modelMs: Date.UTC(2026, 11, 29, 21), close: null, rainMs: null, rainLevels: 0, basesMs: null, stations: 0, failed: {}, ...o });
test("the row says how old each part is, what is estimated, what failed, and never offers it for flying", () => {
  assert.match(cloudNote(t0({ skyMs: null }), now, zulu), /loading/);
  assert.match(cloudNote(t0({ skyMs: null, failed: { world: "x" } }), now, zulu), /did not load/);
  const full = cloudNote(t0({ close: { name: "GOES-18", atMs: now - 600_000 }, rainMs: now - 120_000, stations: 5123 }), now, zulu);
  assert.match(full, /20:40Z here \(GOES-18\)/); assert.match(full, /20:00Z worldwide/); assert.match(full, /US rain 20:48Z/); assert.match(full, /5,123 airports/); assert.match(full, /Not for flying\.$/);
  const poor = cloudNote(t0({ failed: { rain: "x", world: "x" } }), now, zulu); assert.match(poor, /cloud bases estimated/); assert.match(poor, /rain radar did not load/); assert.match(poor, /newest satellite picture did not load/);
});
const spot = (o: Partial<SpotReading> = {}): SpotReading => ({ cloud: true, topM: 9755, baseM: 1892, depth: 40, from: BASE_FROM.airport, topBy: "goes", satellite: "GOES-18", skyAtMs: now - 600_000, under: false, rain: { dbz: 33, topKm: 5, atMs: now - 120_000 }, airport: { id: "KACV", km: 11.8, baseFt: 6000, cover: "OVC", atMs: now - 900_000 }, groundM: 60, ...o });
test("a tap says which height was measured and which was estimated, and by what", () => {
  const c = cloudCard(spot(), -124.2, 40.9, "imperial", zulu, now), all = JSON.stringify(c);
  assert.equal(c.title, "Cloud, 6,200 to 32,000 ft"); assert.equal(c.stats[2].value, "measured"); assert.match(all, /measured at KACV, 7 mi away, at 20:35Z/); assert.match(all, /measured by GOES-18 at 20:40Z/); assert.match(all, /rain \(33 dBZ\)/); assert.match(c.body, /Not for flying/);
  for (const from of [BASE_FROM.model, BASE_FROM.satellite]) { const e = cloudCard(spot({ from, topBy: "mosaic", satellite: null, airport: null, rain: null }), 10, 50, "metric", zulu, now); assert.match(e.title, /^Cloud, 1,900 to 9,750 m$/); assert.equal(e.stats[2].value, "estimated"); assert.ok(!/measured (at|by)/.test(JSON.stringify(e.facts))); assert.match(JSON.stringify(e.facts), /estimated from how cold/); }
  assert.match(cloudCard(spot({ cloud: false, from: 0, rain: null }), 0, 0, "metric", zulu, now).title, /Little or no cloud/); assert.match(cloudCard(spot({ topBy: "model" }), 0, 80, "metric", zulu, now).facts[1].value, /from a forecast/);
  assert.equal(cloudHeight(3657.6, "imperial"), "12,000 ft"); assert.equal(cloudHeight(120, "metric"), "100 m"); assert.match(rainWords(60), /hail/);
  assert.ok(!all.includes("—") && !all.includes("NaN"));
});

// ── the view ────────────────────────────────────────────────────────────────

function stage(o: { height?: number } = {}) {
  const asks: Ask[] = [], ticks: Array<(dt: number) => void> = [], events: Record<string, () => void> = {}, removed: string[] = [];
  let repaints = 0, ended = 0, off = 0, clock = now;
  const worker: WorkerLike = { postMessage: (m) => { asks.push(m); }, terminate: () => { ended++; }, onmessage: null, onerror: null };
  const map = {
    getContainer: () => ({ clientWidth: 1400, clientHeight: 900 }), getCanvas: () => ({ addEventListener: (k: string, f: () => void) => { events[k] = f; }, removeEventListener: () => { off++; } }),
    triggerRepaint: () => { repaints++; }, getLayer: () => ({}), removeLayer: (id: string) => { removed.push(id); }, getTerrain: () => null, transform: {},
  };
  const loop = { register: (f: (dt: number) => void) => { ticks.push(f); return () => { ticks.splice(ticks.indexOf(f), 1); }; } };
  const view = new CloudView({ map: map as never, worker, loop: loop as never, now: () => clock, loadBases: async () => ({ time: now, rows: [["KACV", 40.98, -124.1, 6000, "OVC", 60, now]] }) });
  const lost = { isContextLost: () => true } as never, look = (m: Float64Array): void => view.prerender(lost, { defaultProjectionData: { mainMatrix: m, fallbackMatrix: m, projectionTransition: 1, clippingPlane: [0, 0, 0, 0], tileMercatorCoords: [0, 0, 1, 1] } } as never);
  return { view, asks, ticks, events, removed, worker, look, tell: (m: Told) => worker.onmessage!({ data: m } as never), counts: () => ({ repaints, ended, off }), later: (ms: number) => { clock += ms; }, height: o.height };
}
const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

test("on switching on it asks for the world and the airports' bases; a view at rest asks for its own close-up once", async () => {
  const s = stage(); await wait(5);
  assert.deepEqual(s.asks.map((a) => a.type).sort(), ["bases", "world"]); assert.equal(s.view.times.stations, 1);
  s.look(globe(41, -125, 600)); s.ticks[0](16); assert.ok(!s.asks.some((a) => a.type === "close"), "not while the view may still be moving");
  await wait(200); s.ticks[0](16); s.ticks[0](16);
  const close = s.asks.filter((a) => a.type === "close"), rain = s.asks.filter((a) => a.type === "rain");
  assert.equal(close.length, 1); assert.equal(rain.length, 1); near((close[0] as { lon: number }).lon, -125, 0.01); assert.ok((rain[0] as { near: unknown }).near, "sharp rain where one looks");
  s.look(globe(41.05, -125, 600)); await wait(200); s.ticks[0](16);
  assert.equal(s.asks.filter((a) => a.type === "close").length, 1, "a small step stays inside the same square");
  s.look(globe(20, 100, 600)); await wait(200); s.ticks[0](16);
  assert.equal(s.asks.filter((a) => a.type === "close").length, 2); assert.equal(s.asks.filter((a) => a.type === "rain").length, 1, "no US radar over Asia");
  s.look(globe(20, 100, 9000)); await wait(200); s.ticks[0](16); assert.equal(s.asks.filter((a) => a.type === "close").length, 2, "from far away the world's picture is enough");
  s.view.dispose();
});
test("answers reach the row, a failure keeps the rest, and a lost graphics context has them told again", async () => {
  const s = stage(); let heard = 0; s.view.times.failed = {}; await wait(5);
  s.tell({ type: "world", skyMs: now, modelMs: now, runMs: now, done: true }); assert.equal(s.view.times.skyMs, now);
  s.tell({ type: "failed", what: "rain", why: "HTTP 503" }); assert.equal(s.view.times.failed.rain, "HTTP 503"); assert.equal(s.view.times.skyMs, now);
  for (let face = 0; face < 6; face++) s.tell({ type: "face", which: "world", face, n: 4, dots: new Uint8Array(64) });
  s.tell({ type: "face", which: "world", face: 0, n: 4, dots: new Uint8Array(64) }); assert.equal((s.view.state() as { waiting: number }).waiting, 6, "a newer picture takes an older one's place");
  s.tell({ type: "close", frame: frameAt(0, 0, 500), dots: new Uint8Array(4), sure: new Uint8Array(1), name: "GOES-19", atMs: now }); assert.equal((s.view.state() as { waiting: number }).waiting, 6, "a close-up of a place one has left is dropped");
  s.asks.length = 0; s.events.webglcontextrestored(); assert.equal((s.view.state() as { waiting: number }).waiting, 0, "no copies are kept in the page");
  assert.deepEqual(s.asks.map((a) => [a.type, (a as { again?: boolean }).again]).filter(([t]) => t === "world"), [["world", true]], "the worker is asked to tell them all once more");
  const p = s.view.spot(-124, 41), ask = s.asks[s.asks.length - 1] as { id: number }; s.tell({ type: "spot", id: ask.id, reading: null }); assert.equal(await p, null);
  heard = s.counts().repaints; assert.ok(heard > 0);
  s.view.dispose();
});
test("switching off frees everything, once, and answers whoever still waits", async () => {
  const s = stage(), p = s.view.spot(1, 2);
  s.view.dispose(); s.view.dispose();
  assert.equal(await p, null); assert.deepEqual(s.counts().ended, 1); assert.equal(s.counts().off, 1); assert.equal(s.ticks.length, 0); assert.equal(s.removed.length, 1);
  s.tell({ type: "world", skyMs: 1, modelMs: 1, runMs: 1, done: true }); assert.equal(s.view.times.skyMs, null, "nothing said after that is heard");
  assert.equal(await s.view.spot(1, 2), null);
});
test("the worker: a source that is down is said, not thrown, and a spot has no reading before there is a sky", async () => {
  const told: Told[] = [], desk = new CloudDesk((m) => told.push(m), async () => new Response("no", { status: 503 }));
  await desk.hear({ type: "world", atMs: now, n: 64 }); await desk.hear({ type: "rain", atMs: now, levels: 4, wide: { frame: RAIN_WIDE, w: 8, h: 8 }, near: null }); await desk.hear({ type: "spot", id: 7, lon: 0, lat: 0 });
  assert.deepEqual(told.filter((m) => m.type === "failed").map((m) => (m as { what: string }).what), ["world", "rain"]);
  assert.deepEqual(told.find((m) => m.type === "spot"), { type: "spot", id: 7, reading: null });
  assert.equal(told.filter((m) => m.type === "noise").length, 1);
});
void (null as unknown as CloudPose | V3);
