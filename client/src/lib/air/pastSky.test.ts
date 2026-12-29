// The recorded planes around a past flight. Run: npx tsx --test client/src/lib/air/pastSky.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { glideAt, PastSky, planesAt, PAST_STEP_MS, type PastSkyAnswer, type PastSkyState } from "./pastSky.ts";
import { headAt, mercX, prepareFleet, type WindowHexIn } from "./fleetModel.ts";
import { AIR_INST_STRIDE } from "./airLayer.ts";

const T = 1_797_961_846;
const hexes = [
  { i: "a11111", c: "DAL1", ty: "B738", points: [[T, 26, -80, 3000], [T + 100, 26.1, -80, 4000], [T + 200, 26.2, -80, 5000]] },
  { i: "a22222", c: "UAL2", ty: "A320", points: [[T + 50, 27, -81, 9000], [T + 90, 27, -80.9, 9000]] },
] as unknown as WindowHexIn[];

test("each plane is where its record has it at that moment, and only while its record has it", () => {
  const tracks = prepareFleet(hexes, 0), types = new Map([["a11111", "B738"], ["a22222", "A320"]]);
  const at = (t: number, mid?: { lng: number; lat: number }) => planesAt(tracks, types, t, mid).rows.map((r) => r.icao24);
  assert.deepEqual(at(T + 60), ["a11111", "a22222"]);
  assert.deepEqual(at(T - 5000), []);
  assert.deepEqual(at(T + 60, { lng: 100, lat: -26 }), [], "the far side of the globe is not drawn through it");
  const r = planesAt(tracks, types, T + 50).rows[0];
  assert.ok(Math.abs(r.lat - 26.05) < 1e-3);
  assert.equal(r.type, "B738");
  assert.ok((r.velocity_ms as number) > 100 && (r.vertical_rate_ms as number) > 9);
});

test("playing, a plane is carried to where the next step puts it; paused it stands", () => {
  const tr = prepareFleet(hexes, 0)[1], h = headAt(tr, T + 55)!, rate = 60;
  assert.deepEqual(glideAt(tr, h, T + 55, 0), [0, 0]);
  const [vx] = glideAt(tr, h, T + 55, rate), next = headAt(tr, T + 55 + rate * (PAST_STEP_MS / 1000))!;
  assert.ok(Math.abs(mercX(h.lon) + vx * (PAST_STEP_MS / 1000) - mercX(next.lon)) < 1e-9);
});

function stage(answer: (url: string) => { ok: boolean; body: unknown }) {
  let tick = () => {}, clock = 0;
  const view = { lng: -80, lat: 26, zoom: 6, moving: false }, layers = new Set<string>(), urls: string[] = [], states: PastSkyState[] = [];
  Object.assign(globalThis, { window: { setInterval: (f: () => void) => { tick = f; return 1; }, clearInterval: () => { tick = () => {}; } }, document: { hidden: false } });
  const map = {
    addLayer: (l: { id: string }) => layers.add(l.id), getLayer: (id: string) => layers.has(id), removeLayer: (id: string) => layers.delete(id),
    getCenter: () => view, getZoom: () => view.zoom, getPitch: () => 0, getBearing: () => 0, isMoving: () => view.moving,
    getContainer: () => ({ clientWidth: 1200, clientHeight: 700 }), triggerRepaint: () => {},
  };
  const sky = new PastSky({
    map: map as never, hex: "a08021", from: T, to: T + 200, max: 400, displayAlt: (a) => a, onState: (s) => states.push(s), now: () => clock,
    fetchImpl: (async (url: string) => { urls.push(url); const a = answer(url); return { ok: a.ok, status: a.ok ? 200 : 404, json: async () => a.body }; }) as never,
  });
  let drawn: Float32Array | null = null, sets = 0;
  const set = sky.layer.setInstances.bind(sky.layer);
  sky.layer.setInstances = ((inst: Float32Array | null, ...rest: unknown[]) => { drawn = inst; sets++; return (set as (...a: unknown[]) => void)(inst, ...rest); }) as never;
  return { sky, view, layers, urls, states, look: async (ms = 500) => { clock += ms; tick(); await new Promise((r) => setTimeout(r, 0)); }, pass: (ms: number) => { clock += ms; }, count: () => (drawn ? drawn.length / AIR_INST_STRIDE : 0), sets: () => sets };
}
const good: PastSkyAnswer = { recorded: true, status: "full", hexes, hexes_seen: 9, level: "coarse", credit: { text: "c", url: "https://adsb.lol" } };

test("it asks for that place and time without the plane itself, once per view, finer when he comes close", async () => {
  const s = stage(() => ({ ok: true, body: good }));
  await s.look();
  assert.equal(s.urls.length, 1);
  assert.match(s.urls[0], new RegExp(`/api/data/aircraft/past-sky\\?bbox=[-\\d.,]+&from=${T}&to=${T + 200}&zoom=6.0&max=400&exclude=a08021`));
  assert.equal(s.states.at(-1)!.status, "shown");
  assert.deepEqual([s.states.at(-1)!.shown, s.states.at(-1)!.seen], [2, 9]);
  await s.look(); assert.equal(s.urls.length, 1, "the same view is not asked for twice");
  s.view.zoom = 7; s.view.moving = true; await s.look(); assert.equal(s.urls.length, 1, "never while the map moves");
  s.view.moving = false; await s.look(); assert.equal(s.urls.length, 2, "close: the finer tracks");
  assert.ok(s.layers.has("past-sky-3d"));
  s.sky.stop();
  assert.ok(!s.layers.has("past-sky-3d"));
});

test("the end of a drag is shown, and a paused bar costs nothing", async () => {
  const s = stage(() => ({ ok: true, body: good }));
  await s.look(); s.pass(10);
  s.sky.at(T + 60, 0); assert.equal(s.count(), 2);
  s.pass(5); s.sky.at(T + 65, 0); const n = s.sets();
  s.pass(5); s.sky.at(T + 110, 0); assert.equal(s.sets(), n + 1); assert.equal(s.count(), 1);
  s.pass(5); s.sky.at(T + 110, 0); assert.equal(s.sets(), n + 1);
  s.sky.stop();
});

test("a site without this record answers with its page: said once, then asked ever more rarely", async () => {
  const warn = console.warn; console.warn = () => {};
  const s = stage(() => ({ ok: false, body: null }));
  for (let i = 0; i < 40; i++) await s.look();
  console.warn = warn;
  assert.ok(s.urls.length <= 5, `${s.urls.length} asks in 20 s`);
  assert.equal(s.states.at(-1)!.status, "failed");
  s.sky.stop();
});
