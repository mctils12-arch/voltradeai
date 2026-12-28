// imageryZoomLimit.test.ts — owner report 2026-12-06: the camera stops
// zooming where Esri's imagery stops (and the placeholder is never drawn).
import test from "node:test";
import assert from "node:assert/strict";
import { applyZoomStop, clampState, ImageryZoomLimiter, setMapMaxZoom, stopWithCraft, ZOOM_LIMIT, type ClampState, type ZoomLimitMap } from "./imageryZoomLimit";
import { ESRI_PROBE_MIN_ZOOM, esriZoomStop, PHOTO_PX_MOST, photoZoomStop, pickEsriResolution } from "../lib/baseImagery";
import { RIG_BUTTON_MAX_ZOOM, zoomGoalStep } from "../lib/cameraRig";
import { GlobeTransform, LngLat, MercatorTransform, type LngLatLike, type TestTransform } from "../lib/orbital/mapTransformForTests";

/** A fake tilemap: data to `deepest` everywhere; records every URL and signal. */
function fakeTilemap(deepest: number, opts: { hold?: boolean; fail?: boolean } = {}) {
  const calls: { url: string; signal: AbortSignal }[] = [];
  const pending: (() => void)[] = [];
  const fetchJson = (url: string, signal: AbortSignal): Promise<unknown> => {
    if (url.includes("/identify")) return Promise.resolve(opts.fail ? { error: "x" } : { results: [] });
    calls.push({ url, signal });
    const level = Number(url.split("/tilemap/")[1].split("/")[0]);
    const answer = opts.fail ? { error: "x" } : { data: [level <= deepest ? 1 : 0], valid: true };
    if (!opts.hold) return Promise.resolve(answer);
    return new Promise((res, rej) => {
      signal.addEventListener("abort", () => rej(new Error("aborted")));
      pending.push(() => res(answer));
    });
  };
  return { calls, pending, fetchJson };
}

const flush = () => new Promise((r) => setTimeout(r, 0));
const settleAndFlush = async (lim: ImageryZoomLimiter, lng: number, lat: number, zoom: number, t0: number) => {
  let t = t0;
  for (let i = 0; i < 6; i++) { lim.sample(lng, lat, zoom, t); t += ZOOM_LIMIT.SAMPLE_MS; }
  for (let i = 0; i < 12; i++) await flush();
  return t;
};

test("no lookup below the probe zoom; one lookup per spot once it settles", async () => {
  const tm = fakeTilemap(13);
  const lim = new ImageryZoomLimiter(tm.fetchJson);
  await settleAndFlush(lim, -139.5, 2.0, ESRI_PROBE_MIN_ZOOM - 0.5, 0);
  assert.equal(tm.calls.length, 0, "continental zooms cost no request");
  assert.equal(lim.stop, null);
  const t = await settleAndFlush(lim, -139.5, 2.0, 12, 10_000);
  assert.equal(lim.lookups, 1);
  assert.equal(lim.deepest, 13);
  assert.equal(lim.stop, esriZoomStop(13));
  assert.ok(tm.calls.every((c) => c.url.includes("/tilemap/")), "only tilemap requests");
  // zooming in at the same spot: same key, no second lookup (the stop is known before the camera gets deep)
  await settleAndFlush(lim, -139.5, 2.0, 16, t);
  assert.equal(lim.lookups, 1);
  assert.equal(lim.stop, esriZoomStop(13));
});

test("a spot already looked up clamps at ANY zoom: zooming back in never overshoots", async () => {
  const tm = fakeTilemap(13);
  const lim = new ImageryZoomLimiter(tm.fetchJson);
  let t = await settleAndFlush(lim, -139.5, 2.0, 12, 0);
  assert.equal(lim.stop, esriZoomStop(13));
  // zoom out to a continental view and pan away: no stop there, no request
  t = await settleAndFlush(lim, -100, 40, 5, t);
  assert.equal(lim.stop, null);
  const n = tm.calls.length;
  // pan back to the spot while still zoomed out: its stop is in force BEFORE
  // the camera zooms in (the map's max zoom then clamps the zoom target)
  lim.sample(-139.5, 2.0, 5, t + 100);
  assert.equal(lim.stop, esriZoomStop(13));
  assert.equal(tm.calls.length, n, "no new request for a cached spot");
});

test("leaving a spot aborts its lookup; the new spot gets its own", async () => {
  const tm = fakeTilemap(13, { hold: true });
  const lim = new ImageryZoomLimiter(tm.fetchJson);
  await settleAndFlush(lim, -139.5, 2.0, 12, 0);
  assert.equal(tm.calls.length, 1);
  const first = tm.calls[0].signal;
  // pan ~50 km: another key-level tile
  lim.sample(-139.0, 2.0, 12, 5_000);
  assert.equal(first.aborted, true, "the old spot's request is aborted");
  assert.equal(lim.stop, null, "no stop for a spot not looked up yet");
});

test("an unreadable tilemap sets no stop and is not retried at once", async () => {
  const tm = fakeTilemap(13, { fail: true });
  const lim = new ImageryZoomLimiter(tm.fetchJson);
  const t = await settleAndFlush(lim, -139.5, 2.0, 12, 0);
  assert.equal(lim.stop, null);
  const n = tm.calls.length;
  await settleAndFlush(lim, -139.5, 2.0, 12, t);
  assert.equal(tm.calls.length, n, "no retry inside RETRY_MS");
  await settleAndFlush(lim, -139.5, 2.0, 12, t + ZOOM_LIMIT.RETRY_MS + 1);
  assert.ok(tm.calls.length > n, "asked again after RETRY_MS");
});

test("dispose aborts the lookup in flight", async () => {
  const tm = fakeTilemap(13, { hold: true });
  const lim = new ImageryZoomLimiter(tm.fetchJson);
  await settleAndFlush(lim, -139.5, 2.0, 12, 0);
  lim.dispose();
  assert.equal(tm.calls[0].signal.aborted, true);
});

function fakeMap(zoom: number, maxZoom = 22) {
  const log: string[] = [];
  const m: ZoomLimitMap & { zoom: number; max: number; moving: boolean; log: string[] } = {
    zoom, max: maxZoom, moving: false, log,
    getCenter: () => ({ lng: 0, lat: 0 }),
    getZoom: () => m.zoom,
    getMaxZoom: () => m.max,
    setMaxZoom: (z) => { m.max = z ?? 22; log.push(`max ${z}`); return m; },
    easeTo: (o) => { log.push(`ease ${o.zoom}`); m.moving = true; return m; },
    isMoving: () => m.moving,
  };
  return m;
}

const run = (m: ReturnType<typeof fakeMap>, s: ClampState, stop: number | null, from: number, ms: number) => { for (let t = from; t <= from + ms; t += ZOOM_LIMIT.SAMPLE_MS) applyZoomStop(m, stop, 22, s, t); return from + ms; };

test("the clamp: past the stop it goes no deeper at once, and backs off once at rest", () => {
  const stop = esriZoomStop(13), m = fakeMap(17), s = clampState();
  m.moving = true; // the wheel is still turning
  run(m, s, stop, 0, 2000);
  assert.deepEqual(m.log, ["max 17"], "no ease while it moves");
  m.zoom = 16.2; // the user zooms out: the limit follows
  run(m, s, stop, 2100, 0);
  assert.equal(m.max, 16.2);
  m.moving = false;
  run(m, s, stop, 2200, 100);
  assert.ok(!m.log.some((l) => l.startsWith("ease")), "not in the same breath");
  run(m, s, stop, 2400, 200);
  assert.deepEqual(m.log.at(-1), `ease ${stop}`);
  m.moving = false; m.zoom = 14; // a wheel turn cancelled the ease: asked again, also from just past the stop
  run(m, s, stop, 2700, 600);
  assert.equal(m.log.filter((l) => l.startsWith("ease")).length >= 2, true);
  m.zoom = stop; m.moving = false;
  run(m, s, stop, 4000, 100);
  assert.equal(m.max, stop);
  // a sharper place (or none known): the limit lifts at once
  run(m, s, null, 5000, 0);
  assert.equal(m.max, 22);
});

test("the clamp: under the stop it is set directly, and never above the map's own", () => {
  const m = fakeMap(11), s = clampState();
  run(m, s, 12.48, 0, 0);
  assert.deepEqual(m.log, ["max 12.48"]);
  const n = fakeMap(11, 19), u = clampState();
  applyZoomStop(n, 21, 19, u, 0);
  assert.deepEqual([n.log, n.max], [[], 19]);
});

test("a pan to a place a little less sharp leaves the camera alone; a much less sharp one takes it back", () => {
  const m = fakeMap(18.3), s = clampState();
  run(m, s, 18.48, 0, 1000);
  run(m, s, 18.0, 1100, 3000);
  assert.ok(!m.log.some((l) => l.startsWith("ease")));
  assert.equal(m.max, 18.3, "but no deeper");
  run(m, s, 16.5, 4200, 1000);
  assert.equal(m.log.filter((l) => l === "ease 16.5").length, 1);
});

test("how sharp the photo is: Esri's own figure for the level that is drawn", () => {
  const row = (lo: number, hi: number, res: string) => ({ attributes: { MinMapLevel: String(lo), MaxMapLevel: String(hi), "RESOLUTION (M)": res } });
  const body = { results: [row(12, 19, "0.6"), row(0, 11, "15"), row(16, 19, "0.3"), { attributes: {} }, null] };
  assert.equal(pickEsriResolution(body, 19), 0.3);
  assert.equal(pickEsriResolution(body, 14), 0.6);
  assert.equal(pickEsriResolution(body, 20), null);
  for (const bad of [null, {}, { results: 3 }, { error: "x" }]) assert.equal(pickEsriResolution(bad, 10), null);
  // two screen pixels to one of the photo: at the closest, 0.6 m is twice as far away as 0.3 m
  assert.ok(Math.abs(photoZoomStop(0.3, 35) - photoZoomStop(0.6, 35) - 1) < 1e-9);
  const z = photoZoomStop(0.5, 35), mPerPx = (40_075_016.686 / 512) * Math.cos((35 * Math.PI) / 180) / 2 ** z;
  assert.ok(Math.abs(0.5 / mPerPx - PHOTO_PX_MOST) < 1e-9);
});

test("the stop is the softer of the two: how deep the tiles go and how sharp the photo is", async () => {
  const answers = (deepest: number, res: number | null) => (url: string, signal: AbortSignal) => url.includes("/identify")
    ? (res == null ? Promise.reject(new Error("down")) : Promise.resolve({ results: [{ attributes: { MinMapLevel: "12", MaxMapLevel: "23", "RESOLUTION (M)": res } }] }))
    : fakeTilemap(deepest).fetchJson(url, signal);
  for (const [deepest, res, want] of [[19, 0.3, esriZoomStop(19)], [19, 1.2, photoZoomStop(1.2, 35)], [23, 0.08, photoZoomStop(0.08, 35)], [19, null, esriZoomStop(19)]] as const) {
    const lim = new ImageryZoomLimiter(answers(deepest, res));
    await settleAndFlush(lim, -80, 35, 12, 0);
    assert.equal(lim.stop, want, `${deepest} ${res}`);
  }
});

test("a craft may be seen up close wherever it is: held, no stop; tapped, where it fills the view; elsewhere the ground's", () => {
  const view = { camPx: 1300, shortSidePx: 870 }, ocean = 12.48, ship = { lng: -139.5, lat: 2, lengthM: 200 };
  assert.equal(stopWithCraft(ocean, "held", ship, view), null);
  assert.equal(stopWithCraft(ocean, null, ship, view), ocean);
  const z = stopWithCraft(ocean, ship, { lng: -139.501, lat: 2 }, view)!;
  assert.ok(z > 16.5 && z < 19, `${z}`);
  assert.equal(stopWithCraft(ocean, ship, { lng: -139.6, lat: 2 }, view), ocean, "11 km off");
  assert.equal(stopWithCraft(ocean, { ...ship, lng: 179.999 }, { lng: -179.999, lat: 2 }, view)! > 16, true, "across the date line");
  assert.equal(stopWithCraft(20, ship, ship, view), 20, "never farther than the ground allows");
  assert.equal(stopWithCraft(null, ship, ship, view), null);
});

// ── from a poor place to a sharp one, on MapLibre's own camera ──────────────
type Cam = TestTransform & { maxZoom: number; cameraToCenterDistance: number; setMaxZoom(z: number): void; setLocationAtPoint(l: LngLatLike, p: { x: number; y: number }): void };
const POOR = 16.48, SHARP = 19.48, SAHARA = [10, 23.5] as const, CHARLOTTE = [-80.8529, 35.2258] as const;

/** ui/camera.ts's bookkeeping: with 3D terrain on, a copy takes the changes and lives until the camera rests. */
function realMap(kind: "globe" | "flat", terrain: boolean) {
  const tr = new (kind === "globe" ? GlobeTransform : MercatorTransform)({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 80, renderWorldCopies: true }) as Cam;
  if (kind === "globe") (tr as unknown as { _globeness: number })._globeness = 0; // this close the globe is drawn flat
  tr.resize(400, 800);
  const m = {
    transform: tr, _requestedCameraState: undefined as Cam | undefined, moving: false,
    write(change: (t: Cam) => void) {
      const t = terrain ? (m._requestedCameraState ??= tr.clone() as Cam) : tr;
      change(t);
      if (terrain) tr.apply(t.clone(), false);
    },
    rest() { m._requestedCameraState = undefined; m.moving = false; },
    getCenter: () => tr.center, getZoom: () => tr.zoom, getMaxZoom: () => tr.maxZoom, isMoving: () => m.moving,
    setMaxZoom(z: number | null) { m.write((t) => t.setMaxZoom(z ?? 22)); return m; },
    easeTo(o: { zoom: number }) { m.write((t) => t.setZoom(o.zoom)); m.rest(); return m; },
    /** a search, a link or a flight that ends there */
    go(at: readonly [number, number], zoom: number) { m.write((t) => { t.setCenter(new LngLat(...at)); t.setZoom(zoom); }); m.rest(); },
    /** two fingers (or a drag, by = 0): the hand slides a little before the first zoom step */
    fingers(by: number) {
      m.moving = true;
      const at = { x: 210, y: 405 };
      for (let i = 0; i <= 10; i++) m.write((t) => { const l = t.screenPointToLocation({ x: 200, y: 400 }); if (i && by) t.setZoom(t.zoom + by / 10); t.setLocationAtPoint(l, at); });
      m.rest();
    },
    /** the + button: the rig's goal, written with jumpTo each frame */
    button() {
      for (let i = 0; i < 40; i++) m.go([tr.center.lng, tr.center.lat], zoomGoalStep(tr.zoom, tr.zoom, 0.25, 0, tr.maxZoom, SHARP > RIG_BUTTON_MAX_ZOOM ? tr.maxZoom : RIG_BUTTON_MAX_ZOOM));
    },
  };
  return m;
}
/** zoomed right in where the photo is poor, then taken to where it is sharp, and the stop there found */
function poorToSharp(m: ReturnType<typeof realMap>): { sample: (stop: number | null) => void } {
  const s = clampState();
  let t = 0;
  const sample = (stop: number | null) => { t += ZOOM_LIMIT.SAMPLE_MS; applyZoomStop(m as unknown as ZoomLimitMap, stop, 22, s, t); };
  m.go(SAHARA, 14); sample(POOR);
  for (let i = 0; i < 3; i++) m.fingers(2);
  assert.equal(m.getZoom().toFixed(2), String(POOR), "held at the poor place's stop");
  m.go(CHARLOTTE, 17); sample(SHARP);
  return { sample };
}
const near = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) < 0.01, `${what}: ${a}, not ${b}`);

for (const kind of ["globe", "flat"] as const) for (const terrain of [true, false]) {
  const on = `${kind}, 3D terrain ${terrain ? "on" : "off"}`;
  test(`poor place to sharp place (${on}): a drag, a pinch, the buttons and a search all get the new stop`, () => {
    for (const [what, act] of [
      ["drag then pinch", (m: ReturnType<typeof realMap>) => { m.fingers(0); m.fingers(4); }],
      ["pinch", (m: ReturnType<typeof realMap>) => { m.fingers(4); }],
      ["buttons", (m: ReturnType<typeof realMap>) => { m.button(); }],
      ["drag then buttons", (m: ReturnType<typeof realMap>) => { m.fingers(0); m.button(); }],
      ["search", (m: ReturnType<typeof realMap>) => { m.go(CHARLOTTE, 21); }],
      ["drag then search", (m: ReturnType<typeof realMap>) => { m.fingers(0); m.go(CHARLOTTE, 21); }],
    ] as const) {
      const m = realMap(kind, terrain);
      poorToSharp(m); // and no sample after it: the limit has to hold through the gesture by itself
      act(m);
      near(m.getMaxZoom(), SHARP, `${what}, limit`);
      near(m.getZoom(), SHARP, `${what}, zoom`);
    }
  });
  test(`poor place to a followed plane (${on}): no stop from the ground, and it comes back after`, () => {
    const m = realMap(kind, terrain), { sample } = poorToSharp(m);
    const held = stopWithCraft(POOR, "held", { lng: 0, lat: 0 }, { camPx: 1300, shortSidePx: 400 });
    m.go(SAHARA, 16); sample(POOR); m.fingers(3); sample(held);
    m.fingers(0); m.go(SAHARA, 20.5);
    near(m.getZoom(), 20.5, "close to the plane");
    m.fingers(0);
    near(m.getMaxZoom(), 22, "limit while held");
    sample(POOR); m.moving = false; for (let i = 0; i < 8; i++) sample(POOR);
    near(m.getZoom(), POOR, "back to the ground's stop");
  });
}

test("a limit something else moved is right again on the next sample", () => {
  const m = realMap("globe", true), { sample } = poorToSharp(m);
  m.write((t) => t.setMaxZoom(POOR));
  sample(SHARP);
  near(m.getMaxZoom(), SHARP, "limit");
  setMapMaxZoom(m as unknown as ZoomLimitMap, 22);
  m.fingers(0);
  near(m.getMaxZoom(), 22, "given back");
});
