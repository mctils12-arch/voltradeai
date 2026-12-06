// imageryZoomLimit.test.ts — owner report 2026-12-06: the camera stops
// zooming where Esri's imagery stops (and the placeholder is never drawn).
import test from "node:test";
import assert from "node:assert/strict";
import { applyZoomStop, ImageryZoomLimiter, ZOOM_LIMIT, type ZoomLimitMap } from "./imageryZoomLimit";
import { ESRI_PROBE_MIN_ZOOM, esriZoomStop } from "../lib/baseImagery";

/** A fake tilemap: data to `deepest` everywhere; records every URL and signal. */
function fakeTilemap(deepest: number, opts: { hold?: boolean; fail?: boolean } = {}) {
  const calls: { url: string; signal: AbortSignal }[] = [];
  const pending: (() => void)[] = [];
  const fetchJson = (url: string, signal: AbortSignal): Promise<unknown> => {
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

test("the clamp: eases down to the stop once, then holds it; raising is immediate", () => {
  const stop = esriZoomStop(13);
  const m = fakeMap(17);
  const easing = { to: null as number | null };
  let applied = 22;
  // past the stop: one ease, max zoom not lowered under the camera (no jump)
  applied = applyZoomStop(m, stop, 22, applied, easing);
  applied = applyZoomStop(m, stop, 22, applied, easing);
  assert.deepEqual(m.log, [`ease ${stop}`]);
  assert.equal(applied, 22);
  // a wheel turn cancelled the ease short of the stop: asked again
  m.moving = false;
  applied = applyZoomStop(m, stop, 22, applied, easing);
  assert.deepEqual(m.log, [`ease ${stop}`, `ease ${stop}`]);
  // the ease landed: now the max zoom holds the camera there
  m.zoom = stop; m.moving = false;
  applied = applyZoomStop(m, stop, 22, applied, easing);
  assert.equal(applied, stop);
  assert.equal(m.max, stop);
  // a deeper spot (or no stop known): the limit lifts at once
  applied = applyZoomStop(m, null, 22, applied, easing);
  assert.equal(applied, 22);
  assert.equal(m.max, 22);
  // already under the stop: set directly, no ease
  const m2 = fakeMap(11);
  const a2 = applyZoomStop(m2, stop, 22, 22, { to: null });
  assert.equal(a2, stop);
  assert.deepEqual(m2.log, [`max ${stop}`]);
  // never above the map's own max
  const m3 = fakeMap(11, 19);
  assert.equal(applyZoomStop(m3, esriZoomStop(23), 19, 19, { to: null }), 19);
});
