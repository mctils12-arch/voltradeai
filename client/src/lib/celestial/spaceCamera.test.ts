// The space frame's own camera, driven like a person would: wheel, fingers, taps, flights. No graphics chip: the Moon is
// a stand-in that writes down the camera it was asked to draw with, and the clock and frames are ours.
import test from "node:test";
import assert from "node:assert/strict";
import type { MoonView } from "./moonGlobeMath.ts";
import type { SpaceFrameHandle } from "./spaceFrame.ts";

const G = globalThis as any;
let now = 1000;
let frames = new Map<number, (t: number) => void>();
let nextId = 1;
const kept: Record<string, unknown> = {};
const put = (k: string, v: unknown): void => { kept[k] = Object.getOwnPropertyDescriptor(G, k); Object.defineProperty(G, k, { value: v, configurable: true, writable: true }); };
const paint = (): unknown => new Proxy({} as any, {
  get: (t, k) => k in t ? t[k] : k === "measureText" ? (s: string) => ({ width: s.length * 6 })
    : k === "createImageData" ? (w: number, h: number) => ({ data: new Uint8ClampedArray(4 * w * h) })
      : /^create.*Gradient$/.test(String(k)) ? () => ({ addColorStop() { /* */ } }) : () => undefined,
  set: (t, k, v) => { t[k] = v; return true; },
});
const el = (): unknown => ({ style: {}, width: 0, height: 0, getContext: (t: string) => (t === "2d" ? paint() : null), remove() { /* */ }, addEventListener() { /* */ }, removeEventListener() { /* */ } });

test.before(() => {
  put("performance", { now: () => now });
  put("requestAnimationFrame", (f: (t: number) => void) => { frames.set(nextId, f); return nextId++; });
  put("cancelAnimationFrame", (i: number) => frames.delete(i));
  put("document", { createElement: el, hidden: false });
  put("window", G);
  put("fetch", () => new Promise(() => { /* never */ }));
  put("Image", class { addEventListener(): void { /* */ } });
});
test.after(() => { for (const [k, d] of Object.entries(kept)) if (d) Object.defineProperty(G, k, d as PropertyDescriptor); else delete G[k]; });

const W = 1440, H = 900, DEG = Math.PI / 180;
interface Rig { h: SpaceFrameHandle; run(ms: number, each?: () => void): void; wheel(dy: number, x?: number, y?: number): void; view(): MoonView; ptr(t: string, id: number, x: number, y: number): void }
async function rig(day = 0): Promise<Rig> {
  const { mountSpaceFrame } = await import("./spaceFrame.ts");
  frames = new Map();
  let view: MoonView | null = null;
  const on: Record<string, (e: unknown) => void> = {};
  const box = { clientWidth: W, clientHeight: H, firstChild: null, insertBefore() { /* */ }, style: {}, getBoundingClientRect: () => ({ left: 0, top: 0, width: W, height: H }), addEventListener: (k: string, f: (e: unknown) => void) => { on[k] = f; }, removeEventListener() { /* */ } };
  const moon = () => ({ ready: true, canvas: { width: 1, height: 1 }, heightM: () => 0, credit: () => "", stats: () => ({}), dispose() { /* */ }, resize() { /* */ }, render: (v: MoonView) => { view = v; return false; } });
  const h = mountSpaceFrame(box as unknown as HTMLElement, {
    timeMs: Date.UTC(2026, 11, 29, 16) + day * 86_400_000, mountMoon: moon as never,
    getMapSeam: () => ({ zoom: 1, minZoom: 0, centerLatDeg: 35, centerLonDeg: -80 }), applyEarthAnchor() { /* */ }, recenterMap() { /* */ }, onExitToMap() { /* */ },
  });
  return {
    h, view: () => view!,
    run(ms, each) { for (let t = 0; t < ms; t += 16) { now += 16; const f = [...frames.values()]; frames.clear(); f.forEach((g) => g(now)); each?.(); } },
    wheel: (deltaY, x = W / 2, y = H / 2) => on.wheel({ deltaY, clientX: x, clientY: y, preventDefault() { /* */ } }),
    ptr: (t, id, x, y) => on[`pointer${t}`]({ pointerId: id, clientX: x, clientY: y, button: 0 }),
  };
}
const dot = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number => a.x * b.x + a.y * b.y + a.z * b.z;
/** degrees between straight down and where the camera looks. */
const lean = (v: MoonView): number => Math.acos(Math.min(1, -dot(v.f, v.eye) / Math.hypot(v.eye.x, v.eye.y, v.eye.z))) / DEG;
/** how much the camera turned about its own line of sight between two frames. */
const roll = (a: MoonView, b: MoonView): number => Math.abs(Math.atan2(dot(b.r, a.u), dot(b.r, a.r))) / DEG;
const altKm = (v: MoonView): number => (Math.hypot(v.eye.x, v.eye.y, v.eye.z) - 1) * 1737.4;

test("OWNER 2026-12-29 (the weird turny thing): after a site visit, a zoom out and back in stays straight", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  s.h.flyToSite("apollo11"); s.run(5000);
  assert.ok(lean(s.view()) > 40, "a site is still seen leaning");
  for (let i = 0; i < 30; i++) { s.wheel(100); s.run(64); }
  assert.ok(lean(s.view()) < 0.5);
  let most = 0;
  for (let i = 0; i < 30; i++) { s.wheel(-100, 800, 380); s.run(64, () => { most = Math.max(most, lean(s.view())); }); }
  assert.ok(altKm(s.view()) < 200, `${altKm(s.view())}`);
  assert.ok(most < 0.5, `the view leaned ${most.toFixed(1)} degrees by itself on the way in`);
  s.h.dispose();
});

test("a site near the pole is reached, left and zoomed into without the view spinning", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  let last = s.view(), most = 0;
  const watch = (): void => { most = Math.max(most, roll(last, s.view())); last = s.view(); };
  s.h.flyToSite("im2"); s.run(5000, watch);
  for (let i = 0; i < 16; i++) { s.wheel(100); s.run(64, watch); }
  for (let i = 0; i < 20; i++) { s.wheel(-100, 760, 560); s.run(64, watch); }
  assert.ok(most < 4, `${most.toFixed(1)} degrees in one frame`);
  s.h.dispose();
});

test("a flight stopped half way by the wheel keeps the view it has", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  s.h.flyToSite("apollo15"); s.run(1300);
  const at = lean(s.view());      // (seen from the eye, a kept lean reads up to 3 degrees more as the ground gets flatter)
  for (let i = 0; i < 12; i++) { s.wheel(-100); s.run(64); }
  assert.ok(lean(s.view()) <= at + 4, `${at.toFixed(1)} became ${lean(s.view()).toFixed(1)}`);
  s.h.dispose();
});

test("from Earth the Moon is flown to from its lit near side, and never through the Earth", async () => {
  for (const day of [0, 7, 14, 21]) {
    const s = await rig(day);
    for (let i = 0; i < 12; i++) { s.wheel(100); s.run(64); }
    s.h.flyTo("moon");
    let nearest = Infinity;
    s.run(5000, () => { const st = s.h.getState(); if (st.flying) nearest = Math.min(nearest, st.bodies.find((b) => b.id === "earth")!.layoutDistM / 6.371e6); });
    assert.ok(nearest > 4, `day ${day}: ${nearest.toFixed(1)} Earth radii`);
    assert.ok(s.h.getState().bodies.find((b) => b.id === "moon")!.litFraction > 0.49, `day ${day}`);
    const v = s.view();
    assert.ok(v.eye.x / Math.hypot(v.eye.x, v.eye.y, v.eye.z) > -0.1, `day ${day}: over the far side`);   // body x = the middle of the near side
    s.h.dispose();
  }
});

test("two fingers closing not quite straight zoom and do not turn; a real twist does", async () => {
  const s = await rig();
  s.h.flyTo("moon"); s.run(5000);
  for (let i = 0; i < 14; i++) { s.wheel(-100); s.run(64); }
  const pinch = (deg: number, open: number): void => {
    s.ptr("down", 1, 640, 450); s.ptr("down", 2, 800, 450);
    for (let i = 1; i <= 20; i++) { const a = (deg * DEG * i) / 20, r = 80 + (open * i) / 20; s.ptr("move", 1, 720 - r * Math.cos(a), 450 - r * Math.sin(a)); s.ptr("move", 2, 720 + r * Math.cos(a), 450 + r * Math.sin(a)); s.run(16); }
    s.ptr("up", 1, 0, 0); s.ptr("up", 2, 0, 0); s.run(200);
  };
  let v = s.view(); const high = altKm(v);
  pinch(7, 60);
  assert.ok(roll(v, s.view()) < 1, `${roll(v, s.view()).toFixed(1)}`);
  assert.ok(altKm(s.view()) < high * 0.8);
  v = s.view();
  pinch(50, 0);
  assert.ok(roll(v, s.view()) > 20, `${roll(v, s.view()).toFixed(1)}`);
  s.h.dispose();
});
