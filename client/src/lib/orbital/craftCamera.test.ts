// Run: npx tsx --test client/src/lib/orbital/craftCamera.test.ts
//
// The satellite camera end to end without a browser: the real controller, the real gesture binder, the real
// writer and the installed MapLibre's own globe transform, 60 frames a second, with a craft moving at its real
// orbital speed. Every check asks where the craft is DRAWN. The July checks read the camera's own numbers
// (centre, height) and passed while the satellite was off the screen.
import { test, beforeEach, after, mock } from "node:test";
import assert from "node:assert/strict";
import { RIG_DRAG_TILT_DEG_PX, RIG_TILT_DEG_S } from "../cameraRig";
import { FrameLoop } from "../../render/frameCore";
import { CraftCamera, carryBearing, PAN_MARGIN_PX, PAST_STOP_DEG, type CraftFrame } from "./craftCamera";
import { CraftCameraWriter, DOUBLE_TAP_MS, bindCraftGestures, insetsFrom, readPose, readView, type CameraMap } from "./craftCameraMap";
import { CraftCameraHost } from "./craftCameraHost";
import { globeHalf, projectOnGlobe, setGlobeCenterElevationActive } from "./globeCenterElevation";
import { fromVec, frameAt, modelRotation, rangeKmForZoom, zoomForRangeKm, type Craft, type Vec } from "./craftPose";

import { installTerrainCamera, type CameraMapLike } from "../terrainCamera";
import { GlobeTransform, LngLat, type TestTransform } from "./mapTransformForTests";

beforeEach(() => setGlobeCenterElevationActive(false));
after(() => setGlobeCenterElevationActive(false));

const DESK = { w: 1440, h: 900 }, PHONE = { w: 412, h: 915 };
const R = 6371.0088;

/** A circular orbit over a turning Earth: real speeds, no SGP4 needed. */
function orbit(altKm: number, incDeg: number, startDeg = 20) {
  const n = Math.sqrt(398600.4418 / (R + altKm) ** 3), we = 7.2921159e-5, i = (incDeg * Math.PI) / 180;
  return (sec: number): Craft => {
    const u = (startDeg * Math.PI) / 180 + n * sec;
    const x = Math.cos(u), y = Math.sin(u) * Math.cos(i), z = Math.sin(u) * Math.sin(i), a = we * sec;
    const ex = x * Math.cos(a) + y * Math.sin(a), ey = -x * Math.sin(a) + y * Math.cos(a);
    return fromVec([ey * (1 + altKm / R), z * (1 + altKm / R), ex * (1 + altKm / R)] as Vec);
  };
}
const CRAFTS = {
  "ISS, 420 km": orbit(420, 51.6),
  "low and fast, 190 km": orbit(190, 42),
  "polar, over the pole": orbit(700, 98.2, 78),
  "GPS, 20,200 km": orbit(20200, 55),
  "geostationary": orbit(35786, 0.05),
};

type Listener = (e: object) => void;
/** a fake DOM element: listeners by type, on the element and on window */
class El {
  style: Record<string, string> = {}; clientHeight = 900; box = { left: 0, top: 0, right: 0, bottom: 0 };
  getBoundingClientRect() { return this.box; }
  l = new Map<string, Set<Listener>>();
  addEventListener(t: string, f: Listener) { (this.l.get(t) ?? this.l.set(t, new Set()).get(t)!).add(f); }
  removeEventListener(t: string, f: Listener) { this.l.get(t)?.delete(f); }
  emit(t: string, e: object) { [...(this.l.get(t) ?? [])].forEach((f) => f({ type: t, preventDefault() {}, ...e })); }
  get count() { let n = 0; this.l.forEach((s) => { n += s.size; }); return n; }
}

interface Toggle { enable(): void; disable(): void; isEnabled(): boolean }
type Gestures = Record<"scrollZoom" | "dragPan" | "dragRotate" | "doubleClickZoom" | "touchZoomRotate", Toggle>;
interface TestMap extends Gestures {
  transform: TestTransform; clamped: boolean;
  getMinZoom(): number; getCanvasContainer(): El; stop(): void; jumpTo(o?: object): void; fire(t: string): void;
  setCenterClampedToGround(v: boolean): void; _getTransformForUpdate(): TestTransform; _applyUpdatedTransform(t: TestTransform): void;
  easeTo?: (o: object) => void; flyTo?: (o: object) => void;
}

function rig(size: { w: number; h: number }, craftAt: (s: number) => Craft) {
  const win = new El(); (globalThis as unknown as { window: El }).window = win;
  const el = new El(); el.clientHeight = size.h; el.box = { left: 0, top: 0, right: size.w, bottom: size.h };
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false });
  tr.resize(size.w, size.h); tr.setZoom(3.2); tr.setCenter(new LngLat(-60, 20)); tr.setZoom(3.2);
  const fired: Record<string, number> = {}; let stops = 0;
  const handler = () => { let on = true; return { enable() { on = true; }, disable() { on = false; }, isEnabled: () => on }; };
  const map: TestMap = {
    transform: tr, getMinZoom: () => 0, getCanvasContainer: () => el,
    stop() { stops++; }, jumpTo() { throw new Error("jumpTo cancels every gesture in progress (stop -> handlers.stop): the lock must not call it"); },
    fire(t: string) { fired[t] = (fired[t] ?? 0) + 1; }, setCenterClampedToGround(v: boolean) { map.clamped = v; }, clamped: true,
    _getTransformForUpdate: () => tr,
    // MapLibre's own: clone, then apply to the live transform
    _applyUpdatedTransform(t: TestTransform) { const f = t.clone(); map.transform.apply(f, false); },
    scrollZoom: handler(), dragPan: handler(), dragRotate: handler(), doubleClickZoom: handler(), touchZoomRotate: handler(),
  };
  let ms = 1000;
  const loop = new FrameLoop(() => ({ now: () => ms, scheduler: { request: () => 1, cancel() {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } }));
  const cam = new CraftCamera();
  const writer = new CraftCameraWriter(map as unknown as CameraMap, LngLat);
  const craft = () => craftAt((ms - 1000) / 1000);
  let last: CraftFrame | null = null;
  loop.register(() => { const f = cam.frame(craft(), ms); if (f) { writer.hold(ms); writer.write(f, ms); last = f; } }, 1);
  const step = (n = 1, each?: (i: number) => void) => { for (let i = 0; i < n; i++) { each?.(i); ms += 1000 / 60; loop.tick(ms); } };
  const where = () => { const c = craft(); return projectOnGlobe(map.transform, c.lonDeg, c.latDeg, c.altKm * 1000); };
  const off = () => { const p = where(); return p ? Math.hypot(p.x - size.w / 2, p.y - size.h / 2) : Infinity; };
  return {
    el, win, map, cam, writer, loop, step, craft, where, off, fired, stops: () => stops, last: () => last!, now: () => ms, skip: (t: number) => { ms += t; },
    advance: () => step(1),
    lock: () => { assert.equal(writer.ready(), true); cam.engage(readPose(map), craft(), "craft", readView(map), ms); },
    bind: () => bindCraftGestures(map as unknown as CameraMap, cam, () => ms),
  };
}
const touch = (id: number, x: number, y: number) => ({ pointerId: id, pointerType: "touch", button: 0, clientX: x, clientY: y });
const mouse = (x: number, y: number, o = {}) => ({ pointerId: 1, pointerType: "mouse", button: 0, clientX: x, clientY: y, ...o });

for (const [name, at] of Object.entries(CRAFTS)) for (const size of [DESK, PHONE]) {
  test(`stays dead centre through zoom, turn and tilt while it moves: ${name}, ${size.w}px`, () => {
    const r = rig(size, at); r.lock(); r.step(120);
    assert.ok(r.off() < 0.05, `locked: ${r.off()} px off`);
    const off = r.bind();
    let worst = 0;
    const watch = () => { worst = Math.max(worst, r.off()); };
    // one-finger drag, held for a second in the middle, then a pinch out and in, then a wheel burst
    r.el.emit("pointerdown", touch(1, 200, 400));
    r.step(40, (i) => { r.win.emit("pointermove", touch(1, 200 + i * 4, 400 - i * 3)); watch(); });
    r.step(60, watch);
    r.step(40, (i) => { r.win.emit("pointermove", touch(1, 360 - i * 2, 283 - i * 2)); watch(); });
    r.win.emit("pointerup", touch(1, 280, 203));
    r.step(40, watch);
    const turned = r.map.transform.pitch;
    assert.ok(turned > 20, `the drag tilted the view (${turned.toFixed(1)})`);
    r.el.emit("pointerdown", touch(1, 180, 450)); r.el.emit("pointerdown", touch(2, 230, 450));
    const z0 = r.last().sizeZoom;
    r.step(40, (i) => { r.win.emit("pointermove", touch(1, 180 - i * 2, 450)); r.win.emit("pointermove", touch(2, 230 + i * 2, 450)); watch(); });
    r.win.emit("pointerup", touch(1, 100, 450)); r.win.emit("pointerup", touch(2, 310, 450));
    r.step(60, watch);
    assert.ok(r.last().sizeZoom > z0 + 1, `the pinch zoomed (${z0.toFixed(2)} -> ${r.last().sizeZoom.toFixed(2)})`);
    r.step(50, (i) => { if (i % 5 === 0) r.el.emit("wheel", { deltaY: 100, deltaMode: 0, ctrlKey: false }); watch(); });
    r.step(120, watch);
    assert.ok(worst < 0.05, `never left the centre: worst ${worst.toFixed(3)} px`);
    assert.equal(r.where()!.hidden, false);
    assert.equal(r.stops(), 1, "MapLibre's stop() ran once, on taking hold, never during a gesture");
    off();
  });
}

test("the range is held in kilometres: a satellite climbing in latitude does not breathe in and out", () => {
  const r = rig(DESK, orbit(700, 98.2, 40)); r.lock(); r.step(200);
  const camKm = () => { const c = r.map.transform.cameraPosition, k = r.craft(), u = frameAt(k.lonDeg, k.latDeg).up, h = 1 + k.altKm / R; return Math.hypot(c[0] - u[0] * h, c[1] - u[1] * h, c[2] - u[2] * h) * R; };
  const a = camKm(), z = r.map.transform.zoom;
  for (let i = 0; i < 40; i++) { r.skip(12_000); r.step(1); assert.ok(Math.abs(camKm() - a) < 0.5, `range ${a} -> ${camKm()}`); assert.ok(r.off() < 0.05, `off ${r.off()}`); }
  assert.ok(Math.abs(r.map.transform.zoom - z) > 0.5, "while the map's own zoom number swings with latitude");
  assert.ok(Math.abs(r.last().sizeZoom - 4.3) < 1e-6);
});

test("over the pole the ground slides by; it does not spin", () => {
  const at = orbit(700, 98.2, 70);
  let b = 0, p = at(0), turnedCompass = 0, prev = 0;
  for (let s = 1; s < 600; s++) { const c = at(s); b = carryBearing(p, c, b); p = c; const d = ((b - prev + 540) % 360) - 180; turnedCompass += Math.abs(d); prev = b; }
  assert.ok(turnedCompass > 90, "north itself swings round");
  // carried direction against the track: constant
  const track = (s: number) => { const a = at(s), c = at(s + 1), f = frameAt(a.lonDeg, a.latDeg), u = frameAt(c.lonDeg, c.latDeg).up; return (Math.atan2(u[0] * f.east[0] + u[1] * f.east[1] + u[2] * f.east[2], u[0] * f.north[0] + u[1] * f.north[1] + u[2] * f.north[2]) * 180) / Math.PI; };
  const d0 = track(0), d1 = track(599);
  assert.ok(Math.abs((((b - d1) - (0 - d0) + 540) % 360) - 180) < 6);
});

test("a tab left and reopened is right on the first frame", () => {
  const r = rig(PHONE, CRAFTS["ISS, 420 km"]); r.lock(); r.step(120);
  r.skip(20 * 60_000); r.step(1);
  assert.ok(r.off() < 0.05, `${r.off()} px off after twenty minutes away`);
});

test("pan slides it in the frame and stops at the edge; it never lets go", () => {
  const r = rig(PHONE, CRAFTS["ISS, 420 km"]); r.lock(); r.step(100); const off = r.bind();
  r.el.emit("pointerdown", touch(1, 150, 400)); r.el.emit("pointerdown", touch(2, 250, 400));
  const z = r.last().sizeZoom;
  r.step(80, (i) => { r.win.emit("pointermove", touch(1, 150 + i * 6, 400 + i * 8)); r.win.emit("pointermove", touch(2, 250 + i * 6, 400 + i * 8)); });
  r.win.emit("pointerup", touch(1, 0, 0)); r.win.emit("pointerup", touch(2, 0, 0)); r.step(120);
  const p = r.where()!;
  assert.ok(Math.abs(p.x - (PHONE.w - PAN_MARGIN_PX)) < 0.5 && Math.abs(p.y - (PHONE.h - PAN_MARGIN_PX)) < 0.5, `at the corner: ${JSON.stringify(p)}`);
  assert.ok(Math.abs(r.last().sizeZoom - z) < 0.02, "sliding is not zooming");
  assert.equal(r.cam.mode, "craft");
  r.el.emit("pointerdown", touch(3, 200, 300)); r.win.emit("pointerup", touch(3, 200, 300)); r.step(5);
  r.el.emit("pointerdown", touch(3, 202, 301)); r.win.emit("pointerup", touch(3, 202, 301)); r.step(150);
  assert.ok(r.off() < 0.5, "a double tap brings it back to the middle");
  off();
});

test("a pinch with drifting fingers does not nudge the craft or turn the view", () => {
  const r = rig(PHONE, CRAFTS["ISS, 420 km"]); r.lock(); r.step(100); const off = r.bind();
  const b = r.map.transform.bearing;
  r.el.emit("pointerdown", touch(1, 180, 400)); r.el.emit("pointerdown", touch(2, 230, 400));
  r.step(30, (i) => { r.win.emit("pointermove", touch(1, 180 - i * 2 + i * 0.3, 400 + i * 0.2)); r.win.emit("pointermove", touch(2, 230 + i * 2 + i * 0.3, 400 - i * 0.2)); assert.ok(r.off() < 0.05); });
  assert.ok(Math.abs(r.map.transform.bearing - b) < 0.3);
  off();
});

test("panels: the craft sits in the middle of what they leave free", () => {
  const r = rig(PHONE, CRAFTS["ISS, 420 km"]); r.lock();
  const i = insetsFrom({ left: 0, top: 0, right: 412, bottom: 915 }, [{ left: 0, top: 560, right: 412, bottom: 915 }, { left: 10, top: 60, right: 180, bottom: 100 }]);
  assert.deepEqual(i, { left: 0, top: 0, right: 0, bottom: 355 });
  r.cam.setInsets(i); r.step(150);
  assert.ok(Math.abs(r.where()!.y - 280) < 0.5, JSON.stringify(r.where()));
  assert.deepEqual(insetsFrom({ left: 0, top: 0, right: 1440, bottom: 900 }, [{ left: 1060, top: 60, right: 1420, bottom: 700 }]), { left: 0, top: 0, right: 380, bottom: 0 });
  // the legend beside an open card lies over the middle: the craft moves up, the shortest way off it; at the edge it costs nothing
  const desk = { left: 0, top: 0, right: 1280, bottom: 850 };
  assert.deepEqual(insetsFrom(desk, [{ left: 69, top: 66, right: 420, bottom: 284 }], [{ left: 432, top: 395, right: 704, bottom: 786 }]), { left: 0, top: 0, right: 0, bottom: 455 });
  assert.deepEqual(insetsFrom(desk, [], [{ left: 19, top: 395, right: 290, bottom: 786 }]), { left: 0, top: 0, right: 0, bottom: 0 });
});

test("Inspect, Orbit and on board: the craft keeps its place through every change", () => {
  for (const at of [CRAFTS["ISS, 420 km"], CRAFTS.geostationary]) {
    const r = rig(DESK, at); r.lock(); r.step(120);
    for (const k of ["inspect", "orbit"] as const) {
      r.cam.go(k, r.craft(), r.now()); let worst = 0; r.step(150, () => { worst = Math.max(worst, r.off()); });
      assert.ok(worst < 0.05, `${k}: ${worst}`);
      const e = projectOnGlobe(r.map.transform, r.craft().lonDeg, r.craft().latDeg, -R * 1000 * 0.999);
      assert.ok(e, `${k}: the Earth is still ahead of the camera`);
    }
    r.cam.go("craft", r.craft(), r.now()); r.step(120);
    assert.ok(r.off() < 0.05, "a second press on the lock changes nothing");
    r.cam.go("board", r.craft(), r.now()); r.step(150);
    const cam = r.map.transform.cameraPosition, h = (Math.hypot(cam[0], cam[1], cam[2]) - 1) * R;
    assert.ok(Math.abs(h - r.craft().altKm) < 0.1, `on board: camera ${h.toFixed(1)} km up`);
    assert.equal(r.last().showCraft, false);
    const off = r.bind(); const f0 = r.last().fovDeg;
    r.step(30, (i) => { if (i % 3 === 0) r.el.emit("wheel", { deltaY: -120, deltaMode: 0, ctrlKey: false }); }); r.step(90);
    assert.ok(r.last().fovDeg < f0 / 3, "the wheel is the lens");
    off();
    r.cam.go("craft", r.craft(), r.now()); r.step(150);
    assert.ok(r.off() < 0.05 && Math.abs(r.last().fovDeg - f0) < 0.01, "and back outside");
  }
});

test("letting go: same picture, the map's own limits and gestures back, nothing left behind", () => {
  const r = rig(DESK, CRAFTS["ISS, 420 km"]);
  const listeners = r.win.count + r.el.count;
  r.lock(); const off = r.bind(); r.step(120);
  assert.equal(r.map.dragPan.isEnabled(), false); assert.equal(r.el.style.touchAction, "none");
  r.cam.tiltBy(45); r.step(120);
  const c = r.craft(), a = projectOnGlobe(r.map.transform, c.lonDeg + 2, c.latDeg, 0)!;
  r.cam.release(r.now()); off(); r.step(1);
  assert.equal(r.last().released, true, "a view that meets the ground is handed over in one frame");
  const b = projectOnGlobe(r.map.transform, c.lonDeg + 2, c.latDeg, 0)!;
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1, `the ground did not jump: ${JSON.stringify([a, b])}`);
  assert.equal(r.map.transform.elevation, 0); assert.equal(r.map.clamped, true);
  assert.equal(r.map.dragPan.isEnabled(), true); assert.equal(r.win.count + r.el.count, listeners);
  assert.equal(r.map.transform.constrainOverride ?? null, null);
  const z = r.map.transform.zoom; r.step(30); assert.equal(r.map.transform.zoom, z, "the camera is nobody's after that");
  // looking past the Earth's edge from far up: glides back to a view the map can hold, never cut
  const s = rig(DESK, CRAFTS.geostationary); s.lock(); s.step(120); s.cam.tiltBy(60); s.step(200); s.cam.release(s.now());
  let prev = [...s.map.transform.cameraPosition], jump = 0;
  s.step(60, () => { const p = [...s.map.transform.cameraPosition]; jump = Math.max(jump, Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2])); prev = p; });
  assert.ok(jump < 0.4, `camera place jumped ${jump} Earth radii in one frame`); assert.equal(s.cam.active, false);
});

test("layers that load when the map settles hear about it once a second, not every frame", () => {
  const r = rig(DESK, CRAFTS["ISS, 420 km"]); r.lock(); r.step(601);
  assert.ok(r.fired.moveend >= 9 && r.fired.moveend <= 11, `${r.fired.moveend} settles in ten seconds`);
  assert.ok(r.fired.move >= 600);
});

// ── the page's side: one owner for the whole lock ───────────────────────────

function hostRig(size: { w: number; h: number }, first: (s: number) => Craft) {
  const r = rig(size, first);
  const modes: (string | null)[] = [], flights: string[] = []; let tapsOff = 0;
  const m = r.map;
  const easeTo = () => { flights.push("easeTo"); }, flyTo = () => { flights.push("flyTo"); };
  m.easeTo = easeTo; m.flyTo = flyTo;
  const never = m.jumpTo; let onJump: ((o: { center?: [number, number] }) => void) | null = null;
  const jumpTo = (o?: object) => { if (onJump) onJump(o as { center?: [number, number] }); else never(); };
  m.jumpTo = jumpTo;
  let panels: { left: number; top: number; right: number; bottom: number }[] = [];
  let at = first;
  const host = new CraftCameraHost(m as unknown as CameraMap, LngLat, {
    now: r.now, addFrame: (f) => r.loop.register(f, 1), onMode: (x) => modes.push(x), onTapOff: () => { tapsOff++; },
    layout: () => ({ map: { left: 0, top: 0, right: size.w, bottom: size.h }, panels }),
  });
  const craft = () => at((r.now() - 1000) / 1000);
  const run = (n: number) => { for (let i = 0; i < n; i++) { r.advance(); host.frame(craft(), r.now()); } };
  const off = () => { const c = craft(); const p = projectOnGlobe(m.transform, c.lonDeg, c.latDeg, c.altKm * 1000); return p ? Math.hypot(p.x - size.w / 2, p.y - size.h / 2) : Infinity; };
  const tap = (x: number, y: number, heldMs = 60) => { r.el.emit("pointerdown", touch(1, x, y)); r.skip(heldMs); r.win.emit("pointerup", touch(1, x, y)); };
  return { tap, tapsOff: () => tapsOff, r, m, host, modes, flights, craft, run, off, easeTo, flyTo, jumpTo, onJump: (f: typeof onJump) => { onJump = f; }, setPanels: (p: typeof panels) => { panels = p; }, setCraft: (f: typeof first) => { at = f; } };
}

test("the lock takes the gestures when it starts and gives everything back however it ends", () => {
  for (const how of ["release", "drop"] as const) {
    const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]);
    h.host.go("orbit", h.craft()); h.run(120);
    assert.ok(h.host.active && !h.m.dragPan.isEnabled() && h.off() < 1, "locked: one writer, craft in the middle");
    h.host[how](); h.run(60);
    assert.ok(!h.host.active, `${how}: over`);
    assert.equal(h.m.transform.elevation, 0); assert.equal(h.m.clamped, true);
    for (const g of ["scrollZoom", "dragPan", "dragRotate", "doubleClickZoom", "touchZoomRotate"]) assert.ok(h.m[g].isEnabled(), `${g} back on`);
    assert.ok(h.m.easeTo === h.easeTo && h.m.flyTo === h.flyTo, "the map's own flights are its own again");
    assert.deepEqual(h.modes, ["craft", null]);
  }
});

test("a tap off the satellite hands the ordinary map back; on it, twice, or held, it does not", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const at = (kind: "orbit" | "inspect" | "board") => { const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]); h.host.go("orbit", h.craft()); h.run(150); if (kind !== "orbit") { h.host.go(kind, h.craft()); h.run(150); } return h; };
    const wait = () => mock.timers.tick(DOUBLE_TAP_MS + 5);
    const mid = { x: PHONE.w / 2, y: PHONE.h / 2 };
    for (const kind of ["orbit", "inspect", "board"] as const) {
      const h = at(kind); const place = { ...h.m.transform.center };
      h.tap(60, 120);
      assert.ok(h.host.cam.mode, `${kind}: it could still be a double tap`);
      wait(); assert.equal(h.host.cam.mode, null, `${kind}: let go`); assert.equal(h.tapsOff(), 1);
      h.run(400); assert.ok(!h.host.active && h.m.dragPan.isEnabled() && h.m.transform.elevation === 0, `${kind}: the ordinary map again`);
      if (kind === "orbit") assert.ok(Math.abs(h.m.transform.center.lat - place.lat) < 25, "over the same part of the world");
    }
    const h = at("inspect");
    h.tap(mid.x + 20, mid.y - 20); wait(); assert.equal(h.host.cam.mode, "craft", "a tap on the craft keeps it");
    h.host.cam.panBy(90, 0); h.run(120); h.tap(60, 120); h.r.skip(100); h.tap(62, 121); wait(); h.run(90);
    assert.equal(h.host.cam.mode, "craft", "a double tap only centres it"); assert.ok(h.off() < 1);
    h.tap(60, 120, 900); wait(); assert.equal(h.host.cam.mode, "craft", "a long press is not a tap");
    h.r.el.emit("pointerdown", touch(1, 60, 300)); h.r.win.emit("pointermove", touch(1, 90, 330)); h.r.win.emit("pointerup", touch(1, 90, 330));
    wait(); assert.equal(h.host.cam.mode, "craft", "a drag is not a tap");
    // the same tap picked another satellite: the lock moves to that one
    h.tap(60, 120); h.host.go("craft", h.craft(), true); wait(); assert.equal(h.host.cam.mode, "craft", "the lock moved, it did not end");
    // the card was closed before the wait was over
    h.tap(60, 120); h.host.drop(); wait(); assert.equal(h.tapsOff(), 0);
  } finally { mock.timers.reset(); }
});

test("however close the view, there is somewhere to tap off the craft", () => {
  for (const size of [DESK, PHONE]) {
    const h = hostRig(size, CRAFTS["ISS, 420 km"]); h.host.go("inspect", h.craft()); h.host.cam.zoomBy(-9); h.run(240);
    assert.ok(h.host.cam.covers(0, 0, h.r.now()));
    assert.ok(!h.host.cam.covers(size.w / 2 - 20, 0, h.r.now()) && !h.host.cam.covers(0, size.h / 2 - 20, h.r.now()), `${size.w}px`);
  }
});

test("going somewhere else ends the lock; a bare tilt from elsewhere does not", () => {
  const h = hostRig(DESK, CRAFTS["GPS, 20,200 km"]);
  h.host.go("craft", h.craft()); h.run(90);
  h.m.easeTo({ pitch: 0, duration: 900 });
  assert.deepEqual(h.flights, [], "the terrain toggle's tilt must not fight the lock"); assert.ok(h.host.active);
  h.m.flyTo({ center: [10, 50], zoom: 8 });
  assert.deepEqual(h.flights, ["flyTo"], "a search hit flies"); assert.ok(!h.host.active, "and the lock let go first");
});

test("a jump while a closed card is still easing back leaves nothing of the craft's height behind", () => {
  // live, 2026-12-28: the station's 420 km stayed under a street-level view, and the map went for 1.6 million tiles
  for (const wait of [1, 6, 20, 45]) {
    const h = hostRig(DESK, CRAFTS["ISS, 420 km"]), m = h.m; let height = NaN;
    h.onJump((o) => { height = m.transform.elevation; if (o.center) { m.transform.setZoom(13.6); m.transform.setCenter(new LngLat(...o.center)); } });
    h.host.go("inspect", h.craft()); h.run(240); h.host.cam.tiltBy(40); h.run(120); h.host.leave(); h.run(wait);
    assert.ok(h.host.active && m.transform.elevation > 1000, `still on its way down after ${wait} frames: ${h.host.active} ${m.transform.elevation}`);
    m.jumpTo({ bearing: 10 }); assert.ok(h.host.active && Number.isNaN(height), "a jump that names no place never reaches the map, and ends nothing");
    m.jumpTo({ center: [21.43, 61.13], zoom: 13.6 });
    assert.equal(height, 0, `${wait} frames in: on the ground before it jumps`); assert.ok(!h.host.active);
    h.run(90);
    assert.ok(Math.abs(m.transform.center.lat - 61.13) < 1e-6 && m.transform.elevation === 0, "and nothing pulls the view back");
    assert.equal(m.jumpTo, h.jumpTo, "the map's own jump is its own again");
  }
});

test("3D ground on: the view goes past the horizon and under the craft with no frame from anywhere else", async () => {
  // live, 2026-12-29: the guard that keeps the camera out of the mountains took the craft for a place on the ground and
  // jumped the map to a flat view at sea level, eight times a second, for as long as the view looked past the horizon
  const breath = () => new Promise((r) => setTimeout(r, 1));
  for (const [name, at] of Object.entries(CRAFTS)) for (const size of [DESK, PHONE]) for (const kind of ["craft", "orbit", "inspect"] as const) {
    const h = hostRig(size, at), m = h.m as unknown as CameraMapLike & { transform: TestTransform; clamped: boolean };
    const on: Record<string, ((e: never) => void)[]> = {}; let jumps = 0;
    Object.assign(m, {
      terrain: { getElevationForLngLatZoom: () => 0 }, _elevateCameraIfInsideTerrain: () => ({}), isMoving: () => false, getTerrain: () => ({ source: "dem" }),
      on: (t: string, f: (e: never) => void) => { (on[t] ??= []).push(f); }, off() {},
    });
    Object.defineProperty(m, "_centerClampedToGround", { get: () => m.clamped });
    const fire = h.m.fire; h.m.fire = (t: string) => { fire(t); on[t]?.forEach((f) => f({} as never)); };
    m.jumpTo = () => { // MapLibre's own with terrain: the centre goes to the ground, then the guard, then "arrived"
      jumps++; const t = m.transform; t.setElevation(0);
      const l = m._elevateCameraIfInsideTerrain!(t as never); if (l.pitch != null) t.setPitch(l.pitch); if (l.zoom != null) t.setZoom(l.zoom);
      h.m.fire("moveend"); return m;
    };
    const off = installTerrainCamera(m, 0)!;
    h.host.go("craft", h.craft()); h.run(90); if (kind !== "craft") { h.host.go(kind, h.craft()); h.run(90); }
    let last = m.transform.pitch; const each = (178 - last) / 110;
    for (let i = 0; i < 130; i++) {
      if (i < 110) h.host.cam.tiltBy(each); h.run(1);
      on.data?.forEach((f) => f({ sourceId: "dem", tile: {} } as never)); if (i % 6 === 0) { h.m.fire("moveend"); await breath(); }
      const t = m.transform; // as it is drawn after everything else had its say
      assert.ok(t.elevation > 100_000 && Math.abs(t.pitch - last) < 4 && h.off() < 0.05, `${name}, ${size.w}px, ${kind}, step ${i}: tilt ${last.toFixed(1)} -> ${t.pitch.toFixed(1)}, height ${t.elevation}`);
      last = t.pitch;
    }
    assert.ok(last > 170 && jumps === 0, `straight up at the end (${last.toFixed(0)}), ${jumps} jumps`);
    off();
  }
});

test("taking hold keeps the distance, wherever on Earth: no small zoom out at 46 north or south", () => {
  for (const lat of [0, 46, -46, 70]) for (const zoom of [4.7, 5.6]) {
    const cam = new CraftCamera(), view = { widthPx: 1440, heightPx: 900, fovDeg: 36.87, minZoom: 0 }, craft = { lonDeg: 10, latDeg: lat, altKm: 420 };
    const vp = { heightPx: 900, fovDeg: 36.87 }, was = rangeKmForZoom(zoom, lat, vp as never);
    if (zoomForRangeKm(was, 0, vp as never) < 4.3) continue; // too far out to see the craft: it comes closer, on purpose
    cam.engage({ lng: 10, lat, zoom, bearing: 0, pitch: 45, elevM: 420_000 } as never, craft, "craft", view, 0);
    for (let t = 0; t < 3000; t += 16) cam.frame(craft, t);
    const f = cam.frame(craft, 3000)!, now = rangeKmForZoom(f.pose.zoom, f.pose.lat, vp as never);
    assert.ok(Math.abs(Math.log2(now / was)) < 0.05, `zoom ${zoom} at ${lat}: ${was.toFixed(0)} km became ${now.toFixed(0)}`);
  }
});

test("picking another satellite glides from this one, with no jump", () => {
  const h = hostRig(DESK, CRAFTS["ISS, 420 km"]);
  h.host.go("orbit", h.craft()); h.run(150);
  const before = { ...h.m.transform.center, e: h.m.transform.elevation };
  h.setCraft(CRAFTS["geostationary"]);
  h.host.go("craft", h.craft(), true); h.run(1);
  const c = h.m.transform.center;
  assert.ok(Math.abs(c.lng - before.lng) < 1.5 && Math.abs(c.lat - before.lat) < 1.5, "first frame is still where it was");
  h.run(240); assert.ok(h.off() < 1, `the new one is in the middle (${h.off()})`);
});

test("the craft sits in the middle of what a panel leaves free", () => {
  const h = hostRig(DESK, CRAFTS["ISS, 420 km"]);
  h.setPanels([{ left: 12, top: 60, right: 392, bottom: 800 }]);
  h.host.go("orbit", h.craft()); h.run(240);
  const c = h.craft(), p = projectOnGlobe(h.m.transform, c.lonDeg, c.latDeg, c.altKm * 1000)!;
  assert.ok(Math.abs(p.x - (392 + 1440) / 2) < 1, `x ${p.x}`);
});

test("a view an open card holds off the middle is taken as it stands, and given back in the middle", () => {
  const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]);
  const card = { left: 0, top: 480, right: 412, bottom: 915 };
  h.setPanels([card]);
  h.m.transform.setPadding({ left: 0, right: 0, top: 64, bottom: 435 });
  const c0 = h.m.transform.center, spot = () => projectOnGlobe(h.m.transform, c0.lng, c0.lat, 0)!;
  const was = spot();
  h.host.go("craft", h.craft()); h.run(1);
  assert.ok(Math.hypot(spot().x - was.x, spot().y - was.y) < 12, `the first frame moved the map ${Math.hypot(spot().x - was.x, spot().y - was.y).toFixed(1)} px`);
  h.run(240);
  const k = h.craft(), p = projectOnGlobe(h.m.transform, k.lonDeg, k.latDeg, k.altKm * 1000)!;
  assert.ok(Math.abs(p.y - 240) < 2, `above the card: ${p.y}`);
  h.host.release(); h.run(400);
  const q = h.m.transform.padding; assert.deepEqual([q.left, q.right, q.top, q.bottom], [0, 0, 0, 0]);
});

test("no position for a moment: the view stays in hand", () => {
  const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]);
  h.host.go("orbit", h.craft()); h.run(120);
  const z = h.m.transform.zoom; h.host.cam.zoomBy(-0.7);
  for (let i = 0; i < 60; i++) { h.r.advance(); h.host.frame(null, h.r.now()); }
  assert.ok(h.m.transform.zoom > z + 0.8, "zoom still answers");
});

test("a quick drag that arrives as one big move still turns the view", () => {
  const h = hostRig(DESK, CRAFTS["ISS, 420 km"]);
  h.host.go("orbit", h.craft()); h.run(150);
  const b = h.m.transform.bearing;
  h.r.el.emit("pointerdown", mouse(700, 200)); h.r.win.emit("pointermove", mouse(980, 200)); h.r.win.emit("pointerup", mouse(980, 200));
  h.run(60);
  const turned = Math.abs(((h.m.transform.bearing - b + 540) % 360) - 180);
  assert.ok(turned > 30, `turned ${turned.toFixed(1)} degrees`); assert.ok(h.off() < 1);
});

test("a glide across the pole still arrives with the compass bearing it left with", () => {
  const h = hostRig(DESK, () => ({ lonDeg: 150, latDeg: 40, altKm: 420 }));
  h.host.go("craft", h.craft()); h.run(240);
  assert.ok(Math.abs(((h.m.transform.bearing + 540) % 360) - 180) < 0.5, `bearing ${h.m.transform.bearing}`);
});

test("letting go of a high satellite stands back over the ground below it, still in view, inside the map's own limits", () => {
  for (const name of ["GPS, 20,200 km", "geostationary"]) for (const view of ["orbit", "board"] as const) {
    const h = hostRig(DESK, CRAFTS[name]);
    h.host.go(view, h.craft()); h.run(150);
    h.host.cam.tiltBy(60); h.run(90); // looking past the Earth
    h.host.leave();
    let last = [...h.m.transform.cameraPosition], worst = 0;
    for (let i = 0; i < 90; i++) { h.r.advance(); const c = h.m.transform.cameraPosition; worst = Math.max(worst, Math.hypot(c[0] - last[0], c[1] - last[1], c[2] - last[2])); last = [...c]; }
    assert.ok(!h.host.active, "it finished by itself");
    assert.ok(h.m.transform.pitch < 0.01 && h.m.transform.elevation === 0, `${name}: pitch ${h.m.transform.pitch}`);
    assert.ok(h.m.transform.zoom + Math.log2(1 / Math.cos((h.m.transform.center.lat * Math.PI) / 180)) >= 0, `zoom ${h.m.transform.zoom}`);
    const c = h.craft(), p = projectOnGlobe(h.m.transform, c.lonDeg, c.latDeg, c.altKm * 1000)!;
    assert.ok(p && Math.hypot(p.x - DESK.w / 2, p.y - DESK.h / 2) < 30 && !p.hidden, `${name}, ${view}: still on screen ${JSON.stringify(p)}`);
    assert.ok(worst < 0.6, `no cut: the camera moved at most ${worst.toFixed(2)} Earth radii in a frame`);
  }
});

test("a new pick keeps the Earth in the picture whatever tilt the last view had", () => {
  const h = hostRig(DESK, CRAFTS["GPS, 20,200 km"]);
  h.host.go("orbit", h.craft()); h.host.cam.tiltBy(80); h.run(150);
  h.setCraft(CRAFTS["geostationary"]); h.host.go("craft", h.craft(), true); h.run(200);
  assert.ok(h.m.transform.pitch <= 20.5, `pitch ${h.m.transform.pitch}`);
});

// ── smoothness ("very choppy", 2026-12-27) ──────────────────────────────────

/** turn the view at a steady speed with frames of the given lengths; returns degrees per ms, frame by frame */
function steadyTurn(frames: number[]) {
  const cam = new CraftCamera(), at = { lonDeg: 0, latDeg: 0, altKm: 420 }; let ms = 0;
  cam.engage({ lng: 0, lat: 0, elevM: 420_000, zoom: 5, bearing: 0, pitch: 0 }, at, "craft", { widthPx: 412, heightPx: 915, fovDeg: 36.87, minZoom: 0 }, 0);
  const speed: number[] = []; let prev = cam.frame(at, 0)!.pose.bearing, t = 0;
  for (const dt of frames) {
    ms += dt; t += dt; cam.rotateBy(0.05 * dt);
    const b = cam.frame(at, ms)!.pose.bearing;
    if (t > 1500) speed.push(((((b - prev) % 360) + 540) % 360 - 180) / dt);
    prev = b;
  }
  return speed;
}

test("a steady turn is drawn steady at 60, 90 and 120 frames a second", () => {
  for (const hz of [60, 90, 120]) {
    const v = steadyTurn(Array.from({ length: hz * 3 }, () => 1000 / hz)), lo = Math.min(...v), hi = Math.max(...v);
    assert.ok(hi / lo < 1.01, `${hz} Hz: speed varies ${lo.toFixed(4)} to ${hi.toFixed(4)} deg/ms`); // 4 ms steps: 1.5 at 120 Hz
  }
});

test("a slow machine shows fewer pictures of the same motion, not a slower one", () => {
  const go = (frames: number[]) => {
    const cam = new CraftCamera(), at = { lonDeg: 0, latDeg: 0, altKm: 420 };
    cam.engage({ lng: 0, lat: 0, elevM: 420_000, zoom: 5, bearing: 0, pitch: 0 }, at, "craft", { widthPx: 412, heightPx: 915, fovDeg: 36.87, minZoom: 0 }, 0);
    cam.rotateBy(90); cam.tiltBy(40); cam.zoomBy(0.5);
    let ms = 0, f = cam.frame(at, 0)!; for (const dt of frames) { ms += dt; f = cam.frame(at, ms)!; }
    return f.pose;
  };
  const fast = go(Array(50).fill(6)), uneven = go([90, 17, 60, 33, 100]), slow = go([75, 75, 75, 75]); // all 300 ms
  for (const p of [uneven, slow]) for (const k of ["bearing", "pitch", "zoom"] as const) assert.ok(Math.abs(p[k] - fast[k]) < 1e-6, `${k}: ${p[k]} against ${fast[k]}`);
});

test("under the finger the view follows closely; let go, it settles softly", () => {
  const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]);
  h.host.go("orbit", h.craft()); h.run(150);
  h.r.el.emit("pointerdown", touch(1, 100, 400));
  let x = 100; for (let i = 0; i < 30; i++) { x += 6; h.r.win.emit("pointermove", touch(1, x, 400)); h.run(1); }
  const lag = () => Math.abs(((h.host.cam.bearingTarget - h.m.transform.bearing) % 360 + 540) % 360 - 180);
  const perFrame = 6 * 0.35; assert.ok(lag() < perFrame * 4, `trails the finger by ${lag().toFixed(1)} degrees`);
  h.r.win.emit("pointerup", touch(1, x, 400)); h.run(3); assert.ok(lag() > 0.5, "the flick is still easing out"); h.run(90); assert.ok(lag() < 0.05);
});

test("one camera write rebuilds the map's matrices once, with terrain on or off, and MapLibre's idea of the camera stays the real one", () => {
  for (const terrain of [undefined, {}]) {
    const r = rig(DESK, CRAFTS["ISS, 420 km"]);
    const m = r.map as unknown as { terrain?: unknown; _requestedCameraState?: unknown }; m.terrain = terrain; m._requestedCameraState = terrain && {};
    r.lock(); r.step(100);
    const t = r.map.transform as unknown as { _calcMatrices(): void }; const own = t._calcMatrices; let n = 0;
    t._calcMatrices = function () { n++; own.call(this); };
    r.cam.rotateBy(40); r.cam.tiltBy(20); r.cam.zoomBy(0.3); r.step(20);
    assert.equal(n, 20, `${n} rebuilds in 20 frames`); assert.ok(r.off() < 0.05); assert.equal(m._requestedCameraState, undefined);
  }
});

test("the GPU read-back rests during a lock and comes back after it", () => {
  const h = hostRig(DESK, CRAFTS["ISS, 420 km"]), probe = { _measureWaitFrames: 6 };
  (h.m as unknown as CameraMap).style = { projection: { _verticalPerspectiveProjection: { _errorMeasurement: probe } } };
  h.host.go("orbit", h.craft()); h.run(60); assert.equal(probe._measureWaitFrames, Infinity);
  h.host.leave(); h.run(60); assert.equal(probe._measureWaitFrames, 6);
  h.host.go("orbit", h.craft()); h.run(5); h.host.drop(); assert.equal(probe._measureWaitFrames, 6);
});

// ── under the craft ─────────────────────────────────────────────────────────

const camKm = (t: TestTransform) => { const c = globeHalf(t)!._cameraPosition; return (Math.hypot(c[0], c[1], c[2]) - 1) * 6371.0088; };
for (const [name, at] of Object.entries(CRAFTS)) test(`a finger can take the camera right under it and back, any way round: ${name}`, () => {
  const r = rig(PHONE, at); r.lock(); const un = r.bind(); r.step(150);
  const drag = (n: number, dx: number, dy: number) => {
    r.el.emit("pointerdown", touch(1, 200, 500));
    r.step(n, (i) => { r.win.emit("pointermove", touch(1, 200 + i * dx, 500 + i * dy)); if (i) { assert.ok(r.off() < 0.05, `off centre by ${r.off()}`); assert.ok(camKm(r.map.transform) > 40, `camera at ${camKm(r.map.transform)} km`); assert.equal(r.where()!.hidden, false); } });
    r.step(6); r.win.emit("pointerup", touch(1, 200 + n * dx, 500 + n * dy)); r.step(40); // held a moment: no flick
  };
  r.cam.tiltBy(-r.cam.tiltTarget); r.step(120);
  const half = 180 / RIG_DRAG_TILT_DEG_PX / 129; // px a step: half a turn in one drag (a held drag leaves no flick)
  drag(130, 0, -half); // from straight above to straight below
  assert.ok(r.map.transform.pitch > 178, `looking up at it: ${r.map.transform.pitch}`);
  assert.ok(camKm(r.map.transform) < r.craft().altKm - 5, "the camera is below the craft");
  const size = r.last().sizeZoom;
  r.cam.zoomBy(-1); r.step(90);
  assert.ok(r.last().sizeZoom > size + 0.3 || r.last().sizeZoom >= 6.4, "zoom still brings it closer from below");
  drag(100, 4, 0); drag(130, 0, half);
  assert.ok(r.map.transform.pitch < 2, "and back over the top");
  un();
});

test("the swing under is one smooth movement: no step in the camera's path, even from far out", () => {
  const h = rig(DESK, CRAFTS["ISS, 420 km"]); h.lock(); h.step(150); h.cam.zoomBy(1.2); h.cam.tiltBy(-h.cam.tiltTarget); h.step(200);
  const path: number[] = [], range = () => { const c = h.map.transform.cameraPosition, k = h.craft(), u = frameAt(k.lonDeg, k.latDeg).up, r = 1 + k.altKm / 6371.0088; return Math.log(Math.hypot(c[0] - u[0] * r, c[1] - u[1] * r, c[2] - u[2] * r)); };
  h.step(900, () => { h.cam.tiltBy(0.2); path.push(range()); });
  const v = path.slice(1).map((p, i) => p - path[i]), a = v.slice(1).map((p, i) => Math.abs(p - v[i]));
  if (process.env.VT_SHOW) console.log("swing", Math.max(...v.map(Math.abs)), Math.max(...a));
  assert.ok(Math.max(...v.map(Math.abs)) < 0.03, "never more than 3% nearer or farther in a frame");
  assert.ok(Math.max(...a) < 0.002, `jerk ${Math.max(...a)}`);
});

// ── all the way round ───────────────────────────────────────────────────────

/** which way the screen stands in the world: its right, up and out axes, from the matrix the map draws with */
const stand = (t: TestTransform): Vec[] => {
  const m = globeHalf(t)!._globeViewProjMatrixNoCorrection, row = (r: number): Vec => { const v = [m[r], m[4 + r], m[8 + r]], l = Math.hypot(...v); return v.map((x) => x / l) as Vec; };
  return [row(0), row(1), row(3)];
};
/** the turn between two of them, degrees */
const turnBetween = (a: Vec[], b: Vec[]) => { let tr = 0; for (let i = 0; i < 3; i++) tr += a[i][0] * b[i][0] + a[i][1] * b[i][1] + a[i][2] * b[i][2]; return (Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180) / Math.PI; };

for (const [name, at] of Object.entries(CRAFTS)) for (const size of [DESK, PHONE]) for (const how of ["slow", "fast"] as const) for (const way of [1, -1]) {
  test(`the view turns all the way round, over the top and underneath, with no stop and no flip: ${name}, ${size.w}px, ${how}, ${way > 0 ? "up" : "down"}`, () => {
    const r = rig(size, at); r.lock(); r.step(150); r.cam.zoomBy(0.4); r.cam.rotateBy(37); r.step(120);
    const each = how === "slow" ? 0.4 : 7, n = Math.round((3 * 360) / each); // three whole turns
    r.cam.grip(true);
    let prev = stand(r.map.transform), most = 0, least = Infinity, seen = 0, low = Infinity;
    r.step(n, (i) => {
      if (i > 20) { const s = stand(r.map.transform), d = turnBetween(prev, s); most = Math.max(most, d); least = Math.min(least, d); prev = s; seen += d; } else prev = stand(r.map.transform);
      assert.ok(r.off() < 0.05, `off centre by ${r.off()} at step ${i}`); assert.equal(r.where()!.hidden, false);
      low = Math.min(low, camKm(r.map.transform));
      r.cam.tiltBy(each * way);
    });
    // the picture turns by what the hand asks, every frame: no stop at an end, no half turn on the way through it
    assert.ok(most < each + 0.15 && least > each - 0.15, `each frame ${least.toFixed(2)} to ${most.toFixed(2)} degrees, asked ${each}`);
    assert.ok(seen > 2.5 * 360 && low > 40, `${seen.toFixed(0)} degrees in all, lowest ${low.toFixed(0)} km`);
    r.cam.grip(false);
  });
}

test("upside down the picture still goes with the hand: sideways drags and twists, over the top and underneath", () => {
  // the sky behind the craft goes along with the finger, as it does the right way up
  for (const tilt of [30, 80, 120, 160, 200, 240, 300, -40]) {
    const r = rig(PHONE, CRAFTS["GPS, 20,200 km"]); r.lock(); const un = r.bind(); r.step(150); r.cam.tiltBy(tilt - r.cam.tiltTarget); r.step(200);
    const out = () => stand(r.map.transform)[2], far: Vec = out();
    r.el.emit("pointerdown", touch(1, 200, 400)); r.step(20, (i) => r.win.emit("pointermove", touch(1, 200 + i * 2, 400))); r.win.emit("pointerup", touch(1, 238, 400)); r.step(60);
    const b = stand(r.map.transform), x = far[0] * b[0][0] + far[1] * b[0][1] + far[2] * b[0][2];
    if (Math.abs(Math.sin((tilt * Math.PI) / 180)) > 0.3) assert.ok(x > 0.05, `tilt ${tilt}: dragged right, the background went ${x.toFixed(2)}`);
    // two fingers turn clockwise on the glass by 40 degrees
    const c = stand(r.map.transform), up = c[1];
    r.el.emit("pointerdown", touch(1, 150, 400)); r.el.emit("pointerdown", touch(2, 250, 400));
    r.step(41, (i) => { const g = (i * Math.PI) / 180; r.win.emit("pointermove", touch(1, 200 - 50 * Math.cos(g), 400 - 50 * Math.sin(g))); r.win.emit("pointermove", touch(2, 200 + 50 * Math.cos(g), 400 + 50 * Math.sin(g))); });
    r.win.emit("pointerup", touch(1, 0, 0)); r.win.emit("pointerup", touch(2, 0, 0)); r.step(60);
    const d = stand(r.map.transform), right = up[0] * d[0][0] + up[1] * d[0][1] + up[2] * d[0][2];
    if (Math.abs(Math.cos((tilt * Math.PI) / 180)) > 0.3) assert.ok(right > 0.05, `tilt ${tilt}: twisted clockwise, what was up went to the ${right > 0 ? "right" : "left"} (${right.toFixed(2)})`);
    un();
  }
});

test("a drag that runs past straight down stays the right way up, and sideways drags keep their direction (owner, 2026-12-29: \"it almost switches it up\")", () => {
  for (const [name, at] of Object.entries(CRAFTS)) for (const start of [0, 3, 40]) for (const how of ["slow", "flick"] as const) {
    const h = hostRig(PHONE, at), t = () => h.m.transform as TestTransform & { roll: number }; let y = 0;
    h.host.go("craft", h.craft()); h.run(150); h.host.cam.tiltBy(start - h.host.cam.tiltTarget); h.run(200);
    const drag = (dx: number, dy: number, n: number, rest = 8) => {
      let x = 200; y = 300; h.r.el.emit("pointerdown", touch(1, x, y)); h.run(1);
      for (let i = 0; i < n; i++) { x += dx; y += dy; h.r.win.emit("pointermove", touch(1, x, y)); h.run(1); }
      h.run(rest); h.r.win.emit("pointerup", touch(1, x, y)); h.run(120);
    };
    // the finger goes further than it takes to look straight down: by 80 px slowly, or by 350 in a swipe down the screen
    const px = start / RIG_DRAG_TILT_DEG_PX;
    if (how === "slow") drag(0, (px + 80) / 40, 40); else drag(0, (px + 350) / 14, 14, 0);
    assert.equal(Math.round(t().roll) % 360, 0, `${name} from ${start}, ${how}: on its head`);
    assert.ok(t().pitch < 1, `straight down: ${t().pitch}`);
    const b0 = h.host.cam.bearingTarget; drag(4, 0, 30); // a finger to the right
    const turned = ((h.host.cam.bearingTarget - b0 + 540) % 360) - 180;
    assert.ok(turned < -20, `sideways it turns as everywhere else: ${turned}`);
  }
});

test("pushing on takes the view over the top in the same drag, and a little over is not left on its head", () => {
  const h = hostRig(PHONE, CRAFTS["ISS, 420 km"]), t = () => h.m.transform as TestTransform & { roll: number };
  h.host.go("craft", h.craft()); h.run(150); h.host.cam.tiltBy(-h.host.cam.tiltTarget); h.run(200);
  const past = PAST_STOP_DEG / RIG_DRAG_TILT_DEG_PX, drag = (px: number) => { h.r.el.emit("pointerdown", touch(1, 200, 100)); for (let i = 1; i <= 60; i++) { h.r.win.emit("pointermove", touch(1, 200, 100 + (px * i) / 60)); h.run(1); } h.run(8); h.r.win.emit("pointerup", touch(1, 200, 100 + px)); h.run(150); };
  drag(past + 200); assert.ok(Math.abs(t().roll) === 180 && t().pitch > 30, `over: roll ${t().roll}, tilt ${t().pitch}`);
  drag(-400); assert.ok(Math.round(t().roll) === 0 && t().pitch > 30, "back the right way up with nothing in the way");
  h.host.cam.tiltBy(-h.host.cam.tiltTarget); h.run(150);
  drag(past + 30); assert.ok(Math.round(t().roll) === 0 && t().pitch < 0.1, `7 degrees over, then let go: ${t().roll}, ${t().pitch}`);
  // and two short drags are not one long one
  drag(100); drag(100); assert.equal(Math.round(t().roll), 0);
  // looking straight up from underneath it is the same
  h.host.cam.tiltBy(180 - h.host.cam.tiltTarget); h.run(200); drag(-100); assert.ok(Math.round(t().roll) === 0 && t().pitch > 179);
  // a held button: it stops, and goes on when it is held on
  h.host.cam.tiltBy(10 - h.host.cam.tiltTarget); h.run(200);
  for (let i = 0; i < 40; i++) { h.host.cam.tiltTo(-RIG_TILT_DEG_S / 60); h.run(1); } h.run(120); assert.ok(Math.round(t().roll) === 0 && t().pitch < 0.1);
  for (let i = 0; i < 100; i++) { h.host.cam.tiltTo(-RIG_TILT_DEG_S / 60); h.run(1); } h.run(120); assert.equal(Math.abs(Math.round(t().roll)), 180);
});

test("from any view, right way up or not: Orbit, Onboard, another craft and letting go all leave without a jump, upright", () => {
  for (const tilt of [-170, -90, -30, 100, 185, 260, 330, 700]) for (const how of ["orbit", "board", "other", "release", "close"] as const) for (const name of ["ISS, 420 km", "GPS, 20,200 km"] as const) {
    const h = hostRig(DESK, CRAFTS[name]), cam = h.host.cam, t = () => h.m.transform as TestTransform & { roll: number };
    h.host.go("craft", h.craft()); h.run(120); cam.tiltBy(tilt - cam.tiltTarget); h.run(240);
    let prev = stand(t()), most = 0;
    const watch = (n: number) => { for (let i = 0; i < n; i++) { h.run(1); const s = stand(t()); most = Math.max(most, turnBetween(prev, s)); prev = s; } };
    if (how === "orbit") h.host.go("orbit", h.craft());
    else if (how === "board") h.host.go("board", h.craft());
    else if (how === "other") { h.setCraft(orbit(560, 53, 24)); h.host.go("craft", h.craft(), true); }
    else if (how === "release") h.host.release(); else h.host.leave();
    watch(300);
    assert.ok(most < 18, `${how} from ${tilt}, ${name}: ${most.toFixed(1)} degrees in one frame`);
    assert.equal(Math.round(t().roll) % 360, 0, `${how} from ${tilt}: upright (roll ${t().roll})`);
    if (how === "release" || how === "close") { assert.ok(!h.host.active && t().elevation === 0 && t().pitch <= 84, "the ordinary map"); }
    if (how === "board") { h.host.go("craft", h.craft()); watch(200); assert.ok(most < 18 && Math.round(t().roll) % 360 === 0, `back from on board: ${most.toFixed(1)}`); }
  }
});

test("the compass shows where the view faces, upside down too, and a turn to north ends there", () => {
  for (const tilt of [40, 200, -40]) {
    const h = hostRig(DESK, CRAFTS["ISS, 420 km"]); h.host.go("orbit", h.craft()); h.run(120); h.host.cam.tiltBy(tilt - h.host.cam.tiltTarget); h.host.cam.rotateBy(70); h.run(200);
    const diff = (a: number, b: number) => Math.abs((((a - b) % 360) + 540) % 360 - 180);
    assert.ok(diff(h.host.cam.bearingTarget, h.m.transform.bearing) < 0.5);
    h.host.cam.faceBearing(0); h.run(200); assert.ok(diff(h.m.transform.bearing, 0) < 0.5, `tilt ${tilt}: ${h.m.transform.bearing}`);
  }
});

test("the ordinary map keeps its tilt limit; letting go from below swings back up first", () => {
  const r = rig(DESK, CRAFTS["ISS, 420 km"]); r.lock(); r.step(150);
  r.cam.tiltBy(180 - r.cam.tiltTarget); r.step(150); assert.ok(r.map.transform.pitch > 170);
  r.cam.go("orbit", r.craft(), r.now()); r.step(200);
  assert.ok(r.map.transform.pitch <= 84.01, "Orbit comes back up from below by itself");
  r.cam.go("craft", r.craft(), r.now()); r.cam.tiltBy(180 - r.cam.tiltTarget); r.step(200); assert.ok(r.map.transform.pitch > 170);
  r.cam.release(r.now());
  const height = () => Math.log(camKm(r.map.transform));
  let prev = height(), most = 0, n = 0;
  while (r.cam.active && n++ < 300) { r.step(); const h = height(); most = Math.max(most, Math.abs(h - prev)); prev = h; assert.ok(camKm(r.map.transform) > 40); }
  if (process.env.VT_SHOW) console.log("swing back", n, most);
  assert.ok(n < 200 && most < 0.4, `the height changes by ${most} (log) in one frame at most`);
  assert.ok(r.map.transform.pitch <= 84); assert.equal((r.map.transform as unknown as { maxPitch: number }).maxPitch, 84);
});

test("dropping the lock from below ends it on the spot, on a view the ordinary map can hold", () => {
  const r = rig(DESK, CRAFTS["ISS, 420 km"]); r.lock(); r.step(150); r.cam.tiltBy(180 - r.cam.tiltTarget); r.step(150);
  r.cam.releaseNow(r.now()); r.step(); assert.equal(r.cam.active, false); assert.ok(r.map.transform.pitch <= 84);
});

test("on board the view goes from the ground up to the stars", () => {
  const r = rig(DESK, CRAFTS["ISS, 420 km"]); r.lock(); r.step(120); r.cam.go("board", r.craft(), r.now()); r.step(150);
  r.cam.tiltBy(180); r.step(150);
  const c = r.craft(), look = r.map.transform.cameraPosition;
  assert.ok(Math.abs((Math.hypot(...look) - 1) * 6371.0088 - c.altKm) < 1, "still at the craft"); assert.ok(r.map.transform.pitch > 170);
});

test("the model shows its top from above, its side from the side and its underside from below", () => {
  const at = { lonDeg: 30, latDeg: 40 };
  const rot = (bearing: number, pitch: number) => modelRotation({ lng: 30, lat: 40, bearing, pitch }, at, 90);
  const near = (a: number[], b: number[]) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-6, `${a} vs ${b}`));
  const y = (m: Float32Array) => [m[3], m[4], m[5]], z = (m: Float32Array) => [m[6], m[7], m[8]];
  near(y(rot(0, 0)), [0, 0, 1]); near(z(rot(0, 0)), [1, 0, 0]);     // from above, north up: flying east = to the right
  near(y(rot(0, 90)), [0, 1, 0]); near(y(rot(0, 180)), [0, 0, -1]); // level, then from below
  near(z(rot(90, 90)), [0, 0, -1]);                                 // following it: it flies away from us
  const m = rot(37, 120), det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[3] * (m[1] * m[8] - m[2] * m[7]) + m[6] * (m[1] * m[5] - m[2] * m[4]);
  assert.ok(Math.abs(det - 1) < 1e-6, "a turn, not a mirror");
  const over = modelRotation({ lng: 30, lat: 40, bearing: 217, pitch: 120, roll: 180 }, at, 90), before = rot(37, 120); // the same tilt on the far side of straight up
  for (const e of [0, 180]) { // at either end the two ways to say it are one picture
    near([...modelRotation({ lng: 30, lat: 40, bearing: 217, pitch: e, roll: 180 }, at, 90)], [...rot(37, e)]);
  }
  assert.ok(over.some((v, i) => Math.abs(v - before[i]) > 0.1));
});

// Seen live 2026-12-28: a lock taken from a tilted map fell to the ground for two frames (map zoom 4.8, 17, 7.6, 4.7),
// and the ground lock stayed there: blue sea racing by from a hundred metres up.
for (const tilt of [55, 70, 83.5]) for (const zoom of [2.5, 4.76, 7]) for (const name of ["low and fast, 190 km", "ISS, 420 km", "geostationary"] as const) {
  test(`a lock from a map tilted ${tilt} at zoom ${zoom} never drops toward the ground: ${name}`, () => {
    const r = rig(DESK, CRAFTS[name]), c = r.craft(), tr = r.map.transform;
    tr.setCenter(new LngLat(c.lonDeg - 6, c.latDeg + 4)); tr.setZoom(zoom); tr.setPitch(tilt);
    const z0 = tr.zoom, height = () => camKm(r.map.transform), h0 = height();
    r.lock(); r.step();
    assert.ok(Math.abs(r.map.transform.zoom - z0) < 0.1, `the first frame is the map as it was: zoom ${z0.toFixed(2)} -> ${r.map.transform.zoom.toFixed(2)}`);
    let low = height(), worst = 0, prev = Math.log(low);
    r.step(150, () => { const h = height(); low = Math.min(low, h); worst = Math.max(worst, prev - Math.log(h)); prev = Math.log(h); });
    assert.ok(low > Math.min(h0, 80) * 0.9, `never lower than it started: ${low.toFixed(1)} km, from ${h0.toFixed(1)}`);
    assert.ok(worst < 0.1, `no fall: ${worst.toFixed(2)} (log of the height) in one frame at most`);
    assert.ok(r.off() < 0.5, "and it ends on the craft");
  });
}
