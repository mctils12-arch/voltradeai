// Run: npx tsx --test client/src/lib/centreHold.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { OFF_CENTER_PX, RELEASE_DRAG_PX, attachCentreHold, groundCamera, holdCenter, isPanPress, zoomAboutCenter, type HoldTarget } from "./centreHold.ts";
import { stampClickedPoint } from "./mapInteractions.ts";

type Fn = (e: Record<string, unknown>) => void;
/** a map of 10 px per degree with real listeners, driven by hand */
function rig(over: { riding?: boolean; locked?: boolean } = {}) {
  const on: Record<string, Fn[]> = {};
  const add = (t: string, f: Fn) => { (on[t] ??= []).push(f); };
  const drop = (t: string, f: Fn) => { on[t] = (on[t] ?? []).filter((x) => x !== f); };
  const g = globalThis as { window?: unknown };
  g.window = { addEventListener: add, removeEventListener: drop };
  const cam = { lng: 0, lat: 0 };
  let easing = false;
  let target: HoldTarget | null = { lng: 0, lat: 0 };
  let released = 0;
  const map = {
    getCanvasContainer: () => ({ addEventListener: add, removeEventListener: drop }) as unknown as HTMLElement,
    getCenter: () => ({ ...cam }),
    project: ([x, y]: [number, number]) => ({ x: x * 10, y: -y * 10 }),
    isEasing: () => easing,
    on: (t: string, f: () => void) => add(t, f), off: (t: string, f: () => void) => drop(t, f),
    transformCameraUpdate: null as ((tr: unknown) => object) | null,
  };
  const hold = attachCentreHold(map, {
    target: () => target, riding: () => !!over.riding, locked: () => !!over.locked, release: () => { released++; target = null; },
  });
  const fire = (t: string, e: Record<string, unknown> = {}) => (on[t] ?? []).slice().forEach((f) => f(e));
  const touch = (type: string, id: number, x: number, y: number) => fire(type, { pointerId: id, pointerType: "touch", isPrimary: id === 1, button: 0, clientX: x, clientY: y });
  return {
    map, hold, cam, fire, touch,
    set target(t: HoldTarget | null) { target = t; }, get released() { return released; }, set easing(v: boolean) { easing = v; },
    left: () => Object.values(on).reduce((n, a) => n + a.length, 0),
  };
}

test("the first real drag lets go; an unsteady click does not", () => {
  const r = rig();
  r.touch("pointerdown", 1, 100, 100);
  r.touch("pointermove", 1, 100 + RELEASE_DRAG_PX, 100);
  assert.equal(r.released, 0);
  r.touch("pointermove", 1, 101 + RELEASE_DRAG_PX, 100);
  assert.equal(r.released, 1);
});

test("Follow is a lock: a drag does not end it here", () => {
  const r = rig({ locked: true, riding: true });
  r.touch("pointerdown", 1, 100, 100);
  r.touch("pointermove", 1, 300, 100);
  assert.equal(r.released, 0);
  assert.equal(r.hold.busy(), false, "and the camera rig keeps the camera under one finger");
  r.touch("pointerdown", 2, 200, 100);
  assert.equal(r.hold.busy(), false, "under two as well: it reads them itself, or the plane is lost for the length of a pinch");
});

test("a centered plane: one finger may be a drag, so the rig waits; two are a pinch the rig reads", () => {
  const r = rig({ riding: true });
  r.touch("pointerdown", 1, 100, 100);
  assert.equal(r.hold.busy(), true);
  r.touch("pointerdown", 2, 200, 100);
  assert.equal(r.hold.busy(), false);
  assert.equal(r.map.transformCameraUpdate, null, "one writer");
  r.touch("pointermove", 1, 40, 160); r.touch("pointermove", 2, 260, 160);
  assert.equal(r.released, 0);
});

test("a pinch keeps the object in the center although it also pans, and the hook goes when it ends", () => {
  const r = rig();
  r.touch("pointerdown", 1, 100, 100);
  r.touch("pointerdown", 2, 200, 100);
  assert.ok(r.map.transformCameraUpdate, "set for the gesture");
  r.cam.lng = 2; // the pinch's pan
  assert.deepEqual(r.map.transformCameraUpdate!({}), { center: { lng: 0, lat: 0 } });
  r.touch("pointermove", 1, 40, 160); r.touch("pointermove", 2, 260, 160);
  assert.equal(r.released, 0, "two fingers never let go");
  r.touch("pointerup", 1, 0, 0); r.touch("pointerup", 2, 0, 0);
  r.fire("moveend");
  assert.equal(r.map.transformCameraUpdate, null);
});

test("the wheel holds a still object; for a plane the rig zooms, so nothing is hooked", () => {
  const spot = rig();
  spot.fire("wheel");
  assert.ok(spot.map.transformCameraUpdate);
  const plane = rig({ riding: true });
  plane.fire("wheel");
  assert.equal(plane.map.transformCameraUpdate, null);
  const none = rig();
  none.target = null;
  none.fire("wheel");
  assert.equal(none.map.transformCameraUpdate, null, "with nothing held the wheel is MapLibre's");
});

test("anything else that takes the camera away lets go; coming to rest near the center does not", () => {
  const near = rig();
  near.cam.lng = (OFF_CENTER_PX - 1) / 10;
  near.fire("moveend");
  assert.equal(near.released, 0);
  near.cam.lng = (OFF_CENTER_PX + 5) / 10;
  near.fire("moveend");
  assert.equal(near.released, 1);
  const riding = rig({ riding: true });
  riding.cam.lng = 90;
  riding.fire("moveend");
  assert.equal(riding.released, 0, "the rig's own frames are always a little behind the plane");
  riding.easing = true;
  assert.equal(riding.hold.busy(), true, "a flight elsewhere has the camera");
  riding.easing = false;
  riding.fire("moveend");
  assert.equal(riding.released, 1);
});

test("a double-click somewhere else goes there", () => {
  const r = rig();
  r.fire("dblclick");
  assert.equal(r.released, 1);
});

test("a finger the browser forgot to lift does not turn the next drag into a pinch", () => {
  const r = rig();
  r.touch("pointerdown", 1, 0, 0); r.touch("pointerdown", 2, 50, 0); r.touch("pointerup", 1, 0, 0); // 2 is never lifted
  r.touch("pointerdown", 1, 0, 0);
  r.touch("pointermove", 1, 60, 0);
  assert.equal(r.released, 1);
});

test("detach leaves no listener and no hook", () => {
  const r = rig();
  r.fire("wheel");
  r.hold.detach();
  assert.equal(r.left(), 0);
  assert.equal(r.map.transformCameraUpdate, null);
});

test("isPanPress: a finger or the plain left button; not a rotate, not a second finger", () => {
  const e = { pointerType: "mouse", button: 0, ctrlKey: false, metaKey: false, shiftKey: false };
  assert.equal(isPanPress(e, 1), true);
  assert.equal(isPanPress({ ...e, button: 2 }, 1), false);
  assert.equal(isPanPress({ ...e, ctrlKey: true }, 1), false);
  assert.equal(isPanPress({ ...e, pointerType: "touch" }, 1), true);
  assert.equal(isPanPress({ ...e, pointerType: "touch" }, 2), false);
});

test("holdCenter: exact once near; part of the way, and the short way round, while far", () => {
  assert.deepEqual(holdCenter({ lng: 0, lat: 0 }, { lng: 1, lat: 2 }, 10), { lng: 1, lat: 2 });
  assert.deepEqual(holdCenter({ lng: 179, lat: 0 }, { lng: -179, lat: 4 }, 500), { lng: 179.5, lat: 1 });
});

test("zoomAboutCenter: switches the two handlers over and leaves one that is off alone", () => {
  const log: string[] = [];
  const h = (name: string, enabled: boolean) => ({ isEnabled: () => enabled, disable: () => { log.push(`${name} off`); }, enable: (o?: { around: "center" }) => { log.push(`${name} ${o?.around ?? "pointer"}`); } });
  zoomAboutCenter({ scrollZoom: h("wheel", true), touchZoomRotate: h("pinch", false) }, true);
  assert.deepEqual(log, ["wheel off", "wheel center"], "enable() alone keeps the old setting");
});

test("groundCamera: the picture is re-described from the ground, except while MapLibre is doing so itself", () => {
  let n = 0, clamp = false;
  const m = { transform: { recalculateZoomAndCenter: () => { n++; } }, setCenterClampedToGround: (v: boolean) => { clamp = v; } };
  groundCamera(m);
  assert.deepEqual([n, clamp], [1, true]);
  groundCamera({ ...m, terrain: {}, _elevationFreeze: true });
  assert.equal(n, 1);
});

test("stampClickedPoint: a point feature leaves its own place on the click; the first one wins; lines leave none", () => {
  const oe: { __vtFeatPoint?: [number, number] } = {};
  stampClickedPoint(oe, { geometry: { type: "LineString", coordinates: [[0, 0], [1, 1]] } });
  assert.equal(oe.__vtFeatPoint, undefined);
  stampClickedPoint(oe, { geometry: { type: "Point", coordinates: [5, 6] } });
  stampClickedPoint(oe, { geometry: { type: "Point", coordinates: [7, 8] } });
  assert.deepEqual(oe.__vtFeatPoint, [5, 6]);
});

test("the page: a click centers and never locks; only the Follow button locks", () => {
  const src = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  // one exception: Back to live gives back the Follow he had pressed himself before he picked a past flight
  const own = /if \(as\?\.follow\) \{ flightFollowRef\.current = true; setFlightFollow\(true\); \}/;
  assert.match(src, own);
  assert.doesNotMatch(src.replace(own, ""), /setFlightFollow\(true\)/, "nothing turns Follow on by itself");
  assert.match(src, /setCentred\(\{ plane: true \}\); \/\/ centered and riding along/);
  assert.match(src, /dragScheme=\{flightFollow && /, "the left button pans unless Follow is on");
  const nav = readFileSync(new URL("../components/MapNavCluster.tsx", import.meta.url), "utf8");
  assert.match(nav, /if \(write\) try \{/, "a rig with nothing to change does not end a gesture with a jumpTo");
});
