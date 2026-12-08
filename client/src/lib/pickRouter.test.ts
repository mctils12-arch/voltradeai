// pickRouter — the one click arbiter (2026-12-08).
// Run: npx tsx --test client/src/lib/pickRouter.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  PICK, RANK, GROUND_DEPTH, arbitrate, screenDistance, distToSegment, bisectHitDistance,
  PickRouter, getPickRouter, isTouchEvent, type PickCandidate, type RoutableMap, type XY,
} from "./pickRouter.ts";
import { attachLayerInteractions } from "./mapInteractions.ts";

// A fake map whose "camera" is identity: lng→x px, lat→y px. queryRenderedFeatures
// honours the query box the way MapLibre does (a feature is returned when any
// part of it touches the box), so the EXACT-PIXEL legacy test can be compared.
function fakeMap(features: any[]) {
  const listeners: Array<(e: any) => void> = [];
  const layerOn: Array<[string, string, Function]> = [];
  const layerOff: Array<[string, string, Function]> = [];
  const touches = (f: any, x0: number, y0: number, x1: number, y1: number) => {
    const pts: number[][] =
      f.geometry.type === "Point" ? [f.geometry.coordinates]
      : f.geometry.type === "LineString" ? f.geometry.coordinates
      : f.geometry.coordinates.flat();
    // conservative: any segment passes within the box
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[i + 1] ?? pts[i];
      for (let t = 0; t <= 1; t += 0.01) {
        const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) return true;
      }
    }
    return false;
  };
  const map: RoutableMap & any = {
    on(type: string, a: any, b?: any) {
      if (typeof a === "function") listeners.push(a);
      else layerOn.push([type, a, b]);
    },
    off(type: string, a: any, b?: any) {
      if (typeof a === "function") { const i = listeners.indexOf(a); if (i >= 0) listeners.splice(i, 1); }
      else layerOff.push([type, a, b]);
    },
    getCanvas: () => ({ style: { cursor: "" } }),
    getLayer: (id: string) => features.some((f) => f.layer.id === id) || id.startsWith("empty"),
    project: ([lng, lat]: [number, number]) => ({ x: lng, y: lat }),
    queryRenderedFeatures(geom: any, opts?: any) {
      const [x0, y0, x1, y1] = Array.isArray(geom[0])
        ? [geom[0][0], geom[0][1], geom[1][0], geom[1][1]]
        : [geom.x, geom.y, geom.x, geom.y];
      return features.filter((f) => (!opts?.layers || opts.layers.includes(f.layer.id)) && touches(f, x0, y0, x1, y1));
    },
  };
  const click = (x: number, y: number, oe: any = {}) => {
    const e = { point: { x, y }, lngLat: { lng: x, lat: y }, originalEvent: oe };
    listeners.forEach((h) => h(e));
    return e;
  };
  return { map, click, listeners, layerOn, layerOff };
}

const cable = {
  layer: { id: "cables", type: "line" },
  geometry: { type: "LineString", coordinates: [[0, 100], [400, 100]] },
  properties: { name: "MAREA" },
};

test("Screenshot_157: a click 3 px off a cable opens the CABLE, not the Starlink coverage fallback", () => {
  const { map, click } = fakeMap([cable]);
  // the legacy exact-pixel test misses it — this is the bug
  assert.equal(map.queryRenderedFeatures({ x: 200, y: 103 }).length, 0, "exact pixel misses a 1px line 3px away");
  const r = new PickRouter(map);
  let cableClicks = 0, coverage = 0;
  r.registerLayers(["cables"], (e) => { cableClicks++; assert.equal(e.features[0].properties.name, "MAREA"); });
  r.registerFallback("starlink-coverage", () => { coverage++; return true; });
  const e = click(200, 103);
  assert.equal(cableClicks, 1, "the cable handler ran");
  assert.equal(coverage, 0, "coverage fallback did NOT run");
  assert.equal(e.originalEvent.__vtFeatClaim, true, "router stamps the feature claim");
});

test("empty ground (nothing within tolerance) runs the fallback, and only the fallback", () => {
  const { map, click } = fakeMap([cable]);
  const r = new PickRouter(map);
  let cableClicks = 0, coverage = 0;
  r.registerLayers(["cables"], () => { cableClicks++; });
  r.registerFallback("starlink-coverage", () => { coverage++; return true; });
  click(200, 100 + PICK.MOUSE_TOL_PX + 3);
  assert.equal(cableClicks, 0);
  assert.equal(coverage, 1);
});

test("touch gets the wider tolerance", () => {
  const { map, click } = fakeMap([cable]);
  const r = new PickRouter(map);
  let hits = 0;
  r.registerLayers(["cables"], () => { hits++; });
  click(200, 112, { pointerType: "mouse" });
  assert.equal(hits, 0, "12 px is outside the mouse box");
  click(200, 112, { pointerType: "touch" });
  assert.equal(hits, 1, "12 px is inside the touch box");
  assert.equal(isTouchEvent({ originalEvent: { type: "touchend" } }), true);
});

// A satellite 550 km up over ground point (200,100). Its DRAWN screen position
// depends on the camera: straight down it sits on its ground point; from a
// side view it is lifted up the screen by its altitude. The picker projects
// it the way its shader would — that is the whole contract.
function satPicker(view: "top" | "side", fired: string[]) {
  const ground: XY = { x: 200, y: 160 };
  const altPx = 60; // apparent lift in the side view
  const drawn = (): XY => (view === "top" ? ground : { x: ground.x, y: ground.y - altPx });
  const hitWithin = (p: XY, tol: number) => Math.hypot(p.x - drawn().x, p.y - drawn().y) <= tol;
  return ({ point, tolPx }: any): PickCandidate | null => {
    if (!hitWithin(point, tolPx)) return null;
    return {
      source: "sat", depth: 1, rank: RANK.elevated, claim: "feat",
      distPx: bisectHitDistance((t) => hitWithin(point, t), tolPx)!,
      activate: () => fired.push("sat"),
    };
  };
}

test("SAME screen spot, different view: side view picks the satellite drawn over the cable; top-down picks the cable", () => {
  for (const [view, want] of [["side", "sat"], ["top", "cable"]] as const) {
    const fired: string[] = [];
    const { map, click } = fakeMap([cable]);
    const r = new PickRouter(map);
    r.registerLayers(["cables"], () => fired.push("cable"));
    r.registerPicker("sat", satPicker(view, fired));
    click(200, 101); // on the cable; in side view the sat is drawn right here
    assert.deepEqual(fired, [want], `${view} view → ${want}`);
  }
});

test("top-down: clicking the satellite's own drawn spot picks it (it is not where the side view drew it)", () => {
  const fired: string[] = [];
  const { map, click } = fakeMap([cable]);
  const r = new PickRouter(map);
  r.registerLayers(["cables"], () => fired.push("cable"));
  r.registerPicker("sat", satPicker("top", fired));
  click(200, 160);
  assert.deepEqual(fired, ["sat"]);
});

test("near-miss: a satellite 10 px away never steals a click 2 px from a cable", () => {
  const fired: string[] = [];
  const { map, click } = fakeMap([cable]);
  const r = new PickRouter(map);
  r.registerLayers(["cables"], () => fired.push("cable"));
  r.registerPicker("sat", ({ point }) => ({
    source: "sat", distPx: 10, depth: 1, rank: RANK.elevated, claim: "feat",
    activate: () => fired.push("sat"),
  }));
  // picker claims 10px but the mouse tolerance is 8: arbitration still ranks by distance
  click(200, 102);
  assert.deepEqual(fired, ["cable"]);
});

test("arbitrate: under the cursor, drawn-in-front wins; ground ties go point > line > area; otherwise nearest", () => {
  const c = (source: string, distPx: number, depth: number, rank: number): PickCandidate =>
    ({ source, distPx, depth, rank, claim: "feat", activate: () => {} });
  assert.equal(arbitrate([c("cable", 1, GROUND_DEPTH, RANK.line), c("sat", 3, 1, RANK.elevated)])!.source, "sat");
  assert.equal(arbitrate([c("area", 0, GROUND_DEPTH, RANK.fill), c("cable", 2, GROUND_DEPTH, RANK.line), c("port", 3, GROUND_DEPTH, RANK.point)])!.source, "port");
  assert.equal(arbitrate([c("sat", 7, 1, RANK.elevated), c("cable", 5, GROUND_DEPTH, RANK.line)])!.source, "cable");
  assert.equal(arbitrate([]), null);
  assert.equal(arbitrate([c("x", Infinity, 1, 1)]), null, "unprojectable never wins");
});

test("only ONE handler runs per click even with several layers in range", () => {
  const port = { layer: { id: "ports", type: "symbol" }, geometry: { type: "Point", coordinates: [205, 100] }, properties: {} };
  const area = { layer: { id: "zones", type: "fill" }, geometry: { type: "Polygon", coordinates: [[[150, 50], [250, 50], [250, 150], [150, 150], [150, 50]]] }, properties: {} };
  const fired: string[] = [];
  const { map, click } = fakeMap([cable, port, area]);
  const r = new PickRouter(map);
  r.registerLayers(["cables"], () => fired.push("cable"));
  r.registerLayers(["ports"], () => fired.push("port"));
  r.registerLayers(["zones"], () => fired.push("zone"));
  click(203, 101);
  assert.deepEqual(fired, ["port"]);
});

test("screenDistance geometry: segment, inside polygon = 0, hole excluded, point icon radius", () => {
  const id = (lng: number, lat: number) => ({ x: lng, y: lat });
  assert.equal(distToSegment({ x: 5, y: 3 }, { x: 0, y: 0 }, { x: 10, y: 0 }), 3);
  assert.equal(screenDistance(cable.geometry, { x: 50, y: 104 }, id), 4);
  const poly = { type: "Polygon", coordinates: [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], [[40, 40], [60, 40], [60, 60], [40, 60], [40, 40]]] };
  assert.equal(screenDistance(poly, { x: 20, y: 20 }, id), 0);
  assert.equal(screenDistance(poly, { x: 50, y: 50 }, id), 10, "inside the hole: distance to the hole edge");
  assert.equal(screenDistance({ type: "Point", coordinates: [0, 0] }, { x: 10, y: 0 }, id), 10 - PICK.POINT_RADIUS_PX);
  assert.equal(screenDistance({ type: "LineString", coordinates: [[0, 0], [1, 1]] }, { x: 0, y: 0 }, () => null), Infinity);
});

test("bisectHitDistance recovers a picker's true screen distance without re-projecting", () => {
  const trueD = 6.3;
  const d = bisectHitDistance((t) => t >= trueD, 14)!;
  assert.ok(Math.abs(d - trueD) <= 0.5, `got ${d}`);
  assert.equal(bisectHitDistance(() => false, 14), null);
});

test("attachLayerInteractions on a routable map: one router listener, no layer-scoped click; detach unregisters", () => {
  const { map, click, listeners, layerOn, layerOff } = fakeMap([cable]);
  let hits = 0;
  const detach = attachLayerInteractions(map, "cables", () => { hits++; });
  assert.equal(layerOn.filter((x) => x[0] === "click").length, 0, "no exact-pixel layer click bound");
  assert.deepEqual(layerOn.map((x) => x[0]).sort(), ["mouseenter", "mouseleave"]);
  assert.equal(listeners.length, 1, "exactly one map-wide router listener");
  click(100, 104);
  assert.equal(hits, 1);
  detach();
  click(100, 104);
  assert.equal(hits, 1, "no handler after detach");
  assert.equal(layerOff.length, 2, "hover listeners removed");
  // re-attach does not stack a second router listener
  attachLayerInteractions(map, "cables", () => {});
  assert.equal(listeners.length, 1);
  assert.equal(getPickRouter(map), getPickRouter(map));
});

test("a throwing picker or handler never breaks the click for everyone else", () => {
  const fired: string[] = [];
  const { map, click } = fakeMap([cable]);
  const r = new PickRouter(map);
  const err = console.error; console.error = () => {};
  try {
    r.registerPicker("broken", () => { throw new Error("boom"); });
    r.registerLayers(["cables"], () => fired.push("cable"));
    click(10, 101);
  } finally { console.error = err; }
  assert.deepEqual(fired, ["cable"]);
});
