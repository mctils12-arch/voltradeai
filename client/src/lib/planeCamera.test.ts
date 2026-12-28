// Run: npx tsx --test client/src/lib/planeCamera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  CRAFT_EARTH_R_M, axisToGround, camMetersAtZoom, planeCamera, planeZoomFromMap, engageLock, groundBehind, stepLock, zoomAtCamMeters,
} from "./planeCamera.ts";
import { GlobeTransform, LngLat } from "./orbital/mapTransformForTests.ts";
import { projectOnGlobe } from "./orbital/globeCenterElevation.ts";

type V3 = [number, number, number];
const D = Math.PI / 180;
const add = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: V3) => Math.sqrt(dot(a, a));
const basis = (lng: number, lat: number) => {
  const l = lng * D, p = lat * D;
  const up: V3 = [Math.cos(p) * Math.cos(l), Math.cos(p) * Math.sin(l), Math.sin(p)];
  const east: V3 = [-Math.sin(l), Math.cos(l), 0];
  const north: V3 = [-Math.sin(p) * Math.cos(l), -Math.sin(p) * Math.sin(l), Math.cos(p)];
  return { up, east, north };
};

/** Where MapLibre's GLOBE draws a craft: the camera of
 *  vertical_perspective_transform._calcMatrices (which reads the centre's
 *  lng/lat, zoom, bearing and pitch, and NOT its elevation), as an offset from
 *  the middle of the view in CSS px. This is the check the old tests lacked:
 *  they read the camera's own numbers, never where the plane was drawn. */
function onScreen(cam: { lng: number; lat: number; zoom: number }, bearing: number, pitch: number,
  craft: { lng: number; lat: number; altM: number }, camPx: number): { x: number; y: number; distM: number } {
  const R = CRAFT_EARTH_R_M;
  const c = basis(cam.lng, cam.lat);
  const b = bearing * D, p = pitch * D;
  const fwd = add(add([0, 0, 0], c.north, Math.cos(b)), c.east, Math.sin(b));
  const right = add(add([0, 0, 0], c.east, Math.cos(b)), c.north, -Math.sin(b));
  const dist = camMetersAtZoom(cam.zoom, cam.lat, camPx);
  const back = add(add([0, 0, 0], c.up, Math.cos(p)), fwd, -Math.sin(p)); // centre -> camera
  const eye = add(add([0, 0, 0], c.up, R), back, dist);
  const upv = add(add([0, 0, 0], c.up, Math.sin(p)), fwd, Math.cos(p));
  const at = basis(craft.lng, craft.lat);
  const rel = add(add([0, 0, 0], at.up, R + craft.altM), eye, -1);
  const depth = -dot(rel, back);
  return { x: (dot(rel, right) / depth) * camPx, y: (-dot(rel, upv) / depth) * camPx, distM: len(rel) };
}

const CAM_PX = 1.5 * 473;
const JET = { lng: -99.65, lat: 38.72, altM: 10668 };

test("the fault this replaces: a jet's shadow at the centre puts the jet off the top at close zoom", () => {
  const old = (zoom: number) => onScreen({ lng: JET.lng, lat: JET.lat, zoom }, 0, 55, JET, CAM_PX);
  assert.ok(old(9.2).y < -60, "already well above the centre at z9.2");
  assert.ok(old(10.8).y < -473 / 2, "outside the view at z10.8, as recorded on production");
});

test("the followed craft is drawn at the middle of the view at every zoom, tilt and heading", () => {
  for (const altM of [0, 300, 10668, 15000]) for (const lat of [0, 38.72, -60, 70]) for (const pitch of [0, 30, 55, 75, 84]) {
    for (const bearing of [0, 45, 137, 270]) for (const craftZoom of [4, 8, 10.8, 13, 16, 17.5]) {
      const craft = { lng: -99.65, lat, altM };
      const cam = planeCamera({ ...craft, bearing, pitch, craftZoom, camPx: CAM_PX });
      const p = onScreen(cam, bearing, pitch, craft, CAM_PX);
      const off = Math.hypot(p.x, p.y);
      assert.ok(off < 1.5, `alt ${altM} lat ${lat} pitch ${pitch} bearing ${bearing} zoom ${craftZoom}: ${off.toFixed(2)} px off`);
      const want = camMetersAtZoom(craftZoom, lat, CAM_PX);
      assert.ok(Math.abs(p.distM / want - 1) < 1e-3, "and exactly as close as the zoom says");
    }
  }
});

test("zooming in closes on the plane, never past it; a craft on the ground is the plain map camera", () => {
  let prev = -1;
  for (let z = 6; z <= 17.5; z += 0.5) {
    const cam = planeCamera({ ...JET, bearing: 20, pitch: 60, craftZoom: z, camPx: CAM_PX });
    assert.ok(cam.zoom > prev && cam.zoom <= z);
    prev = cam.zoom;
  }
  assert.ok(prev < zoomAtCamMeters(axisToGround(JET.altM, 60).slantM, JET.lat, CAM_PX) + 0.1, "the ground stays behind the plane");
  assert.deepEqual(planeCamera({ lng: 1, lat: 2, altM: 0, bearing: 5, pitch: 60, craftZoom: 12, camPx: CAM_PX }), { lng: 1, lat: 2, zoom: 12 });
});

test("axisToGround: straight down is the height itself; the slant is h / cos(tilt) near the ground", () => {
  assert.ok(Math.abs(axisToGround(10000, 0).slantM - 10000) < 1e-6);
  assert.equal(axisToGround(10000, 0).arcRad, 0);
  assert.ok(Math.abs(axisToGround(1000, 60).slantM - 2000) < 5);
  assert.deepEqual(axisToGround(NaN, 60), { slantM: 0, arcRad: 0 });
});

test("engaging Follow does not move the camera in one step, then settles on the craft", () => {
  const live = { lng: JET.lng, lat: JET.lat, zoom: 9.2 };
  const cz = planeZoomFromMap(live.zoom, JET.lat, JET.altM, 55, CAM_PX);
  const want = planeCamera({ ...JET, bearing: 0, pitch: 55, craftZoom: cz, camPx: CAM_PX });
  assert.ok(Math.abs(want.zoom - live.zoom) < 0.01, "same distance to the ground: no zoom step");
  const l = engageLock(live, want, JET);
  assert.ok(Math.abs(want.lat + l.dLat - live.lat) < 1e-12);
  let settling = true, n = 0;
  while (settling && n++ < 400) settling = stepLock(l, JET, 0.016, null);
  assert.equal(settling, false);
  assert.deepEqual([l.dLng, l.dLat, l.dZoom], [0, 0, 0]);
  // a map already closer than the plane is high still gives a real view
  assert.ok(Number.isFinite(planeZoomFromMap(15, JET.lat, JET.altM, 55, CAM_PX)));
});

test("LOCKED: once settled the camera moves with the plane exactly, whatever the frame lengths", () => {
  const l = engageLock({ lng: 0, lat: 0, zoom: 14 }, { lng: 0, lat: 0, zoom: 14 }, { lng: 0, lat: 0 });
  let lng = 0;
  for (const dt of [0.016, 0.08, 0.016, 0.2, 0.033]) {
    lng += (250 * dt) / 111320; // a jet at 250 m/s, uneven frames
    stepLock(l, { lng, lat: 0 }, dt, null);
    assert.equal(l.dLng, 0, "no trailing distance, so nothing that shakes with the frame length");
  }
});

test("a long press along a REPLAY glides; a live jump after a gap is taken at once; the date line is no jump", () => {
  const l = engageLock({ lng: 0, lat: 0, zoom: 9 }, { lng: 0, lat: 0, zoom: 9 }, { lng: 0, lat: 0 });
  stepLock(l, { lng: 2, lat: 0 }, 0.016, 0.1);
  assert.ok(l.dLng < -1.7 && l.dLng > -2, "the view is still near where it was");
  const live = engageLock({ lng: 0, lat: 0, zoom: 9 }, { lng: 0, lat: 0, zoom: 9 }, { lng: 0, lat: 0 });
  stepLock(live, { lng: 2, lat: 0 }, 0.016, null);
  assert.equal(live.dLng, 0);
  const idl = engageLock({ lng: 179.99, lat: 0, zoom: 9 }, { lng: 179.99, lat: 0, zoom: 9 }, { lng: 179.99, lat: 0 });
  stepLock(idl, { lng: -179.99, lat: 0 }, 0.016, 0.1);
  assert.equal(idl.dLng, 0);
});

test("on the installed MapLibre's own globe: the plane is in the middle of the view, and of what an open timeline leaves", () => {
  const W = 1280, H = 473;
  for (const covered of [0, 51, 197]) for (const pitch of [0, 55, 80]) for (const craftZoom of [6, 9, 10.8, 11.8]) {
    const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false });
    tr.resize(W, H);
    const cam = planeCamera({ ...JET, bearing: 40, pitch, craftZoom, camPx: 1.5 * H });
    tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat)); tr.setBearing(40); tr.setPitch(pitch);
    tr.setPadding({ top: 0, bottom: covered, left: 0, right: 0 });
    tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat));
    const p = projectOnGlobe(tr, JET.lng, JET.lat, JET.altM);
    assert.ok(p && !p.hidden);
    assert.ok(Math.hypot(p!.x - W / 2, p!.y - (H - covered) / 2) < 1.5, `covered ${covered} pitch ${pitch} zoom ${craftZoom}: ${p!.x.toFixed(1)},${p!.y.toFixed(1)}`);
  }
});

test("groundBehind: the centre alone, the same at every zoom; the craft's own place when it is on the ground", () => {
  for (const craftZoom of [6, 9, 12]) {
    const c = planeCamera({ ...JET, bearing: 40, pitch: 55, craftZoom, camPx: 710 });
    const g = groundBehind({ lng: JET.lng, lat: JET.lat, elevM: JET.altM }, 40, 55);
    assert.ok(Math.hypot(c.lng - g.lng, c.lat - g.lat) < 1e-9);
  }
  assert.deepEqual(groundBehind({ lng: 3, lat: 4 }, 0, 55), { lng: 3, lat: 4 });
});

test("wiring: one follow camera writer, and it never leans on the centre's elevation", () => {
  const nav = readFileSync(new URL("../components/MapNavCluster.tsx", import.meta.url), "utf8");
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(nav, /\.\.\.\(fc \? \{ elevation: 0 \} : \{\}\)/, "the padding is the page's");
  assert.match(page, /if \(flightFollowRef\.current \|\| centredRef\.current\?\.plane\) return planeGroundPoint\(\);/, "a held plane is measured from the ground behind it: from its shadow it always looks off centre, and was let go");
  assert.match(page, /insetsFrom\(\{ left: b\.left \+ free\.left/, "the Legend never lies over what a card is about");
  assert.match(page, /padSlideRef\.current = map\.isEasing\(\);/, "a slide that is cut short does not leave the rig waiting");
  assert.match(page, /yieldRig=\{\(\) => \(centreHoldRef\.current\?\.busy\(\) \? true : padSlideRef\.current && "slide"\)\}/);
  assert.doesNotMatch(nav, /elevation: followElev/);
  assert.match(nav, /stepLock\(f\.lock, ft/);
  assert.match(nav, /const syncFromMap = \(\) => \{\s*lockRef\.current = null;/, "Follow off and on again glides from the view there is");
  const marker = page.slice(page.indexOf("const updateFlightMarker = "), page.indexOf("const paintFollowedTrail = "));
  assert.ok(marker.length > 500);
  assert.doesNotMatch(marker, /jumpTo\(/, "the 300 ms fallback recenter was a second writer");
  assert.match(nav, /new TwoFingerGesture\(\)/);
  assert.match(page, /dragScheme=\{flightFollow && detail\?\.kind === "aircraft" && !spaceActive\}/);
});

test("wiring: a centered plane is let go before the new goal is set, so Reset view takes one press", () => {
  const nav = readFileSync(new URL("../components/MapNavCluster.tsx", import.meta.url), "utf8");
  const body = (from: string, to: string) => {
    const a = nav.indexOf(from), b = nav.indexOf(to, a);
    assert.ok(a > 0 && b > a, from);
    return nav.slice(a, b);
  };
  const reset = body("const resetView = () => {", "\n  };");
  const dbl = body("const onDblClick = (", "onRecenter?.(");
  const pan = body("const panHold = (", "\n  };");
  for (const [name, src, goal] of [["reset", reset, "r.goal = "], ["double click", dbl, "r.goal.lng = "], ["pan", pan, "r.goal.lng += "]] as const) {
    assert.ok(src.indexOf("letGo()") > 0 && src.indexOf("letGo()") < src.indexOf(goal), `${name}: let go first`);
    assert.doesNotMatch(src, /onUserPan/, `${name}: letGo tells the page`);
  }
  const letGo = body("const letGo = () => {", "\n  };");
  // pressed while the camera is still on its way to the plane, or while a panel slides the view: it still gets home
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /onUserPan=\{\(\) => \{[\s\S]{0,700}?pendingFollowRef\.current = null;[\s\S]{0,120}?if \(centredRef\.current\) setCentred\(null\);/);
  const slide = body("const yields = ", "\n      }\n");
  assert.match(slide, /const to = yields === "slide" && !followRef\.current\?\.\(\)[\s\S]*syncFromMap\(\);\s*if \(to\) rig\.goal = to;/);
  assert.ok(letGo.indexOf("onUserPan?.()") < letGo.indexOf("followRef.current?.()"), "the page lets go, then the target is read");
  assert.match(letGo, /followWasRef\.current = false;\s*groundCamera\(map\);\s*syncRef\.current\?\.\(\);/, "and the frame has nothing left to take over");
});
