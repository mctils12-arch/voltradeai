// Run: npx tsx --test client/src/lib/planeCamera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { centreHeight, holdGround,
  CRAFT_EARTH_R_M, axisToGround, camMetersAtZoom, planeCamera, planeZoomFromMap, engageLock, FOLLOW_ZOOM_HOLD, groundBehind, rideZoom, stepLock, zoomAtCamMeters, CLOSEST_FILL, closestPlaneZoom, globenessOf } from "./planeCamera.ts";
import { GlobeTransform, LngLat, type TestTransform } from "./orbital/mapTransformForTests.ts";
import { FrameProjection, inDoubles, projectFrameToScreen } from "./glElev.ts";
import { lonLatToMercator } from "./orbital/satBuffer.ts";
import { projectionFor } from "./terrainLook.ts";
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
  // MapLibre's shader lifts by (1 + metres / 6371008.8), whatever sphere the zoom is on
  const rel = add(add([0, 0, 0], at.up, R * (1 + craft.altM / 6371008.8)), eye, -1);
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
  assert.deepEqual(planeCamera({ lng: 1, lat: 2, altM: 0, bearing: 5, pitch: 60, craftZoom: 12, camPx: CAM_PX }), { lng: 1, lat: 2, zoom: 12, elevM: 0 });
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
  assert.deepEqual([l.dLng, l.dLat, l.dZoom, l.dElev], [0, 0, 0, 0]);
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

test("way in on a plane up high: it stays in the middle on the globe, on the flat map and while one turns into the other", () => {
  const W = 1280, H = 800, camPx = 1.5 * H;
  for (const [name, type] of [["globe", "globe"], ["3D ground", ["interpolate", ["linear"], ["zoom"], 9, "vertical-perspective", 10, "mercator"]], ["flat", "mercator"]] as const) {
    const globeAt = globenessOf(type);
    for (const altM of [600, 3000, 10668]) for (const pitch of [0, 60, 75]) for (const craftZoom of [8, 11, 14, 17.5, 20]) {
      const cam = planeCamera({ lng: -77.5, lat: 37, altM, bearing: 40, pitch, craftZoom, camPx, globeAt }), t = globeAt(cam.zoom);
      const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false }) as never as TestTransform & { setTransitionState(t: number, e: number): void; getProjectionDataForCustomLayer(g: boolean): never };
      tr.resize(W, H); tr.setTransitionState(t, 0); tr.setBearing(40); tr.setPitch(pitch); tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat));
      const pd = inDoubles({ transform: tr }, tr.getProjectionDataForCustomLayer(true)), fp = new FrameProjection(), m = lonLatToMercator(-77.5, 37);
      fp.capture(pd, t);
      const p = projectFrameToScreen(fp, m.x, m.y, altM, W, H);
      assert.ok(p, `${name} ${altM} m tilt ${pitch} close ${craftZoom}: in view`);
      const off = Math.hypot(p!.x - W / 2, p!.y - H / 2);
      // exact on either map; a tenth of the view at the very closest while they blend
      assert.ok(off < (t > 0 && t < 1 ? 80 : 1.5), `${name} ${altM} m tilt ${pitch} close ${craftZoom} (globe ${t.toFixed(2)}): ${off.toFixed(1)} px off`);
    }
  }
  // what it did before: aimed as on the globe while the map was flat
  const cam = planeCamera({ lng: -77.5, lat: 37, altM: 10668, bearing: 40, pitch: 60, craftZoom: 17.5, camPx }), flat = planeCamera({ lng: -77.5, lat: 37, altM: 10668, bearing: 40, pitch: 60, craftZoom: 17.5, camPx, globeAt: () => 0 });
  assert.ok(Math.hypot((cam.lng - flat.lng) * 88900, (cam.lat - flat.lat) * 111320) > 20, "tens of metres between the two aims");
});

test("over high ground the flat map draws from the ground: the same view, at the zoom of the distance to the plane", () => {
  const W = 1280, H = 551, camPx = 1.5 * H, type = projectionFor(true, true).type, globeAt = globenessOf(type);
  const at = (cam: { lng: number; lat: number; zoom: number; elevM: number }, pitch: number) => {
    const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false }) as never as TestTransform & { nearZ: number; setElevation(m: number): void; setTransitionState(t: number, e: number): void; getProjectionDataForCustomLayer(g: boolean): never };
    tr.resize(W, H); tr.setTransitionState(globeAt(cam.zoom), 0); tr.setBearing(40); tr.setPitch(pitch); tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat)); tr.setElevation(cam.elevM);
    const fp = new FrameProjection();
    fp.capture(inDoubles({ transform: tr }, tr.getProjectionDataForCustomLayer(true)), globeAt(cam.zoom));
    const px = (lng: number, lat: number, m: number) => { const q = lonLatToMercator(lng, lat), p = projectFrameToScreen(fp, q.x, q.y, m, W, H); return p ? [p.x, p.y] : null; };
    return { px, near: tr.nearZ * camMetersAtZoom(cam.zoom, cam.lat, camPx) / camPx };
  };
  for (const groundM of [220, 1600, 4000]) for (const agl of [3, 900, 6000]) for (const pitch of [0, 62, 82]) for (const craftZoom of [9.4, 10.6, 11.5, 14, 17.5, 19]) {
    const v = { lng: -104.67, lat: 39.85, altM: groundM + agl, bearing: 40, pitch, craftZoom, camPx, globeAt };
    const sea = planeCamera(v), cam = planeCamera({ ...v, groundM }), say = `${groundM} m, ${agl} m up, tilt ${pitch}, close ${craftZoom}`;
    const t = globeAt(cam.zoom); if (t > 0) { assert.equal(cam.elevM, 0, `${say}: a globe draws from sea level`); continue; }
    const a = at(sea, pitch), b = at(cam, pitch);
    for (const [e, n, m] of [[0, 0, v.altM], [30, 40, v.altM], [-300, 500, groundM], [2000, 1500, groundM]]) {
      const lng = v.lng + e / 85400, lat = v.lat + n / 111320, p = a.px(lng, lat, m), q = b.px(lng, lat, m);
      if (p && q && Math.hypot(p[0], p[1]) < 4000) assert.ok(Math.hypot(p[0] - q[0], p[1] - q[1]) < 1.5, `${say}: ${p} is ${q}`);
    }
    const mid = b.px(v.lng, v.lat, v.altM)!;
    assert.ok(Math.hypot(mid[0] - W / 2, mid[1] - H / 2) < 1.5, `${say}: the plane at ${mid}`);
    if (agl === 3 && craftZoom >= 14) {
      assert.ok(cam.elevM === groundM && craftZoom - cam.zoom < 0.5, `${say}: photos for ${cam.zoom}`);
      assert.ok(b.near < camMetersAtZoom(craftZoom, v.lat, camPx) / 30, `${say}: nothing nearer than ${b.near} m is drawn`);
    }
  }
  // what it did: over Denver at arm's length the photos were for z13, and the first 50 m were cut away
  const sea = planeCamera({ lng: -104.67, lat: 39.85, altM: 1603, bearing: 40, pitch: 62, craftZoom: 19, camPx, globeAt });
  assert.ok(sea.zoom < 14.2 && at(sea, 62).near > 40);
});

test("the centre's height comes in over one zoom level after the globe has gone, and holds still over uneven ground", () => {
  const globeAt = globenessOf(projectionFor(true, true).type), v = { lng: 0, lat: 40, altM: 1700, groundM: 1600, bearing: 0, pitch: 60, camPx: 826, globeAt };
  let prev = planeCamera({ ...v, craftZoom: 8 });
  for (let z = 8; z < 15; z += 0.01) {
    const c = planeCamera({ ...v, craftZoom: z });
    assert.ok(c.elevM >= prev.elevM - 1e-6 && c.elevM - prev.elevM < 150 && c.zoom > prev.zoom - 1e-9 && c.zoom - prev.zoom < 0.05, `no jump at ${z}`);
    prev = c;
  }
  assert.equal(prev.elevM, 1600);
  assert.deepEqual([holdGround(0, 1600, 60), holdGround(1600, 1601, 60), holdGround(1600, 1605, 60), holdGround(1600, 1650, 20000), holdGround(1600, NaN, 60), holdGround(1.5, 0, 60)], [1600, 1600, 1605, 1600, 0, 0]);
  const map = (type: unknown, zoom: number, elevation: number) => ({ getProjection: () => ({ type }), getZoom: () => zoom, transform: { elevation } });
  assert.deepEqual([centreHeight(map("globe", 9, 1600)), centreHeight(map("globe", 13, 1600)), centreHeight(map("mercator", 3, 1600)), centreHeight(map("globe", 9, 5), 14, 1600), centreHeight(map("globe", 14, 5), 9, 1600)], [0, 1600, 1600, 1600, 0]);
  // a flight to the plane ends on it when the centre is on the ground too
  const hi = groundBehind({ lng: 0, lat: 40, elevM: 1603 }, 0, 60, 1600);
  assert.ok((hi.lat - 40) * 111320 < 6 && (groundBehind({ lng: 0, lat: 40, elevM: 1603 }, 0, 60).lat - 40) * 111320 > 2700);
});

test("zooming in on a held plane stops where it fills the screen, whatever its size and the screen's", () => {
  for (const [w, h] of [[1280, 800], [390, 700]]) for (const lengthM of [10, 23, 45, 73]) {
    const short = Math.min(w, h), camPx = 1.5 * h;
    const z = closestPlaneZoom({ lat: 35, altM: 10000, pitch: 60, camPx, lengthM, shortSidePx: short, mapMax: 17.5 });
    const m = camMetersAtZoom(z, 35, camPx);
    assert.ok(Math.abs((lengthM / m) * camPx - CLOSEST_FILL * short) < 1e-6);
    assert.ok(m > lengthM, "the camera stays outside the plane");
    assert.ok(z > 17.5, "and that is far closer than the old end of the zoom");
  }
  // near the ground the map ends first: no blank tiles under the plane
  const low = { lat: 35, pitch: 60, camPx: 1200, lengthM: 30, shortSidePx: 800, mapMax: 17.5 };
  assert.ok(Math.abs(closestPlaneZoom({ ...low, altM: 0 }) - 17.5) < 1e-9);
  const z = closestPlaneZoom({ ...low, altM: 80 });
  assert.ok(z > 17.5 && planeCamera({ lng: 0, lat: 35, altM: 80, bearing: 0, pitch: 60, craftZoom: z, camPx: 1200, globeAt: () => 0 }).zoom < 17.51);
  assert.ok(closestPlaneZoom({ ...low, altM: 9000, lengthM: undefined }) > 20, "a type we do not know stops somewhere sensible too");
});

test("globenessOf reads every projection the page sets", () => {
  assert.equal(globenessOf("mercator")(3), 0);
  assert.equal(globenessOf(undefined)(3), 0);
  assert.equal(globenessOf("vertical-perspective")(15), 1);
  assert.deepEqual([10, 11.25, 13].map(globenessOf("globe")), [1, 0.75, 0]);
  assert.deepEqual([8, 9.5, 11].map(globenessOf(projectionFor(true, true).type)), [1, 0.5, 0]);
  assert.deepEqual([8, 9.5, 11].map(globenessOf(projectionFor(false, true).type)), [0, 0, 0]);
  const preset = readFileSync(new URL("../../../node_modules/maplibre-gl/src/geo/projection/projection_factory.ts", import.meta.url), "utf8");
  assert.match(preset, /11,\s*'vertical-perspective',\s*12,\s*'mercator'/, "MapLibre's own globe turns flat from 11 to 12");
});

test("groundBehind: the centre alone, the same at every zoom; the craft's own place when it is on the ground", () => {
  for (const craftZoom of [6, 9, 12]) {
    const c = planeCamera({ ...JET, bearing: 40, pitch: 55, craftZoom, camPx: 710 });
    const g = groundBehind({ lng: JET.lng, lat: JET.lat, elevM: JET.altM }, 40, 55);
    assert.ok(Math.hypot(c.lng - g.lng, c.lat - g.lat) < 1e-9);
  }
  assert.deepEqual(groundBehind({ lng: 3, lat: 4 }, 0, 55), { lng: 3, lat: 4 });
});

test("wiring: one follow camera writer, and the centre's height is the one it worked out", () => {
  const nav = readFileSync(new URL("../components/MapNavCluster.tsx", import.meta.url), "utf8");
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(nav, /\.\.\.\(fc \? \{ elevation: fc\.elevM \} : \{\}\)/, "the padding is the page's");
  assert.match(page, /if \(flightFollowRef\.current \|\| centredRef\.current\?\.plane\) return planeGroundPoint\(\);/, "a held plane is measured from the ground behind it: from its shadow it always looks off centre, and was let go");
  assert.match(page, /insetsFrom\(\{ left: b\.left \+ free\.left/, "the Legend never lies over what a card is about");
  assert.match(page, /padSlideRef\.current = map\.isEasing\(\);/, "a slide that is cut short does not leave the rig waiting");
  assert.match(page, /yieldRig=\{\(\) => \(centreHoldRef\.current\?\.busy\(\) \? true : padSlideRef\.current && "slide"\)\}/);
  assert.doesNotMatch(nav, /elevation: followElev/);
  assert.match(nav, /craftZoom: rig\.cur\.zoom, camPx, globeAt: globeness\(\), groundM: groundRef\.current \}\)/, "aimed for the map as it is drawn");
  assert.match(nav, /if \(ft\) r\.goal\.zoom = zoomGoalStep\([^;]*closest\(ft, Math\.min\(maxZ, RIG_BUTTON_MAX_ZOOM\)\)/, "a held plane has its own end of the zoom");
  assert.match(page, /drawn: o, id: lv\.id, lengthM: flightModelRef\.current\?\.lengthM \}/);
  assert.match(nav, /stepLock\(f\.lock, ft/);
  assert.match(nav, /const zoom = rideZoom\(map\.getZoom\(\), /, "level flight is not a zoom on every frame");
  assert.match(nav, /const syncFromMap = \(\) => \{\s*lockRef\.current = null;/, "Follow off and on again glides from the view there is");
  const marker = page.slice(page.indexOf("const updateFlightMarker = "), page.indexOf("const paintFollowedTrail = "));
  assert.ok(marker.length > 500);
  assert.doesNotMatch(marker, /jumpTo\(/, "the 300 ms fallback recenter was a second writer");
  assert.match(nav, /new TwoFingerGesture\(\)/);
  assert.match(page, /dragScheme=\{flightFollow && detail\?\.kind === "aircraft" && !spaceActive\}/);
});

test("riding with a craft in level flight is not a zoom: the map's own zoom stands, the craft stays put", () => {
  const at = (sec: number) => planeCamera({ lng: JET.lng, lat: JET.lat + (sec * 250) / 111_320, altM: JET.altM, bearing: 30, pitch: 60, craftZoom: 11, camPx: CAM_PX });
  let live = at(0).zoom, steps = 0, drifted = 0;
  for (let f = 1; f <= 600; f++) { // ten seconds north at 60 frames a second
    const want = at(f / 60);
    if (want.zoom !== at((f - 1) / 60).zoom) drifted++;
    const z = rideZoom(live, want.zoom);
    assert.ok(Math.abs(z - want.zoom) < FOLLOW_ZOOM_HOLD);
    if (z !== live) { steps++; live = z; }
  }
  assert.ok(drifted > 500, "the exact zoom changes on nearly every frame");
  assert.ok(steps <= 20, `${steps} steps in ten seconds`);
  // the craft is on the view axis whatever the zoom, and the edge of a 4K view moves by under a tenth of a pixel
  assert.ok(1920 * (Math.pow(2, FOLLOW_ZOOM_HOLD) - 1) < 0.1);
});

test("a zoom that is one is passed on exactly", () => {
  assert.equal(rideZoom(11, 11.0004), 11.0004);
  assert.equal(rideZoom(11, 10.2), 10.2);
  assert.equal(rideZoom(11, 11), 11);
});

test("Inspect lasts through a tilt beside a plane in the air: the distance is the camera's own word, not worked back from the map", () => {
  // 60 m from a light plane 700 m up, tilted to 84: the way to the ground behind it is a hundred times longer, and what
  // the map's zoom gives back is a third of that way, five levels off
  const camPx = 709, lat = 35, near = zoomAtCamMeters(60, lat, camPx);
  const c = planeCamera({ lng: -81, lat, altM: 700, bearing: 0, pitch: 84, craftZoom: near, camPx, globeAt: () => 0 });
  assert.ok(near - planeZoomFromMap(c.zoom, lat, 700, 84, camPx) > 5);
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const planeCloseness = \(\): number \| null => \(performance\.now\(\) - craftZoomRef\.current\.atMs < 1000 \? craftZoomRef\.current\.zoom : null\);/);
  assert.match(page, /const onFollowFrame = \(at: PlaneTarget, craftZoom: number\) => \{\s*craftZoomRef\.current = \{ zoom: craftZoom/);
  assert.match(page, /if \(!on \|\| heldGlideRef\.current\) return; \/\/ on its way/);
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
