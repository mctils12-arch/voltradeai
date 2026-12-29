// Run: npx tsx --test client/src/lib/orbital/globeCenterElevation.test.ts
//
// These run the INSTALLED MapLibre's own globe transform (its published TypeScript source), so a library
// upgrade that moves the internals fails here instead of on the map. They ask the only question the earlier
// follow checks never asked: where on the screen is the craft drawn?
import { test, beforeEach, after } from "node:test";
import assert from "node:assert/strict";
import {
  installGlobeCenterElevation, setGlobeCenterElevationActive, projectOnGlobe, globeHalf, horizonPlane,
} from "./globeCenterElevation";
import { orbitPose, orbitCamera, lookPose, lookVec, groundPose, groundRangeKm, groundableTilt, rangeUnderKm, type MapPose, type Craft } from "./craftPose";

import { GlobeTransform, MercatorTransform, LngLat, coveringTiles, type TestTransform } from "./mapTransformForTests";

const DESK = { w: 1440, h: 900 }, PHONE = { w: 412, h: 915 };
const make = (s: { w: number; h: number }): TestTransform => {
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 84, renderWorldCopies: false });
  tr.resize(s.w, s.h);
  return tr;
};
const put = (tr: TestTransform, p: MapPose) => {
  tr.setCenter(new LngLat(p.lng, p.lat)); tr.setZoom(p.zoom); tr.setElevation(p.elevM); tr.setBearing(p.bearing); tr.setPitch(p.pitch);
};
const vp = (tr: TestTransform) => ({ heightPx: tr.height, fovDeg: tr.fov });
const ISS: Craft = { lonDeg: -80, latDeg: 35, altKm: 420 };
const HUBBLE: Craft = { lonDeg: 179.9, latDeg: -28, altKm: 535 };
const GPS: Craft = { lonDeg: 12, latDeg: -54, altKm: 20200 };
const GEO: Craft = { lonDeg: -101, latDeg: 0.02, altKm: 35786 };

beforeEach(() => setGlobeCenterElevationActive(false));
after(() => setGlobeCenterElevationActive(false));

test("THE BUG: stock MapLibre globe ignores the centre's height, so a tilted lock loses the craft", () => {
  const tr = make(DESK);
  put(tr, { lng: ISS.lonDeg, lat: ISS.latDeg, elevM: 420_000, zoom: 6.5, bearing: 0, pitch: 45 });
  assert.equal(tr.elevation, 420_000, "it reports the height it was given");
  const p = projectOnGlobe(tr, ISS.lonDeg, ISS.latDeg, 420_000)!;
  assert.ok(p.y < 0, `drawn off the top of the screen (y=${p.y.toFixed(0)})`);
});

test("the installed MapLibre has every internal the raised centre needs", () => {
  assert.equal(installGlobeCenterElevation(make(DESK)), true);
  assert.equal(installGlobeCenterElevation(make(DESK)), true, "idempotent");
  assert.equal(installGlobeCenterElevation(new MercatorTransform()), true, "flat map: MapLibre does it itself");
  assert.equal(installGlobeCenterElevation(null), false);
  assert.equal(installGlobeCenterElevation({ _verticalPerspectiveTransform: {} }), false, "an unknown build is refused");
});

test("a locked craft is drawn at the centre at every range, tilt and bearing, on desktop and phone", () => {
  setGlobeCenterElevationActive(true);
  for (const s of [DESK, PHONE]) {
    const tr = make(s);
    installGlobeCenterElevation(tr);
    for (const c of [ISS, HUBBLE, GPS, GEO]) for (const range of [260, 1500, 9000, 60000])
      for (const tilt of [0, 30, 60, 83]) for (const bearing of [0, 77, -160]) {
        put(tr, orbitPose(c, range, bearing, tilt, vp(tr)));
        const p = projectOnGlobe(tr, c.lonDeg, c.latDeg, c.altKm * 1000);
        assert.ok(p, "in front of the camera");
        assert.ok(Math.hypot(p!.x - s.w / 2, p!.y - s.h / 2) < 0.01, `off centre at ${JSON.stringify({ c, range, tilt, bearing, p })}`);
        assert.equal(p!.hidden, false);
      }
  }
});

test("the raised transform agrees with itself: camera, inverse matrix, clip plane, clone", () => {
  setGlobeCenterElevationActive(true);
  const tr = make(DESK); installGlobeCenterElevation(tr);
  put(tr, orbitPose(ISS, 1500, 40, 55, vp(tr)));
  const cam = orbitCamera(ISS, 1500, 40, 55).at;
  const c = tr.cameraPosition, d = Math.hypot(c[0], c[1], c[2]);
  assert.ok(Math.abs((d - 1) * 6371.0088 - cam.altKm) < 0.01, "camera height");
  assert.deepEqual([...tr.getClippingPlane()].map((x: number) => +x.toFixed(12)), horizonPlane(c).map((x) => +x.toFixed(12)));
  // unproject a ground point it can see, then project it back
  const ll = tr.screenPointToLocation({ x: 700, y: 700 });
  const back = projectOnGlobe(tr, ll.lng, ll.lat, 0)!;
  assert.ok(Math.hypot(back.x - 700, back.y - 700) < 0.01, `round trip ${JSON.stringify(back)}`);
  const cl = tr.clone();
  assert.deepEqual([...cl.cameraPosition], [...tr.cameraPosition], "MapLibre clones the transform on every camera write");
  // depth stays inside the clip range for the far side of a GEO orbit
  put(tr, orbitPose(GEO, 40000, 0, 40, vp(tr)));
  const g = globeHalf(tr)!, m = g._globeViewProjMatrixNoCorrection;
  const p = [0, 0, -1.0]; // a point beyond the Earth's far side as seen from lon -101
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15], z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  assert.ok(z / w < 1 && z / w > -1);
});

test("off a lock the globe transform is MapLibre's own, bit for bit", () => {
  const a = make(DESK); put(a, { lng: 10, lat: 20, elevM: 3000, zoom: 7, bearing: 30, pitch: 50 });
  const before = [...a.getProjectionData({}).mainMatrix, ...a.cameraPosition, ...a.getClippingPlane()];
  installGlobeCenterElevation(a);
  const b = make(DESK); put(b, { lng: 10, lat: 20, elevM: 3000, zoom: 7, bearing: 30, pitch: 50 });
  assert.deepEqual([...b.getProjectionData({}).mainMatrix, ...b.cameraPosition, ...b.getClippingPlane()], before);
});

test("on board: the camera sits at the craft and the look direction is the one asked for", () => {
  setGlobeCenterElevationActive(true);
  const tr = make(PHONE); installGlobeCenterElevation(tr);
  for (const c of [ISS, GEO]) for (const [b, t] of [[0, 0], [90, 40], [200, 70], [10, 80]]) {
    const look = lookVec(c, b, t);
    put(tr, lookPose(c, look, vp(tr), b));
    const cam = tr.cameraPosition, d = (Math.hypot(cam[0], cam[1], cam[2]) - 1) * 6371.0088;
    assert.ok(Math.abs(d - c.altKm) < 0.05, `camera height ${d} vs ${c.altKm}`);
    assert.ok(tr.pitch <= 84 && tr.zoom <= 10.91, `reachable: pitch ${tr.pitch} zoom ${tr.zoom}`);
    const ray = tr.currentTransform.getRayDirectionFromPixel({ x: PHONE.w / 2, y: PHONE.h / 2 });
    assert.ok(ray[0] * look[0] + ray[1] * look[1] + ray[2] * look[2] > 1 - 1e-9);
  }
});

test("letting go hands the ordinary map the very same picture", () => {
  const tr = make(DESK); installGlobeCenterElevation(tr);
  for (const [c, range, b, t] of [[ISS, 1500, 40, 50], [ISS, 400, -120, 60], [GEO, 40000, 0, 5]] as const) {
    setGlobeCenterElevationActive(true);
    put(tr, orbitPose(c, range, b, t, vp(tr)));
    const spots = [[600, 500], [720, 450], [900, 620]].map(([x, y]) => tr.screenPointToLocation({ x, y }));
    const was = spots.map((l) => projectOnGlobe(tr, l.lng, l.lat, 0)!);
    const { at, look } = orbitCamera(c, range, b, t);
    const g = groundPose(at, look, vp(tr), 84)!;
    assert.ok(g, "this view meets the ground");
    setGlobeCenterElevationActive(false);
    put(tr, g);
    spots.forEach((l, i) => {
      const p = projectOnGlobe(tr, l.lng, l.lat, 0)!;
      assert.ok(Math.hypot(p.x - was[i].x, p.y - was[i].y) < 0.5, `moved ${JSON.stringify([was[i], p])}`);
    });
  }
  // looking past the Earth's edge has no ground picture; the steepest tilt that has one is found
  const { at, look } = orbitCamera(GEO, 20000, 0, 40);
  assert.equal(groundPose(at, look, vp(tr), 84), null);
  const t = groundableTilt(at, 0, 40, vp(tr), 84);
  assert.ok(t > 0 && t < 40 && groundPose(at, lookVec(at, 0, t), vp(tr), 84));
});

test("tiles: imagery is asked for at the ground's real distance, not the craft's", () => {
  const tr = make(DESK); installGlobeCenterElevation(tr);
  const count = (p: MapPose) => { put(tr, p); const t = coveringTiles(tr, { tileSize: 256, roundZoom: true, maxzoom: 19 }); return { n: t.length, z: Math.max(...t.map((x) => x.canonical.z)) }; };
  for (const [c, range, tilt] of [[ISS, 260, 0], [ISS, 260, 60], [ISS, 1500, 45], [GEO, 300, 5], [GEO, 30000, 5]] as const) {
    setGlobeCenterElevationActive(true);
    const raised = count(orbitPose(c, range, 0, tilt, vp(tr)));
    const { at, look } = orbitCamera(c, range, 0, tilt);
    setGlobeCenterElevationActive(false);
    const same = count(groundPose(at, look, vp(tr), 84)!); // the same view framed from the ground: MapLibre's own choice
    if (process.env.VT_SHOW) console.log({ range, tilt, raised, same });
    assert.ok(raised.n <= Math.max(40, same.n * 1.6), `too many tiles: ${JSON.stringify({ range, tilt, raised, same })}`);
    assert.ok(Math.abs(raised.z - same.z) <= 1, `wrong sharpness: ${JSON.stringify({ range, tilt, raised, same })}`);
  }
});

test("tiles: whichever way the camera looks from under a craft, all the ground in the picture is covered, at its own sharpness", () => {
  const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 180, renderWorldCopies: false });
  tr.resize(DESK.w, DESK.h); installGlobeCenterElevation(tr); setGlobeCenterElevationActive(true);
  type Id = { canonical: { x: number; y: number; z: number } };
  const flat = { terrain: { getMinMaxElevation: () => ({ minElevation: null, maxElevation: null }) } }; // 3D ground on, no heights yet
  for (const ground3d of [{}, flat]) for (const roll of [0, 180]) for (const c of [ISS, HUBBLE, GPS]) for (const tilt of [20, 60, 85, 90, 95, 105, 120, 150, 180]) {
    const range = rangeUnderKm(900, c.altKm, tilt);
    put(tr, orbitPose(c, range, 30, tilt, vp(tr))); (tr as TestTransform & { setRoll(r: number): void }).setRoll(roll);
    const ids = coveringTiles(tr, { tileSize: 256, roundZoom: true, maxzoom: 19, ...ground3d }) as unknown as Id[];
    assert.ok(ids.length < 160, `${ids.length} tiles at ${tilt}`);
    const { at } = orbitCamera(c, range, 30, tilt), inv = globeHalf(tr)!._globeViewProjMatrixNoCorrectionInverted;
    let ground = 0;
    for (let px = 0.03; px < 1; px += 0.047) for (let py = 0.03; py < 1; py += 0.047) {
      const un = (z: number) => { const v = [px * 2 - 1, 1 - py * 2, z, 1], o = [0, 1, 2, 3].map((r) => inv[r] * v[0] + inv[4 + r] * v[1] + inv[8 + r] * v[2] + inv[12 + r]); return [o[0] / o[3], o[1] / o[3], o[2] / o[3]]; };
      const a = un(-1), b = un(0.9), d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(...d);
      const km = groundRangeKm(at, [d[0] / L, d[1] / L, d[2] / L]);
      if (km == null) continue;
      ground++;
      const cam = globeHalf(tr)!._cameraPosition, g = [0, 1, 2].map((i) => cam[i] + (d[i] / L) * (km / 6371.0088)), r = Math.hypot(...g);
      const x = Math.atan2(g[0], g[2]) / (2 * Math.PI) + 0.5, la = Math.asin(g[1] / r); if (Math.abs(la) > 1.48) continue;
      const y = 0.5 - Math.log(Math.tan(Math.PI / 4 + la / 2)) / (2 * Math.PI);
      assert.ok(ids.some(({ canonical: t }) => Math.floor(x * 2 ** t.z) === t.x && Math.floor(y * 2 ** t.z) === t.y), `hole at ${px.toFixed(2)},${py.toFixed(2)} tilt ${tilt} alt ${c.altKm}`);
    }
    if (!ground && tilt > 120) assert.equal(ids.length, 0, `only space in the picture (tilt ${tilt}, alt ${c.altKm}${ground3d === flat ? ", 3D ground on" : ""}): nothing to load`);
    if (process.env.VT_SHOW) console.log(c.altKm, tilt, Math.round(range), "tiles", ids.length, "z", Math.min(...ids.map((i) => i.canonical.z)), Math.max(...ids.map((i) => i.canonical.z)), "ground samples", ground);
  }
});
