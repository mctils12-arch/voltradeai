// groundRay.test.ts — the ground under a pixel against MapLibre's own cameras, and MapLibre asked when in doubt.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { FrameProjection, projectFrameToScreen } from "./glElev.ts";
import { GroundRay, groundWithoutTheChip, KEEP_MS, LANDS_PX, type RayTransform } from "./groundRay.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const { MercatorTransform } = await import(join(ML, "geo/projection/mercator_transform.ts"));
const { GlobeTransform } = await import(join(ML, "geo/projection/globe_transform.ts"));
const { LngLat } = await import(join(ML, "geo/lng_lat.ts"));

const W = 1538, H = 743;
/** zoom, tilt, how much of a globe (0 flat) */
const VIEWS: [number, number, number][] = [[12, 60, 0], [10.5, 75, 0], [14, 80, 0], [9.2, 66, 0.81], [9.9, 55, 0.1], [6, 50, 1], [3, 0, 1]];
function camera(zoom: number, pitch: number, t: number, elevation = 0): RayTransform & { setZoom(z: number): void; modelViewProjectionMatrix: ArrayLike<number> } {
  const tr = t > 0 ? new GlobeTransform(OPTS) : new MercatorTransform(OPTS);
  tr.resize(W, H); tr.setZoom(zoom); tr.setCenter(new LngLat(-80.9, 36.6)); // the zoom first: a small world holds its center
  tr.setPitch(pitch); tr.setBearing(37); tr.setElevation(elevation);
  if (t > 0) tr.setTransitionState(t, 0);
  return tr;
}
const OPTS = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false };
const pixels = Array.from({ length: 400 }, (_, i) => ({ x: (i * 977) % W, y: (i * 571) % H }));
/** mountains 5 to 10 km apart, 100 to 1,900 m */
const hills = (x: number, y: number) => 1000 + 700 * Math.sin(x * 30000) * Math.cos(y * 23500) + 200 * Math.sin(x * 90000 + y * 70000);

test("the spot found is drawn on the pixel, by the site's own copy of the ground's projection", () => {
  for (const [zoom, pitch, t] of VIEWS) {
    const tr = camera(zoom, pitch, t, zoom > 13 ? 1500 : 0), ray = new GroundRay(tr, t || null, 1.3); // no eye inside a hill
    const fp = new FrameProjection(), pd = tr.getProjectionDataForCustomLayer(true);
    fp.capture(pd as never, t);
    let ground = 0, asked = 0;
    for (const p of pixels) {
      const got = ray.at(p, hills);
      if (got === undefined) { asked++; continue; }
      if (!got) continue;
      ground++;
      assert.equal(got[2], hills(got[0], got[1]));
      const own = ray.project(...got)!, site = projectFrameToScreen(fp, got[0], got[1], got[2], W, H)!;
      assert.ok(Math.hypot(own.x - p.x, own.y - p.y) <= LANDS_PX, `z${zoom}: ${own.x},${own.y} for ${p.x},${p.y}`);
      // the site's copy lifts by the spot's latitude, the flat ground by the view's: a hair apart far from the center
      assert.ok(Math.hypot(site.x - p.x, site.y - p.y) < 1.5, `z${zoom}: the site draws it at ${site.x},${site.y}, not ${p.x},${p.y}`);
    }
    assert.ok(ground > 80, `z${zoom}: ${ground} spots of ground`);
    assert.ok(asked <= pixels.length * 0.03, `z${zoom}: MapLibre asked ${asked} times`);
  }
});

test("level ground: MapLibre's own flat answer", () => {
  for (const [zoom, pitch, t] of VIEWS.filter((v) => v[2] === 0 || v[2] === 1)) {
    const tr = camera(zoom, pitch, t), ray = new GroundRay(tr, t || null, 1);
    for (const p of pixels) {
      const got = ray.at(p, () => 0);
      if (!got) continue;
      const c = tr.screenPointToMercatorCoordinate(p), theirs = ray.project(c.x, c.y, 0)!;
      assert.ok(Math.hypot(theirs.x - p.x, theirs.y - p.y) < 0.6);
      const mine = ray.project(got[0], got[1], 0)!;
      assert.ok(Math.hypot(theirs.x - mine.x, theirs.y - mine.y) < 0.6);
    }
  }
});

test("the first ground on the sight: nothing nearer stands in front of it", () => {
  for (const [zoom, pitch] of [[12, 60], [10.5, 75], [14, 80]]) {
    const tr = camera(zoom, pitch, 0, zoom > 13 ? 1500 : 0) as unknown as RayTransform & { getCameraLngLat(): { lng: number; lat: number }; getCameraAltitude(): number };
    const ray = new GroundRay(tr, null, 1.3), c = tr.getCameraLngLat(), eye = [c.lng / 360 + 0.5, 0.5 - Math.log(Math.tan(Math.PI / 4 + (c.lat * Math.PI) / 360)) / (2 * Math.PI), tr.getCameraAltitude()];
    let hidden = 0;
    for (const p of pixels) {
      const got = ray.at(p, hills);
      if (!got) continue;
      for (let i = 1; i < 1000; i++) {
        const k = i / 1000 * 0.99, x = eye[0] + (got[0] - eye[0]) * k, y = eye[1] + (got[1] - eye[1]) * k, h = eye[2] + (got[2] - eye[2]) * k;
        if (hills(x, y) > h + 5) { hidden++; break; }
      }
    }
    assert.ok(hidden <= 4, `z${zoom}: ${hidden} of ${pixels.length} behind something`); // crests grazed by a pixel or two
  }
  const tr = camera(12, 75, 0), ray = new GroundRay(tr, null, 1), p = { x: W / 2, y: H * 0.45 };
  const c = tr.screenPointToMercatorCoordinate({ x: W / 2, y: H * 0.7 }), open = ray.at(p, () => 0)!;
  const peak = (x: number, y: number) => Math.max(0, 3000 - Math.hypot(x - c.x, y - c.y) * 32e6 * 0.9);
  const got = ray.at(p, peak)!;
  assert.ok(got[2] > 100 && Math.hypot(got[0] - c.x, got[1] - c.y) < Math.hypot(open[0] - c.x, open[1] - c.y), "the peak, not what lies behind it");
  assert.equal(ray.at({ x: W / 2, y: 2 }, () => 0), null, "sky");
});

class Terrain {
  exaggeration = 1.3; stock = 0; looks = 0;
  painter: { transform: unknown; style: { projection: { transitionState: number } } };
  constructor(tr: unknown, t = 0) { this.painter = { transform: tr, style: { projection: { transitionState: t } } }; }
  pointCoordinate(_p: { x: number; y: number }): unknown { this.stock++; return "chip"; }
  getElevationForLngLat(p: { lng: number; lat: number }): number { this.looks++; return hills(p.lng / 360 + 0.5, 0.5 - Math.log(Math.tan(Math.PI / 4 + (p.lat * Math.PI) / 360)) / (2 * Math.PI)); }
}

test("installed: MapLibre's kind of answer, no chip, the same pixel once per view, and the way back", () => {
  const tr = camera(12, 60, 0), terrain = new Terrain(tr);
  let clock = 0;
  const undo = groundWithoutTheChip(terrain, () => clock);
  const p = { x: 700, y: 500 }, a = terrain.pointCoordinate(p) as { x: number; y: number; z: number; toLngLat(): { lng: number } };
  assert.equal(terrain.stock, 0);
  assert.ok(Math.abs(a.toLngLat().lng + 80.9) < 1);
  assert.ok(a.z > 100 && a.z < 1900);
  const looks = terrain.looks;
  assert.equal(terrain.pointCoordinate({ ...p }), a);
  assert.equal(terrain.looks, looks);
  tr.setZoom(12.001); // the camera moved
  assert.notEqual(terrain.pointCoordinate(p), a);
  const b = terrain.pointCoordinate(p);
  clock += KEEP_MS; // ground may have arrived
  assert.notEqual(terrain.pointCoordinate(p), b);
  assert.equal(terrain.pointCoordinate({ x: 700, y: -200000 }), null);
  // in doubt, or with an internal gone: the chip
  terrain.getElevationForLngLat = () => NaN;
  clock += KEEP_MS;
  assert.equal(terrain.pointCoordinate(p), "chip");
  terrain.painter.transform = {};
  assert.equal(terrain.pointCoordinate(p), "chip");
  undo();
  terrain.painter.transform = tr;
  assert.equal(terrain.pointCoordinate(p), "chip");
});

test("MapLibre's internals this stands on", () => {
  const terrain = ml("render/terrain.ts");
  assert.match(terrain, /pointCoordinate\(p: Point\): MercatorCoordinate \{\s*\/\/ First, ensure the coords framebuffer is up to date\.\s*this\.painter\.maybeDrawDepth\(true\);\s*this\.painter\.maybeDrawCoords\(\);/);
  // it hands back the raised height, in metres, as z
  assert.match(terrain, /this\.getElevation\(tile\.tileID, x, y, coordsSize\)/);
  assert.match(terrain, /getElevation\([^)]*\): number \{\s*return this\.getDEMElevation\(tileID, x, y, extent\) \* this\.exaggeration;/);
  for (const f of ["mercator_transform.ts", "vertical_perspective_transform.ts"]) assert.match(ml(`geo/projection/${f}`), /terrain\.pointCoordinate\(p\)/);
  assert.match(ml("ui/events.ts"), /const lngLat = map\.unproject\(point\);/);
  // flat ground is lifted by the view's own scale
  assert.match(ml("geo/projection/mercator_transform.ts"), /this\.worldSize \/ this\._helper\.pixelsPerMeter/);
});
