import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { CITIES, cityCamera, cityInView, cityOrigin, CITY_MIN_ZOOM, invert, mul, type CityFile } from "./cityModel.ts";
import { verifyLayerContract } from "../../render/layerContract.ts";
import * as model from "./cityModel.ts";

const dir = new URL("../../../public/splats/", import.meta.url);

test("city: loads near the city at street zoom, never far away or zoomed out", () => {
  const at = { lng: -80.8431, lat: 35.2271 };
  assert.equal(cityInView({ ...at, zoom: 15 })?.id, "charlotte");
  assert.equal(cityInView({ ...at, zoom: CITY_MIN_ZOOM - 0.1 }), null);
  assert.equal(cityInView({ ...at, zoom: CITY_MIN_ZOOM - 0.1 }, true)?.id, "charlotte", "held: a little slack");
  assert.equal(cityInView({ lng: -78.64, lat: 35.78, zoom: 15 }), null, "Raleigh");
});

test("city: the camera split draws every point where the map's own matrix does, with an unscaled view", () => {
  // a tilted, turned map camera at zoom 15, built the way MapLibre builds it (perspective * flip * back * tilt * turn * shift)
  const world = 512 * 2 ** 15, u = 1 / (40_030_228 * Math.cos((35.2262 * Math.PI) / 180)), o = { x: 0.2754, y: 0.3943, unitsPerM: u };
  const f = 1 / Math.tan(0.6435 / 2), [n, fa] = [18, 9000], P = [f / 1.5, 0, 0, 0, 0, f, 0, 0, 0.03, -0.02, (fa + n) / (n - fa), -1, 0, 0, (2 * fa * n) / (n - fa), 0];
  const [cp, sp, cb, sb] = [Math.cos(1), Math.sin(1), Math.cos(0.6), Math.sin(0.6)];
  const parts = [[1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -1050, 1], [1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1],
    [cb, sb, 0, 0, -sb, cb, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -o.x * world, -o.y * world, 0, 1], [world, 0, 0, 0, 0, world, 0, 0, 0, 0, world, 0, 0, 0, 0, 1]];
  const M = parts.reduce<ArrayLike<number>>((a, b) => mul(a, b), P);
  const cam = cityCamera(M, P, o)!;
  const clip = (m: ArrayLike<number>, p: number[]) => [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
  const mine = mul(cam.projection, cam.view);
  for (const p of [[0, 0, 0], [800, -350, 120], [-420, 610, 265]]) {
    const a = clip(mine, p), b = clip(M, [o.x + p[0] * u, o.y - p[1] * u, p[2] * u]);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(a[i] / a[3] - b[i] / b[3]) < 1e-6, `axis ${i} at ${p}`);
  }
  const v = cam.view, col = (c: number) => [v[c * 4], v[c * 4 + 1], v[c * 4 + 2]], dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(dot(col(c), col(c)) - 1) < 1e-6);
  assert.ok(Math.abs(dot(col(0), col(1))) < 1e-6 && Math.abs(dot(col(1), col(2))) < 1e-6);
  assert.equal(invert(new Float64Array(16)), null);
});

test("city: the origin is MapLibre's own mercator point and metre", async () => {
  const { default: gl } = await import("maplibre-gl");
  const a = cityOrigin(-80.8445, 35.2262), b = gl.MercatorCoordinate.fromLngLat([-80.8445, 35.2262], 0);
  assert.ok(Math.abs(a.x - b.x) < 1e-12 && Math.abs(a.y - b.y) < 1e-12);
  assert.ok(Math.abs(a.unitsPerM / b.meterInMercatorCoordinateUnits() - 1) < 0.0015);
});

test("city files: the index matches, the ground grid is whole, and the splats fit the declared budget", () => {
  for (const c of CITIES) {
    const f = JSON.parse(readFileSync(new URL(`${c.id}.json`, dir), "utf8")) as CityFile;
    assert.ok(Math.abs(f.lon - c.lon) < 1e-3 && Math.abs(f.lat - c.lat) < 1e-3 && f.radius_m === c.radiusM);
    assert.equal(f.ground.dm.length, f.ground.n ** 2);
    assert.ok(Math.abs(f.ground.n * f.ground.cell_m - 2 * c.radiusM) < 1);
    let n = 0, bytes = 0;
    for (const name of f.files) {
      const u = new URL(name, dir), raw = readFileSync(u), h = gunzipSync(raw);
      assert.ok(name.endsWith(`-${createHash("sha256").update(raw).digest("hex").slice(0, 10)}.spz`), `${name} is named by its content: the browser never asks for it again`);
      assert.equal(h.readUInt32LE(0), 0x5053474e, `${name} is an SPZ file`);
      const k = h.readUInt32LE(8); n += k; bytes += statSync(u).size;
      assert.equal(h.length, 16 + k * 19, `${name} is whole`);
    }
    assert.ok(n < 6_000_000 && bytes < 32e6, `${n} splats, ${bytes} bytes`);
  }
  assert.deepEqual(verifyLayerContract("citySplats", { ...model, dispose: () => undefined }), []);
});
