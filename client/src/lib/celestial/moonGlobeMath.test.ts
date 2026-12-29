import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  FIRST_TILE_LEVEL, HEIGHT, MOON_RADIUS_M, SPLIT_TEXEL_PX, bodyToLonLat, canSplit, finestMetresPerTexel, litArrivalDir, lonLatToBody,
  minAltitudeM, MOON_SOURCES, moonTileUrl, onStrip, patchFrame, patchOffset, sampleHeightM, selectTiles, sourceForTile, tileBbox, worldToBody,
  type MoonView, type Vec3,
} from "./moonGlobeMath.ts";
import { heightRanges, rangeOf } from "./moonRelief.ts";
import { normalFromLonLat, surfaceLonLat } from "./moonSurface.ts";
import { surfaceCamera } from "./surfaceNav.ts";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../../../..");
const UP: Vec3 = { x: 0, y: 0, z: 1 };
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const view = (lon: number, lat: number, altKm: number, tiltDeg = 0, w = 1280, h = 720): MoonView => {
  const { off, basis } = surfaceCamera({ n: lonLatToBody(lon, lat), dist: 1 + altKm / 1737.4, tiltDeg, headingDeg: 0 }, 1, UP);
  return { eye: off, r: basis.r, u: basis.u, f: basis.f, sun: { x: 1, y: 0, z: 0 }, k: h / 2 / Math.tan((36.87 * Math.PI) / 360), cx: w / 2, cy: h / 2, w, h, dpr: 1.5 };
};
const inside = (lon: number, lat: number, id: { level: number; x: number; y: number }): boolean => {
  const b = tileBbox(id);
  return lon >= b.lonMin && lon < b.lonMax && lat > b.latMin && lat <= b.latMax;   // half-open: a border belongs to one patch
};

test("the body frame is the one the markers and the old surface used", () => {
  const X = { x: 1, y: 0, z: 0 }, Y = { x: 0, y: 1, z: 0 }, Z = { x: 0, y: 0, z: 1 };
  for (const [lon, lat, w] of [[23.47, 0.67, 41], [-118.2, -57.9, 300], [179.5, 80, 7]]) {
    const n = normalFromLonLat(lon, lat, X, Y, Z, w);
    const b = bodyToLonLat(worldToBody(n, X, Y, Z, w));
    const old = surfaceLonLat(n, X, Y, Z, w);
    assert.ok(Math.abs(b.lonDeg - lon) < 1e-6 && Math.abs(b.latDeg - lat) < 1e-6, `${lon},${lat}: ${JSON.stringify(b)}`);
    assert.ok(Math.abs(b.latDeg - old.latDeg) < 1e-6);
  }
});

test("a patch's local offsets are the sphere, to the centimetre, with no large numbers subtracted", () => {
  const f = patchFrame({ level: 10, x: 1500, y: 300 });
  for (const [a, b] of [[-1, 1], [0.3, -0.7], [1, 1]]) {
    const o = patchOffset(f, a * f.half, b * f.half);
    const p = lonLatToBody(((f.lon0 + a * f.half) * 180) / Math.PI, ((f.lat0 + b * f.half) * 180) / Math.PI);
    const q = { x: p.x - f.c.x, y: p.y - f.c.y, z: p.z - f.c.z };
    const err = Math.hypot(o.x - dot(q, f.e), o.y - dot(q, f.n), o.z - dot(q, f.c)) * MOON_RADIUS_M;
    assert.ok(err < 0.01, `${err} m`);
  }
});

test("the imagery ladder: WAC, then Kaguya, then the Apollo strips only where they are published", () => {
  assert.equal(sourceForTile({ level: 6, x: 0, y: 0 })!.id, "wac");
  assert.equal(sourceForTile({ level: 9, x: 600, y: 250 })!.id, "kaguya");
  const at = (lon: number, lat: number, level: number) => { const d = 180 / 2 ** level; return { level, x: Math.floor((lon + 180) / d), y: Math.floor((90 - lat) / d) }; };
  assert.ok(sourceForTile(at(23.4731, 0.6741, 13)), "Apollo 11 has its strip");
  assert.equal(sourceForTile(at(80, 40, 13)), null, "nothing is invented elsewhere");
  assert.equal(canSplit(at(80, 40, 10)), false);
  assert.match(moonTileUrl({ level: 9, x: 600, y: 250 }), /^https:\/\/trek\.nasa\.gov\/.*\/9\/250\/600\.(jpg|png)$/);
  assert.ok(finestMetresPerTexel(23.4731, 0.6741) < 3 && finestMetresPerTexel(80, 40) < 25);
  assert.ok(minAltitudeM(80, 40, 1000) > minAltitudeM(23.4731, 0.6741, 1000), "lower where the pictures are finer");
});

test("the chosen patches cover what is on screen, once, inside a budget, from every kind of view", () => {
  for (const v of [view(23, 0, 9000), view(23, 0, 600), view(-43, -11, 30), view(-43, -11, 20, 80), view(0, -89, 60, 50), view(179.9, 10, 40, 30), view(5, 26, 8, 60, 412, 915)]) {
    const tiles = selectTiles(v);
    assert.ok(tiles.length > 0 && tiles.length <= 300, `${tiles.length} patches`);
    for (const [px, py] of [[0.5, 0.5], [0.1, 0.9], [0.9, 0.95], [0.5, 0.8]]) {
      const dx = (px * v.w - v.cx) / v.k, dy = (v.cy - py * v.h) / v.k;
      const d = { x: v.f.x + v.r.x * dx + v.u.x * dy, y: v.f.y + v.r.y * dx + v.u.y * dy, z: v.f.z + v.r.z * dx + v.u.z * dy };
      const l = Math.hypot(d.x, d.y, d.z), b = dot(v.eye, d) / l, disc = b * b - (dot(v.eye, v.eye) - 1);
      if (disc < 0) continue;    // sky
      const t = (-b - Math.sqrt(disc)) / l;
      const g = bodyToLonLat({ x: v.eye.x + d.x * t, y: v.eye.y + d.y * t, z: v.eye.z + d.z * t });
      assert.equal(tiles.filter((x) => inside(g.lonDeg, g.latDeg, x.id)).length, 1, `ground at ${g.lonDeg.toFixed(2)}, ${g.latDeg.toFixed(2)}`);
    }
  }
});

test("sharp enough: straight down, the patch under the centre is no coarser than the split rule wherever finer exists", () => {
  for (const altKm of [3000, 600, 150, 60]) {
    const v = view(-43, -11, altKm);
    const t = selectTiles(v).find((x) => inside(-43, -11, x.id))!;
    const texelPx = ((Math.PI / 2 ** t.id.level / 256) / (altKm / 1737.4)) * v.k * v.dpr;
    assert.ok(t.id.level >= FIRST_TILE_LEVEL);
    assert.ok(texelPx <= SPLIT_TEXEL_PX * 1.02 || !canSplit(t.id), `${altKm} km: a texel spans ${texelPx.toFixed(2)} px at level ${t.id.level}`);
  }
});

test("REGRESSION: low over a sea, below the mean sphere, the finest pictures are still chosen", () => {
  const groundM = -1900, low = view(3.63, 26.13, (groundM + 900) / 1000);       // 900 m over Hadley's plain
  const range = (): [number, number] => [-2400, -1400];
  const all = selectTiles(low, { groundM, range }), under = all.filter((t) => inside(3.63, 26.13, t.id));
  assert.equal(under.length, 1);
  assert.ok(under[0].id.level >= 14, `level ${under[0].id.level}`);
  assert.ok(all.length < 260, `${all.length} patches for a view a mile wide`);
});

test("over the budget, sharpness drops a little everywhere: no patch in front of the eye is left at the coarsest level", () => {
  const groundM = -1900, tiles = selectTiles(view(3.63, 26.13, -0.3, 48, 412, 915), { groundM, range: () => [-2400, -1400], maxTiles: 150, splitPx: 1.2 });
  assert.ok(tiles.length <= 153, `${tiles.length}`);
  const near = tiles.filter((x) => x.dist * 1737.4 < 5 && canSplit(x.id)).map((x) => x.id.level);     // finer pictures exist there
  assert.ok(near.length > 5 && Math.min(...near) >= 11, `levels ${near.join(",")}`);
});

test("each tile's lowest and highest ground hold every height in it, edges and finer tiles included", () => {
  const w = 512, h = 256, g = new Int16Array(w * h).map((_, i) => ((i * 7919) % 4001) - 2000);
  const levels = heightRanges(g, w, h);
  for (const [lon, lat, level] of [[-179.9, 89.9, 0], [3.6, 26.1, 5], [-12, -43, 8], [179.95, -10, 12], [0, -89.9, 3]]) {
    const d = 180 / 2 ** level, [lo, hi] = rangeOf(levels, { level, x: Math.floor((lon + 180) / d), y: Math.floor((90 - lat) / d) });
    const m = sampleHeightM(g, lon, lat, w, h);
    assert.ok(lo <= m && m <= hi && lo >= -2500 && hi <= 2500, `${lon},${lat} z${level}: ${m} in ${lo}..${hi}`);
  }
});

test("REGRESSION: flying to the Moon never lands over its night side", () => {
  const sun = lonLatToBody(60, 2);
  for (const lon of [60, 150, -120, -121, 0]) {
    const n = litArrivalDir(lonLatToBody(lon, -4), sun);
    const lit = (1 + dot(n, sun)) / 2;
    assert.ok(lit > 0.7199, `${lon}: ${lit}`);
    assert.ok(Math.abs(Math.hypot(n.x, n.y, n.z) - 1) < 1e-9);
  }
  const already = lonLatToBody(70, 0);
  assert.equal(litArrivalDir(already, sun), already, "a lit arrival is left alone");
});

test("height sampling wraps in longitude and clamps at the poles", () => {
  const g = new Int16Array([10, 20, 30, 40, 50, 60, 70, 80]);   // 4 x 2
  assert.equal(sampleHeightM(null, 0, 0), 0);
  assert.equal(sampleHeightM(g, -135, 45, 4, 2), 10);
  assert.equal(sampleHeightM(g, 180, 45, 4, 2), 25, "between the last column and the first");
  assert.equal(sampleHeightM(g, -135, 90, 4, 2), 10);
});

test("the baked maps are in the repo, at the sizes the renderer expects, and small", async () => {
  const dir = resolve(REPO, "client/public/space/moon");
  const size = (f: string): [number, number] => {       // WebP header: lossy VP8, lossless VP8L or extended VP8X
    const b = readFileSync(resolve(dir, f));
    const kind = b.toString("latin1", 12, 16);
    if (kind === "VP8 ") return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff];
    if (kind === "VP8L") { const v = b.readUInt32LE(21); return [(v & 0x3fff) + 1, ((v >> 14) & 0x3fff) + 1]; }
    return [b.readUIntLE(24, 3) + 1, b.readUIntLE(27, 3) + 1];
  };
  assert.deepEqual(size("height_2k.webp"), [HEIGHT.W, HEIGHT.H]);
  assert.deepEqual(size("slope_4k.webp"), [4096, 4096]);
  assert.deepEqual(size("wac_4k.webp"), [4096, 2048]);
  assert.deepEqual(size("color_4k.webp"), [4096, 2048]);
  assert.ok(existsSync(resolve(dir, "tone_1k.webp")));
  const total = ["height_2k", "slope_4k", "wac_4k", "color_4k", "tone_1k"].reduce((n, f) => n + statSync(resolve(dir, `${f}.webp`)).size, 0);
  assert.ok(total < 8.5e6, `${total} bytes`);
});

test("every close-up strip has one tone curve of its own, and Apollo 17 is used only between the joins of its mosaic", () => {
  const strips = MOON_SOURCES.filter((q) => q.bbox);
  assert.equal(strips.length, 8);
  for (const q of strips) {
    assert.ok(q.pow! > 0.3 && q.pow! < 1.2 && q.gain > 0.2 && q.gain < 1.2, q.id);
    const mid = q.gain * Math.pow(0.35, q.pow!);      // an average grey lands in the range Kaguya shows
    assert.ok(mid > 0.1 && mid < 0.7, `${q.id} ${mid}`);
  }
  for (const q of MOON_SOURCES.filter((m) => !m.bbox)) assert.equal(q.pow, undefined, q.id);
  const a17 = strips.find((q) => q.id === "apollo17")!;
  assert.deepEqual([a17.bbox!.lonMin, a17.bbox!.lonMax], a17.cut);
  assert.ok(a17.cut![0] < 30.77 && a17.cut![1] > 30.78, "the landing site is inside");
});

test("onStrip: a coarse tile over a landing site is on a strip, one on the far side is not", () => {
  const at = (level: number, lon: number, lat: number) => ({ level, x: Math.floor((lon + 180) / (180 / 2 ** level)), y: Math.floor((90 - lat) / (180 / 2 ** level)) });
  assert.equal(onStrip(at(10, 30.77, 20.19)), true);
  assert.equal(onStrip(at(10, 120, -40)), false);
});

test("beside a lander the ground is cut finer than its photo, near the camera only, and a camera metres up still finds it", () => {
  const groundM = -1900, R = 1 + groundM / MOON_RADIUS_M, c = surfaceCamera({ n: lonLatToBody(23.473, 0.674), dist: R + 22 / MOON_RADIUS_M, tiltDeg: 74, headingDeg: 0 }, R, UP);
  const v: MoonView = { ...view(23.473, 0.674, 100, 0, 1200, 800), eye: c.off, r: c.basis.r, u: c.basis.u, f: c.basis.f };   // 6 m over the ground, looking across it
  const o = { groundM, range: () => [-1950, -1850] as [number, number], maxTiles: 260 };
  const plain = selectTiles(v, o), cut = selectTiles(v, { ...o, groundTo: 16 });
  assert.ok(Math.min(...cut.map((t) => t.dist)) * MOON_RADIUS_M < 60, `nearest ${(Math.min(...cut.map((t) => t.dist)) * MOON_RADIUS_M).toFixed(0)} m`);
  assert.ok(Math.max(...cut.map((t) => t.id.level)) === 16 && cut.length <= 330, `${cut.length} patches`);
  assert.ok(Math.max(...plain.map((t) => t.id.level)) < 16);
});
