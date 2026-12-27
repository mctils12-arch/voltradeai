// Polar imagery bake (human 2026-12-10: "built it but it must work seamlessly
// with the map and get updated with the sat imagery").
// Run: npx tsx --test server/polarImagery.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import express from "express";
import sharp from "sharp";
import {
  polarWmsUrl, validPolarDate, utcDate, compositeDailyOverBase, fitColourTransfer, applyColourTransfer,
  matchSamples, mercY, PolarImageryStore, registerPolarImageryRoutes, dailyMercTile,
  POLAR_BASE_LAYER, POLAR_DAILY_LAYER, POLAR_KEEP_DAYS,
} from "./polarImagery";
import { polarForward, polarUv, polarRadiusM, POLAR_IMAGE_HALF_M, POLAR_IMAGE_MIN_LAT } from "../shared/polarStereo";

const NOW = Date.parse("2026-12-10T12:00:00Z");

test("projection matches PROJ (pyproj 3.x) for EPSG:3413 and EPSG:3031 to the millimetre", () => {
  const close = (a: [number, number], b: [number, number]) => assert.ok(Math.abs(a[0] - b[0]) < 1e-3 && Math.abs(a[1] - b[1]) < 1e-3, `${a} vs ${b}`);
  close(polarForward("north", -45, 80), [0, -1085920.2973930992]);
  close(polarForward("north", 0, 75), [1155327.2723032606, -1155327.2723032609]);
  close(polarForward("south", 0, -80), [0, 1089179.4556261837]);
  close(polarForward("south", -60, -75), [-1419227.915756797, 819391.6192036185]);
});

test("the baked square covers the whole cap: the 84° circle fits inside on both poles", () => {
  for (const pole of ["north", "south"] as const) {
    const r = polarRadiusM(pole, pole === "north" ? POLAR_IMAGE_MIN_LAT : -POLAR_IMAGE_MIN_LAT);
    assert.ok(r < POLAR_IMAGE_HALF_M, `${pole}: 84° at ${r} m must sit inside ±${POLAR_IMAGE_HALF_M}`);
    const [u, v] = polarUv(pole, 0, pole === "north" ? 90 : -90, POLAR_IMAGE_HALF_M);
    assert.ok(Math.abs(u - 0.5) < 1e-9 && Math.abs(v - 0.5) < 1e-9, "the pole is the image centre");
  }
});

test("WMS request: the pole's own CRS, a centred square box, the layer and the date", () => {
  const u = new URL(polarWmsUrl("south", POLAR_DAILY_LAYER, "2026-12-09", 512, 660000));
  assert.match(u.pathname, /epsg3031/);
  assert.equal(u.searchParams.get("CRS"), "EPSG:3031");
  assert.equal(u.searchParams.get("BBOX"), "-660000,-660000,660000,660000");
  assert.equal(u.searchParams.get("LAYERS"), POLAR_DAILY_LAYER);
  assert.equal(u.searchParams.get("TIME"), "2026-12-09");
  assert.equal(u.searchParams.get("WIDTH"), "512");
});

test("dates: yesterday is the newest offerable, never today, never before the products, never a fake day", () => {
  assert.equal(validPolarDate("2026-12-09", NOW), "2026-12-09");
  assert.equal(validPolarDate("2026-12-10", NOW), null);
  assert.equal(validPolarDate("2018-03-13", NOW), null);
  assert.equal(validPolarDate("2026-02-30", NOW), null);
  assert.equal(validPolarDate("../../etc", NOW), null);
  assert.equal(utcDate(NOW, 1), "2026-12-09");
});

test("composite: daylit daily pixels replace the base, night and no-data keep it, the share is measured", () => {
  const base = new Uint8Array([10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255]);
  const daily = new Uint8Array([
    200, 200, 200, 255, // bright, seen → daily
    2, 2, 2, 255, // polar night → base
    200, 200, 200, 0, // transparent (no swath) → base
    27, 27, 27, 255, // twilight → a blend
  ]);
  const f = compositeDailyOverBase(base, daily);
  assert.deepEqual([...base.slice(0, 3)], [200, 200, 200]);
  assert.deepEqual([...base.slice(4, 7)], [10, 20, 30]);
  assert.deepEqual([...base.slice(8, 11)], [10, 20, 30]);
  assert.ok(base[12] > 10 && base[12] < 27, "twilight blends, no hard edge");
  assert.ok(f > 0.25 && f < 0.5);
  assert.equal(compositeDailyOverBase(new Uint8Array(8), null), 0, "no daily pass: nothing from it");
});

test("colour match: recovers a palette shift with contrast; a flat band only shifts the mean", () => {
  const src: number[][] = [], dst: number[][] = [];
  for (let i = 0; i < 200; i++) {
    const x = [20 + (i % 50), 30 + (i % 70), 90 + (i % 40)];
    src.push(x);
    dst.push([x[0] * 1 + 2, x[1] * 1.5 + 10, x[2] * 0.8 + 20]);
  }
  const t = fitColourTransfer(src, dst)!;
  assert.ok(Math.abs(t[1][0] - 1.5) < 0.01 && Math.abs(t[2][0] - 0.8) < 0.01, JSON.stringify(t));
  const px = new Uint8Array([30, 40, 100, 255]);
  applyColourTransfer(px, t);
  assert.deepEqual([...px.slice(0, 3)], [32, 70, 100]);
  // Antarctica: both bands near-uniform white — a gain fitted on noise would flatten the ice
  const flatS = Array.from({ length: 200 }, (_, i) => [240 + (i % 3), 241, 243]);
  const flatD = Array.from({ length: 200 }, (_, i) => [250 + (i % 2), 252, 254]);
  const ft = fitColourTransfer(flatS, flatD)!;
  assert.deepEqual(ft.map((c) => c[0]), [1, 1, 1], "gain stays 1 on a flat band");
  assert.equal(fitColourTransfer(src.slice(0, 10), dst.slice(0, 10)), null, "too few samples: no match");
});

test("seam geometry: the match pairs each polar pixel with the SAME ground in the mercator strip", () => {
  // both synthetic images encode longitude in red: if mercY and polarUv agree, every pair matches
  const px = 512, W = 2048, H = 256;
  const base = new Uint8Array(px * px * 4);
  for (let y = 0; y < px; y++) for (let x = 0; x < px; x++) {
    const dx = (x / (px - 1) - 0.5), dy = (0.5 - y / (px - 1));
    // north: invert polarUv's x,y for the longitude (EPSG:3413, lon0 -45)
    const lon = ((Math.atan2(dx, -dy) * 180) / Math.PI - 45 + 540) % 360 - 180;
    const i = (y * px + x) * 4;
    base[i] = Math.round(((lon + 180) / 360) * 255); base[i + 1] = 0; base[i + 2] = 0; base[i + 3] = 255;
  }
  const strip = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 4;
    strip[i] = Math.round((x / (W - 1)) * 255); strip[i + 3] = 255;
  }
  const { src, dst } = matchSamples("north", base, px, strip, W, H, POLAR_IMAGE_HALF_M);
  assert.ok(src.length > 1000);
  let worst = 0;
  for (let i = 0; i < src.length; i++) {
    let d = Math.abs(src[i][0] - dst[i][0]); d = Math.min(d, 255 - d); // longitude wraps at ±180
    worst = Math.max(worst, d);
  }
  assert.ok(worst <= 3, `largest longitude mismatch ${worst}/255 (≈${(worst / 255 * 360).toFixed(1)}°)`);
  assert.ok(mercY(85.0511, 2048) < 0.5, "85.05° is the top of the mercator world");
});

// ── store + route, against a fake GIBS/Esri ────────────────────────────────
async function png(rgb: [number, number, number], size = 64, alpha = 255): Promise<ArrayBuffer> {
  const b = await sharp({ create: { width: size, height: size, channels: 4, background: { r: rgb[0], g: rgb[1], b: rgb[2], alpha: alpha / 255 } } }).png().toBuffer();
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
}

function fakeFetch(opts: { baseFails?: (url: string) => boolean } = {}) {
  const calls: string[] = [];
  const f = async (url: string) => {
    calls.push(url);
    if (url.includes(POLAR_BASE_LAYER) && opts.baseFails?.(url)) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
    const body = url.includes(POLAR_BASE_LAYER) ? await png([10, 40, 90])
      : url.includes("wms.cgi") ? await png([220, 220, 225]) // the daily pass, daylit
        : await png([30, 120, 130], 256); // a mercator edge tile (Esri teal / daily)
    return { ok: true, status: 200, arrayBuffer: async () => body };
  };
  return { f, calls };
}

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "polar-"));

test("store: one bake per (pole, variant, date) even under concurrent requests; cached after", async () => {
  const { f, calls } = fakeFetch();
  const store = new PolarImageryStore(tmp(), f as never, () => NOW, 64);
  const [a, b] = await Promise.all([store.ensure("south", "daily", "2026-12-09"), store.ensure("south", "daily", "2026-12-09")]);
  assert.ok(a && b && a.bakedAt === b.bakedAt);
  const n = calls.length;
  await store.ensure("south", "daily", "2026-12-09");
  assert.equal(calls.length, n, "second ask reads the file, not NASA");
  assert.equal(a!.variant, "daily");
  assert.ok(a!.dailyFraction > 0.99, "a daylit pass covers the cap");
  assert.ok(a!.colourMatch, "matched to the daily map's edge tiles");
  assert.ok(calls.some((u) => u.startsWith(dailyMercTile("2026-12-09").split("{z}")[0])), "daily variant matches against the daily mercator tiles");
  const m = await store.ensure("north", "map", "2026-12-09");
  assert.equal(m!.dailyFraction, 0, "the map variant is Blue Marble only");
  assert.ok(!calls.some((u) => u.includes(POLAR_DAILY_LAYER) && u.includes("epsg3413")), "map variant never asks for the daily pass");
});

test("store: bakeLatest falls back to the day before when yesterday has no base yet, and prunes old days", async () => {
  const dir = tmp();
  const { f } = fakeFetch({ baseFails: (u) => u.includes("TIME=2026-12-09") });
  const store = new PolarImageryStore(dir, f as never, () => NOW, 32);
  await store.bakeLatest();
  assert.equal(store.latest("north", "map")!.date, "2026-12-08");
  assert.equal(store.latest("south", "daily")!.date, "2026-12-08");
  for (let d = 1; d <= POLAR_KEEP_DAYS + 3; d++) await store.ensure("south", "map", utcDate(NOW, d + 2));
  assert.equal(store.dates("south", "map").length, POLAR_KEEP_DAYS, "data lifecycle: newest days only");
});

test("route: serves the baked JPEG with its date and daily share; rejects bad input", async () => {
  const { f } = fakeFetch();
  const app = express();
  const store = new PolarImageryStore(tmp(), f as never, () => Date.now(), 32);
  registerPolarImageryRoutes(app, store);
  const server = app.listen(0);
  try {
    const port = (server.address() as { port: number }).port;
    const y = utcDate(Date.now(), 1);
    const r = await fetch(`http://127.0.0.1:${port}/api/data/polar/south?variant=daily&date=${y}`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("content-type"), "image/jpeg");
    assert.equal(r.headers.get("x-polar-date"), y);
    assert.ok(Number(r.headers.get("x-polar-daily-fraction")) > 0.99);
    assert.match(r.headers.get("cache-control") || "", /immutable/);
    const img = Buffer.from(await r.arrayBuffer());
    assert.equal((await sharp(img).metadata()).format, "jpeg");
    const latest = await fetch(`http://127.0.0.1:${port}/api/data/polar/north`);
    assert.equal(latest.status, 200, "no date: the newest bake (baked on first ask)");
    const st = await (await fetch(`http://127.0.0.1:${port}/api/data/polar/status`)).json();
    assert.equal(st.map.north.date, y);
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/data/polar/east`)).status, 404);
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/data/polar/north?date=2030-01-01`)).status, 400);
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/data/polar/north?variant=x`)).status, 400);
  } finally {
    server.close();
  }
});
