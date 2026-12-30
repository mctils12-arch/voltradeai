// The 3D clouds: the readers of NOAA's files, the estimates, and where things stand.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import zlib from "node:zlib";
import { TK0, TK_N, TK_STEP, gfsRuns, gfsUrl, heights, idxRange, sampleGrid, topTable, AIR_LEVELS, NX, NY, type Air } from "./air";
import { BASE_MAX_AGE_MS, baseField, nearestStation, stationsOf, trustAt, type BaseReport } from "./bases";
import { inflate, listStore, pool, readRange, type FetchLike } from "./bytes";
import { BASE_FROM, TAU_MAX, cloudChance, columnOf, depthFromTemps, hang, ANVIL_M, kelvinOf, lookOf, thicknessM, topOf, type Seen } from "./column";
import { EARTH_KM, MOSAIC, cubeDir, dirOf, frameAt, frameDir, frameUv, kmBetween, lonLatOf, mercY, mosaicAt, nearestSatellite, scanOf, seemsAt } from "./geo";
import { chunksIn, openDataset, pagedReader, readChunks } from "./h5";
import { ECHO, GRID, VOLUME, buildVolume, echoAt, fileOf, heightName, newestScan, packedPicture, rainField, readSlices, sliceAt, stampMs, unpackSlice } from "./radar";
import { goesFor, mend, scanMs } from "./satellites";

const near = (a: number, b: number, tol: number, what = ""): void => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

// ── reading ─────────────────────────────────────────────────────────────────

/** a store like NOAA's buckets: whole files, or the part that is asked for */
const store = (files: Record<string, Uint8Array | string>, asked: string[] = []): FetchLike => async (url, init) => {
  const range = init?.headers?.Range, f = files[url];
  asked.push(`${url} ${range ?? ""}`);
  if (f === undefined) return new Response("no", { status: 404 });
  const b = typeof f === "string" ? new TextEncoder().encode(f) : f, m = /bytes=(\d+)-(\d+)/.exec(range ?? "");
  return m ? new Response(b.slice(+m[1], +m[2] + 1) as unknown as BodyInit, { status: 206 }) : new Response(b as unknown as BodyInit, { status: 200 });
};

test("a part of a file is a part: a server that sends the whole file instead is refused", async () => {
  const get = store({ a: new Uint8Array([1, 2, 3, 4, 5]) });
  assert.deepEqual([...(await readRange("a", 1, 4, get))], [2, 3, 4]);
  await assert.rejects(readRange("a", 0, 2, async () => new Response("12345", { status: 200 })));
  await assert.rejects(readRange("b", 0, 2, get));
});
test("a store's list is read, and pool keeps the order", async () => {
  const xml = "<ListBucketResult><Contents><Key>p/a.nc</Key><Size>12</Size></Contents><Contents><Key>p/b.nc</Key><Size>7</Size></Contents></ListBucketResult>";
  assert.deepEqual(await listStore("https://h", "p/", async () => new Response(xml)), [{ key: "p/a.nc", size: 12 }, { key: "p/b.nc", size: 7 }]);
  assert.deepEqual(await pool([3, 1, 2], 2, async (x) => { await new Promise((r) => setTimeout(r, x)); return x * 10; }), [30, 10, 20]);
  assert.deepEqual([...(await inflate(new Uint8Array(zlib.deflateSync(Buffer.from([9, 8, 7]))), "deflate"))], [9, 8, 7]);
});

// written with h5py: "data" float32 1 x 90 x 150 (x + y / 2) in parts of 30 x 50; "HT" uint16 90 x 90 (100 x + y) in parts of 30 x 30; both shuffled and deflated like NOAA's
const H5 = new Uint8Array(zlib.inflateSync(Buffer.from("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", "base64")));

test("a satellite file: only the parts under the view are read, and each number comes back right", async () => {
  const asked: string[] = [], get = store({ f: H5 }, asked), read = pagedReader("f", H5.length, get, 4096);
  const set = await openDataset(read, "HT", 8192);
  assert.deepEqual([set.dims, set.chunk, set.bytes, set.shuffle], [[90, 90], [30, 30], 2, true]);
  const chunks = await chunksIn(read, set, [35, 0], [56, 30]); // one part of nine
  assert.equal(chunks.length, 1);
  let seen = 0;
  await readChunks("f", set, chunks, get, (c, p, n) => { for (let i = 0; i < n; i += 37) { const y = c.offset[0] + Math.floor(i / 30), x = c.offset[1] + (i % 30); assert.equal(p[i] | (p[n + i] << 8), x * 100 + y); seen++; } });
  assert.ok(seen > 20);
  const world = await openDataset(read, "data", 8192), all = await chunksIn(read, world, [0, 0, 0], [1, 90, 150]);
  assert.equal(all.length, 9);
  await readChunks("f", world, all, get, (c, p, n) => { const v = new DataView(Uint8Array.of(p[7], p[n + 7], p[2 * n + 7], p[3 * n + 7]).buffer).getFloat32(0, true); assert.equal(v, c.offset[2] + 7 + c.offset[1] / 2); });
  await assert.rejects(openDataset(read, "nothing", 8192));
});
test("a file of the months that keep the list of names at the end is read as well", async () => {
  // the first part of the file no longer names the dataset; a list at the very end does, as in NOAA's files of July 2026
  let link = -1;
  for (let i = 1; i < 8192; i++) if (H5[i - 1] === 2 && H5[i] === 72 && H5[i + 1] === 84) { link = i; break; }
  assert.ok(link > 0);
  const late = new Uint8Array(H5.length + 30_000); late.set(H5); late.set(H5.subarray(link - 1, link + 10), late.length - 500); late[link] = 0;
  const read = pagedReader("f", late.length, store({ f: late }), 4096);
  await assert.rejects(openDataset(read, "HT", 8192), "not looked for where no size is given");
  assert.deepEqual((await openDataset(read, "HT", 8192, late.length)).dims, [90, 90]);
});

/** a radar file: GRIB2 with its numbers in a 16-bit grey PNG, as NOAA packs them */
function radarFile(w: number, h: number, dots: Array<[number, number, number]>): Uint8Array {
  const raw = Buffer.alloc((w * 2 + 1) * h);
  for (const [x, y, dbz] of dots) raw.writeUInt16BE(Math.round(dbz * 10 + 9990), y * (w * 2 + 1) + 1 + x * 2);
  const part = (type: string, d: Buffer): Buffer => { const b = Buffer.alloc(12 + d.length); b.writeUInt32BE(d.length, 0); b.write(type, 4); d.copy(b, 8); return b; };
  const head = Buffer.alloc(13); head.writeUInt32BE(w, 0); head.writeUInt32BE(h, 4); head[8] = 16;
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), part("IHDR", head), part("IDAT", zlib.deflateSync(raw, { level: 1 })), part("IEND", Buffer.alloc(0))]);
  const five = Buffer.alloc(21); five.writeUInt32BE(21, 0); five[4] = 5; five.writeUInt16BE(41, 9); five.writeFloatBE(-9990, 11); five.writeUInt16BE(0, 15); five.writeUInt16BE(1, 17); five[19] = 16;
  const seven = Buffer.alloc(5); seven.writeUInt32BE(5 + png.length, 0); seven[4] = 7;
  return new Uint8Array(Buffer.concat([Buffer.from("GRIB"), Buffer.alloc(12), five, seven, png, Buffer.from("7777")]));
}
test("radar: an echo is found where it was put, at its strength; the rest is empty; damaged files are refused", async () => {
  // 41.005 N 100.005 W: column 2999, row 1399 of the 0.01 degree grid
  const s1 = await unpackSlice(1, radarFile(7000, 3500, [[2999, 1399, 45], [3000, 1399, 20], [10, 10, -5]]));
  const x = Math.floor((-100.005 - GRID.west) / GRID.step), y = Math.floor((GRID.north - 41.005) / GRID.step);
  near(sliceAt(s1, x, y) / ECHO.scale, 45, 0.4, "dBZ");
  assert.equal(sliceAt(s1, 5, 5), 0, "below the floor is no rain");
  const s5 = { ...s1, km: 5 };
  assert.deepEqual(echoAt([s1, s5], -100.005, 41.005), { dbz: 45, topKm: 5 });
  assert.equal(echoAt([s1], -90, 35), null);
  const f = frameAt(-100.005, 41.005, 20), block = buildVolume([s1, s5], f, 21, 21), mid = (k: number): number => block[k * 441 + 10 * 21 + 10];
  assert.ok(mid(1) > 0 && mid(5) > 0, "between two heights that both have it");
  assert.equal(mid(VOLUME.nz - 1), 0, "nothing above the highest echo");
  // rain around a spot: there, fading, dry beside it, and no word where no echo shows that a radar looks
  const s3 = { ...s1, km: 3 }, rain = rainField([s1, s3])!;
  assert.ok(rain(-100.005, 41.005)! > 0.1); assert.equal(rain(-100.6, 41.005), 0); assert.equal(rain(-85, 35), null); assert.equal(rain(10, 50), null);
  assert.equal(rainField([s5]), null, "high echoes alone don't say what falls");
  assert.throws(() => packedPicture(new Uint8Array(40)));
  await assert.rejects(unpackSlice(1, radarFile(70, 35, [])), /grid/);
});
test("a height that NOAA left out is left out; none at all is an error", async () => {
  const t = "20260704-222841", gz = new Uint8Array(zlib.gzipSync(radarFile(7000, 3500, [[2999, 1399, 45]]))), get = store({ [fileOf(3, t)]: gz });
  assert.deepEqual((await readSlices([1, 3], t, get)).map((s) => s.km), [3]);
  await assert.rejects(readSlices([1, 2], t, async (u, i) => (u.includes("list-type") ? new Response("<L></L>") : get(u, i))), /404/);
  // the same scan, this height named two seconds later: found by the list; a scan of another time is not taken for it
  const beside = (late: string): FetchLike => async (u, i) => (u.includes("list-type") ? new Response(`<L><Contents><Key>x/MRMS_MergedReflectivityQC_01.00_${late}.grib2.gz</Key><Size>5</Size></Contents></L>`) : store({ [fileOf(1, late)]: gz })(u, i));
  assert.deepEqual((await readSlices([1], t, beside("20260704-222843"))).map((s) => s.km), [1]);
  await assert.rejects(readSlices([1], t, beside("20260704-223041")), /404/);
});
test("radar: file names, times, and the newest scan of the store", async () => {
  assert.equal(heightName(0.5), "00.50"); assert.equal(heightName(12), "12.00");
  assert.equal(stampMs("20261229-203835"), Date.UTC(2026, 11, 29, 20, 38, 35));
  assert.match(fileOf(3, "20261229-203835"), /MergedReflectivityQC_03\.00\/20261229\/MRMS_MergedReflectivityQC_03\.00_20261229-203835\.grib2\.gz$/);
  const list = (t: string[]): string => `<L>${t.map((x) => `<Contents><Key>CONUS/MergedReflectivityQC_01.00/20261229/MRMS_MergedReflectivityQC_01.00_${x}.grib2.gz</Key><Size>5</Size></Contents>`).join("")}</L>`;
  const got = await newestScan(Date.UTC(2026, 11, 29, 20, 45), async () => new Response(list(["20261229-203435", "20261229-203835", "20261229-205035"])));
  assert.ok(["20261229-203435", "20261229-203835"].includes(got), `not one from the future: ${got}`);
});

// ── the forecast ────────────────────────────────────────────────────────────

test("forecast: which file, and which bytes of it", () => {
  const at = Date.UTC(2026, 11, 29, 20, 40), runs = gfsRuns(at);
  for (const r of runs) { assert.equal(r.runMs % 21_600_000, 0); assert.equal(r.fhour % 3, 0); near(r.runMs + r.fhour * 3_600_000, at, 1.5 * 3_600_000 + 1, "valid within an hour and a half"); }
  assert.ok(runs.length > 1 && runs[0].runMs > runs[1].runMs, "an older run stands in when the newest isn't out");
  assert.match(gfsUrl(Date.UTC(2026, 11, 29, 12), 9), /gfs\.20261229\/12\/atmos\/gfs\.t12z\.pgrb2\.1p00\.f009$/);
  const idx = "1:0:d=2026122912:TMP:500 mb:9 hour fcst:\n2:1000:d=2026122912:TMP:surface:9 hour fcst:\n3:2500:d=2026122912:HGT:500 mb:9 hour fcst:\n";
  assert.deepEqual(idxRange(idx, "TMP", "surface"), [1000, 2500]);
  assert.equal(idxRange(idx, "TMP", "700 mb"), null);
});
test("forecast: heights of the pressure levels, and how high a temperature is", () => {
  // a standard atmosphere everywhere
  const n = NX * NY, std = (p: number): number => Math.max(216.65, 288.15 * (p / 1013.25) ** 0.190263), t = AIR_LEVELS.map((p) => new Float32Array(n).fill(std(p)));
  const z = heights(t, new Float32Array(n).fill(5574)), at = (p: number): number => z[AIR_LEVELS.indexOf(p as never)][500];
  near(at(850), 1457, 40, "850 hPa"); near(at(250), 10363, 120, "250 hPa"); near(at(100), 16180, 200, "100 hPa");
  const grid = Float32Array.from({ length: n }, (_, i) => (i % NX) + Math.floor(i / NX) * 1000);
  near(sampleGrid(grid, 10.5, 90), 10.5, 1e-3); near(sampleGrid(grid, 10, 79.5), 10510, 1e-1); near(sampleGrid(grid, 359.5, 90), 179.5, 1, "over the seam of the grid");
  const table = topTable({ t, z, fields: { ground: new Float32Array(n), t2: new Float32Array(n).fill(288.15) } } as unknown as Air), high = (k: number): number => table[500 * TK_N + (k - TK0) / TK_STEP];
  near(high(250), 5870, 80, "250 K"); assert.equal(high(300), 0, "warmer than the ground"); assert.ok(high(190) > high(222) && high(222) > high(250));
});

// ── places ──────────────────────────────────────────────────────────────────

test("directions, cube and squares go there and back", () => {
  for (const [lon, lat] of [[0, 0], [-80, 35], [179.9, -60], [10, 89]] as const) {
    const [a, b] = lonLatOf(dirOf(lon, lat)); near(a, lon, 1e-9); near(b, lat, 1e-9);
    const f = frameAt(lon + 3, Math.min(88, lat - 1), 800), uv = frameUv(f, dirOf(lon, lat));
    if (uv) near(kmBetween(frameDir(f, uv[0], uv[1]), dirOf(lon, lat)), 0, 1e-3);
  }
  for (let face = 0; face < 6; face++) near(Math.hypot(...cubeDir(face, 0.3, -0.7)), 1, 1e-12);
  // WebGL's axes: the middle of the third face looks along +y
  assert.deepEqual([0, 2, 4].map((f) => cubeDir(f, 0, 0).map((v) => Math.round(v) + 0)), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
  near(kmBetween(dirOf(0, 0), dirOf(1, 0)), (EARTH_KM * Math.PI) / 180, 1e-6);
});
test("the mosaic's corners are where its own file says", () => {
  near(mosaicAt(-180.00038, 0)[0], 0, 1e-6); near(mosaicAt(180 - 0.08, 0)[0], MOSAIC.w - 1, 1.2);
  near(mosaicAt(0, 72.7)[1], 0, 4); near(mosaicAt(0, -72.7)[1], MOSAIC.h - 1, 3);
  near(mercY(0), 0, 1e-12);
});
test("a tall cloud is seen away from the ground it stands over, and the satellite's grid is NOAA's", () => {
  // the guide's own example: GOES-R at 75 W, a point at 33.846162 N 84.690932 W has scan angles x -0.024052, y 0.095340
  const s = scanOf(-75, -84.690932, 33.846162, 0)!;
  near(s[0], -0.024052, 2e-6, "x"); near(s[1], 0.09534, 2e-6, "y");
  assert.equal(scanOf(-75, 100, 0, 0), null, "the far side");
  const [lon, lat] = seemsAt(-75, -100, 40, 12000);
  assert.ok(lat > 40 && lon < -100, "pushed away from the satellite");
  near(kmBetween(dirOf(lon, lat), dirOf(-100, 40)), 15, 6, "km");
  const [x0, y0] = seemsAt(-75, -100, 40, 0); near(x0, -100, 0.02); near(y0, 40, 0.02);
  assert.equal(nearestSatellite(-100), -75.2); assert.equal(nearestSatellite(179), 140.7); assert.equal(nearestSatellite(-170), -137.2);
  assert.equal(goesFor(-80, 35)?.name, "GOES-19"); assert.equal(goesFor(-125, 40)?.name, "GOES-18"); assert.equal(goesFor(10, 50), null);
  assert.equal(scanMs("ABI-L2-ACHA2KMF/2026/363/20/OR_ABI-L2-ACHA2KMF-M6_G19_s20263632020211_e2.nc"), Date.UTC(2026, 11, 29, 20, 20, 21));
});

// ── the column ──────────────────────────────────────────────────────────────

const seen = (o: Partial<Seen>): Seen => ({ ir: 285, wv: 245, skin: 288, air2: 287, land: 0, low: 0, mid: 0, high: 0, ...o });
test("cloud or not: warm sea is clear, a cold top is cloud, and more cold never means less cloud", () => {
  assert.ok(cloudChance(seen({ ir: 288 })) < 0.5); assert.ok(cloudChance(seen({ ir: 215, wv: 214, high: 1 })) > 0.95);
  for (const land of [0, 1]) { let last = 0; for (let ir = 290; ir > 210; ir -= 5) { const c = cloudChance(seen({ ir, land, wv: Math.min(245, ir - 5) })); assert.ok(c >= last - 0.12, `${land} ${ir}`); last = c; } }
  near(kelvinOf(0), 330, 0.01); near(kelvinOf(200), 218, 0.01); near(kelvinOf(176), 242, 0.01);
});
test("how thick: storms more than haze, snow in a polar night not taken for a storm", () => {
  assert.ok(depthFromTemps(seen({ ir: 210, wv: 209 }), 13000) > 4 * depthFromTemps(seen({ ir: 260, wv: 235 }), 5000));
  assert.ok(depthFromTemps(seen({ skin: 240, ir: 238, wv: 235 }), 3000) < 0.3 * depthFromTemps(seen({ skin: 263, ir: 261, wv: 258 }), 3000));
  assert.equal(topOf(seen({ wv: 250 }), 4000, 9000), 4000); assert.equal(topOf(seen({ wv: 225, high: 1 }), 4000, 9000), 9000);
  assert.equal(topOf(seen({ wv: 225, high: 1 }), 9000, 4000), 9000, "never pushed down");
  let last = -1; for (const d of [0, 1, 5, 20, 80, 500]) { const l = lookOf(d); assert.ok(l > last || l === TAU_MAX); assert.ok(l <= TAU_MAX); last = l; }
  assert.ok(thicknessM(1, 12000) < 1000); assert.equal(thicknessM(150, 9000), 9000, "a storm fills the height"); assert.ok(thicknessM(0.1, 100) <= 300);
  // the middle of what VIIRS measured on 2026-12-29 (research/clouds_3d.md)
  for (const [d, top, m] of [[2.2, 1500, 567], [8, 1500, 943], [8, 4500, 1890], [8.5, 10500, 3160], [18, 10500, 5622], [1.1, 14000, 1002], [2.2, 14000, 1647]] as const) near(thicknessM(d, top), m, m * 0.25, `${d} at ${top} m`);
});
test("a column always stands on or over the ground, base under top, and says where its base comes from", () => {
  assert.equal(columnOf(9000, 5, 0.2, 800, 0, 0, false).look, 0, "too unsure is no cloud");
  for (const depth of [0.4, 3, 12, 60]) for (const top of [600, 3000, 12000]) for (const ground of [0, 1500, 4000]) for (const measured of [false, true]) {
    const c = columnOf(top, depth, 0.9, ground + 700, ground, 0.8, measured);
    assert.ok(c.baseM >= ground && c.baseM < c.topM, `${depth} ${top} ${ground}: ${c.baseM}..${c.topM}`);
    assert.ok(c.from !== BASE_FROM.airport || measured);
  }
  const storm = columnOf(12000, 80, 1, 900, 0, 1, true); assert.deepEqual([storm.baseM, storm.from], [900, BASE_FROM.airport], "a storm stands on the measured base");
  const veil = columnOf(11000, 0.5, 1, 900, 0, 0.9, true); assert.ok(veil.baseM > 10000 && veil.from === BASE_FROM.satellite, "an airport's low base says nothing of a high veil"); assert.ok(veil.under > 0.5, "what the forecast has below it is drawn too");
});

test("where the radar sees nothing fall, a storm's top hangs; where it rains the storm stands on its base", () => {
  const storm = columnOf(14000, 90, 1, 900, 0, 0.3, true);
  assert.deepEqual(hang(storm, 0, 1, 0.3), storm, "rain"); assert.deepEqual(hang(storm, 0, null, 0.3), storm, "no radar there");
  const top = hang(storm, 0, 0, 0.3); near(top.baseM, 14000 - ANVIL_M, 1); assert.equal(top.from, BASE_FROM.satellite, "an estimate, not the airport's"); assert.ok(top.under >= 0.7, "what the airport measured is still there, below");
  let last = 0; for (const r of [1, 0.6, 0.4, 0.2, 0]) { const b = hang(storm, 0, r, 0).baseM; assert.ok(b >= last); last = b; }
  const low = columnOf(6000, 60, 1, 900, 0, 0, false); assert.deepEqual(hang(low, 0, 0, 0), low, "only tall ones");
  const thin = columnOf(14000, 1, 1, 900, 0, 0, false); assert.deepEqual(hang(thin, 0, 0, 0), thin, "a thin veil keeps its own base");
});
test("clear dots beside a cloud take its height, never its density", () => {
  const n = 12, d = new Uint8Array(n * n * 4);
  for (let i = 0; i < n * n; i++) d.set([10, 0, 5, 0], i * 4);
  d.set([200, 90, 150, 0], (5 * n + 5) * 4); mend(d, n, 2);
  const at = (x: number, y: number): number[] => [...d.subarray((y * n + x) * 4, (y * n + x) * 4 + 4)];
  assert.deepEqual(at(5, 5), [200, 90, 150, 0]); assert.deepEqual(at(4, 6), [200, 0, 150, 0]); assert.deepEqual(at(7, 5), [200, 0, 150, 0]); assert.deepEqual(at(8, 5), [10, 0, 5, 0]);
  // low cloud right under a storm's edge: a layer below, not a wall up to it; two dots away it is left alone
  for (let i = 0; i < n * n; i++) d.set([20, 60, 12, 0], i * 4);
  d.set([200, 90, 150, 0], (5 * n + 5) * 4); mend(d, n, 2);
  assert.deepEqual(at(5, 5), [200, 90, 150, 0]); assert.deepEqual([at(4, 5)[1], at(4, 5)[3]], [0, 120]); assert.deepEqual(at(4, 5).slice(0, 3), [200, 0, 150]); assert.deepEqual(at(3, 5), [20, 0, 12, 120]); assert.deepEqual(at(2, 5), [20, 60, 12, 0]);
  const none = new Uint8Array(64); mend(none, 4); assert.ok(none.every((v) => v === 0));
});

// ── bases ───────────────────────────────────────────────────────────────────

test("an airport's base holds near it, fades, and is gone past 90 km; old reports count for nothing", () => {
  const now = 1_798_577_400_000, r: BaseReport = { time: now, rows: [["KAAA", 40, -100, 2000, "BKN", 500, now - 60_000], ["KOLD", 41, -100, 900, "OVC", 0, now - BASE_MAX_AGE_MS - 1], ["KCLR", 40.2, -100.1, null, "CLR", 480, now]] };
  const s = stationsOf(r, now), f = baseField(s);
  assert.equal(s.length, 2);
  near(f(-100, 40)!.base, 500 + 2000 * 0.3048, 0.5, "above the sea, not the airport"); assert.equal(f(-100, 40)!.trust, 1);
  assert.ok(f(-100.6, 40)!.trust < 0.6 && f(-100.6, 40)!.trust > 0.3); assert.equal(f(-102, 40), null);
  assert.equal(trustAt(0), 1); assert.equal(trustAt(90), 0);
  assert.equal(nearestStation(s, -100.1, 40.2)?.station.id, "KCLR", "a clear report is an answer too"); assert.equal(nearestStation(s, -95, 40), null);
  const seam = baseField(stationsOf({ time: now, rows: [["NFFF", -17, 179.9, 1500, "SCT", 0, now]] }, now)); assert.ok(seam(-179.9, -17), "across the date line");
});
