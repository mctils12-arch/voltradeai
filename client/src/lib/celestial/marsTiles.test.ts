// npx tsx --test client/src/lib/celestial/marsTiles.test.ts
import assert from "node:assert/strict";
import test from "node:test";
import {
  BLOCK, CTX_FILE, CTX_MAX_LEVEL, DEM_FILE, HEIGHT_LEVELS, LEVEL_CELLS, HEIGHT_PAD, HEIGHT_PX, TILE_PX, blocksHigh, blocksWide, heightLevelFor, heightTile, inTile, indexCells, indexFile, indexLevelFor,
  indexStart, levelTile, moreAt, parseLevelCells, parseLevels, sampleTileM, tileAt, tileWindow, undoDelta8, undoDeltaFloat, windowBlocks, type BlockFile, type PictureLevels,
} from "./marsTiles.ts";
import type { TileId } from "../../render/tileCore.ts";

/** a made-up planet: the value at a place, cut into the file's own blocks. */
function blocksOf<T extends Float32Array | Uint8Array>(f: BlockFile, level: number, make: () => T, at: (lon: number, lat: number) => number): (bx: number, by: number) => T {
  const kept = new Map<string, T>(), W = f.w >> level, H = f.h >> level;
  return (bx, by) => {
    const key = `${bx}/${by}`;
    let b = kept.get(key);
    if (!b) {
      b = make();
      for (let y = 0; y < BLOCK; y++) for (let x = 0; x < BLOCK; x++) {
        const px = bx * BLOCK + x, py = by * BLOCK + y;
        if (px < W && py < H) b[y * BLOCK + x] = at(((px + 0.5) * 2 ** level * 360) / f.w - 180, 90 - ((py + 0.5) * 2 ** level * 360) / f.w);
      }
      kept.set(key, b);
    }
    return b;
  };
}
const hill = (lon: number, lat: number): number => 4000 * Math.sin(lon * 3) * Math.cos(lat * 2.6) + 900 * Math.sin(lon * 31 + lat * 17);

test("the block lists of both files fit exactly between the offsets each level starts at", () => {
  for (const f of [CTX_FILE, DEM_FILE]) for (let l = 0; l + 1 < f.at.length; l++) {
    const list = blocksWide(f, l) * blocksHigh(f, l) * 12;       // eight bytes of position and four of length a block
    assert.ok(f.at[l + 1] - f.at[l] >= list && f.at[l + 1] - f.at[l] < list + 2000, `${f.url} level ${l}`);
  }
});

test("a height tile holds the planet's own heights, at every level and across the edge two tiles share", () => {
  const cache = new Map<number, (bx: number, by: number) => Float32Array>();
  const src = (t: TileId) => { const l = 11 - t.level; if (!cache.has(l)) cache.set(l, blocksOf(DEM_FILE, l, () => new Float32Array(BLOCK * BLOCK), hill)); return cache.get(l)!; };
  for (const level of [9, 11]) for (const [lon, lat] of [[-133.6, 18.4], [77.4, 18.4], [-179.99, -4], [137.4, -4.6]] as const) {
    const t = tileAt(level, lon, lat), h = heightTile(t, src(t))!, e = heightTile({ ...t, x: (t.x + 1) % 2 ** (level + 1) }, src(t))!;
    const span = 180 / 2 ** level, west = -180 + t.x * span, north = 90 - t.y * span, off = level === 11 ? 3 : 25;
    for (const [x, y] of [[0.01, 0.02], [0.5, 0.5], [0.77, 0.31], [0.99, 0.97]]) {
      const m = sampleTileM(h, x, y), want = hill(west + x * span, north - y * span);
      assert.ok(Math.abs(m - want) < off, `level ${level} at ${x},${y}: ${m} for ${want}`);
    }
    for (const y of [0.1, 0.6, 0.95]) assert.ok(Math.abs(sampleTileM(h, 1, y) - sampleTileM(e, 0, y)) < 0.5, "the shared edge");
    // and what the chip reads for the first pixel is the same number less the base
    assert.equal(h.levels[0].w, HEIGHT_PX);
    assert.ok(h.lowM <= h.baseM && h.baseM <= h.highM);
  }
});

// ── evening the pictures out ──
/** two pictures side by side, the seam at `lon0`: the same ground, one taken dark and flat, the other bright and hard. */
function twoStrips(t: TileId, lon0: number): Uint8Array {
  const span = 180 / 2 ** t.level, level = CTX_MAX_LEVEL - t.level, il = indexLevelFor(level);
  const truth = (lon: number, lat: number): number => 110 + 18 * Math.sin((lon * 12) / span) * Math.cos((lat * 9) / span);
  const gains = [0.5, 1.25], offs = [70, -40], raw = (lon: number, lat: number): number => { const k = lon < lon0 ? 0 : 1; return Math.max(1, Math.min(255, (truth(lon, lat) - offs[k] - 12) / gains[k])); };
  const pic = blocksOf(CTX_FILE, level, () => new Uint8Array(BLOCK * BLOCK), raw), ids = new Map<string, Int16Array>();
  const id = (col: number, row: number, bx: number, by: number): Int16Array => {
    const key = `${bx}/${by}`;
    if (!ids.has(key)) {
      const b = new Int16Array(BLOCK * BLOCK), x0 = indexStart(col);
      for (let y = 0; y < BLOCK; y++) for (let x = 0; x < BLOCK; x++) b[y * BLOCK + x] = ((x0 + (bx * BLOCK + x + 0.5) * 2 ** il) * 360) / DEM_FILE.w - 180 < lon0 ? 0 : 1;
      ids.set(key, b);
    }
    return ids.get(key)!;
  };
  const start = new Uint32Array(649).fill(2); start.fill(0, 0, indexCells(t)[0].row * 36 + indexCells(t)[0].col + 1);
  const L: PictureLevels = { start, gain: Float32Array.from(gains), offset: Float32Array.from(offs) };
  // the other half of the levelling: twelve more everywhere, kept a picture at a time
  const cells = { id: new Uint8Array(LEVEL_CELLS * LEVEL_CELLS), more: new Float32Array(LEVEL_CELLS * LEVEL_CELLS).fill(12) }, col = indexCells(t)[0].col;
  for (let i = 0; i < cells.id.length; i++) cells.id[i] = col * 10 - 180 + ((i % LEVEL_CELLS) + 0.5) * (40 / 1029) < lon0 ? 0 : 1;
  return levelTile(t, pic, id, () => cells, L);
}
test("OWNER 2026-12-29 (one map out of all the pictures): two pictures of different days meet without a step", () => {
  const t = tileAt(12, 77.2, 18.4), span = 180 / 2 ** 12, west = -180 + t.x * span, north = 90 - t.y * span, lon0 = west + span * 0.43, out = twoStrips(t, lon0);
  let worst = 0, sum = 0;
  for (let j = 0; j < TILE_PX; j++) for (let i = 0; i < TILE_PX; i++) {
    const k = (j * TILE_PX + i) * 2, lon = west + ((i + 0.5) * span) / TILE_PX, lat = north - ((j + 0.5) * span) / TILE_PX;
    assert.equal(out[k + 1], 255, `a hole at ${i},${j}`);
    const e = Math.abs(out[k] - (110 + 18 * Math.sin((lon * 12) / span) * Math.cos((lat * 9) / span)));
    worst = Math.max(worst, e); sum += e;
  }
  assert.ok(sum / TILE_PX ** 2 < 1.2 && worst < 9, `off by ${(sum / TILE_PX ** 2).toFixed(2)} on average, ${worst.toFixed(1)} at worst (the raw pictures differ by up to 100)`);
});

test("where no picture was taken the tile says so, and the map under it shows", () => {
  const t = tileAt(10, 10, 10), L: PictureLevels = { start: new Uint32Array(649), gain: new Float32Array(1), offset: new Float32Array(1) };
  const out = levelTile(t, () => null, () => null, () => null, L);
  assert.ok(out.every((v) => v === 0));
});

test("levels.bin and a cell file are read as they were written", () => {
  const n = 3, b = new Uint8Array(653 * 4 + n * 2), v = new DataView(b.buffer);
  for (let i = 0; i < 648; i++) v.setUint32(i * 4, i < 5 ? 0 : 3, true);
  v.setUint32(648 * 4, n, true);
  [0.1, 1.3, -100, 200].forEach((x, i) => v.setFloat32((649 + i) * 4, x, true));
  b.set([0, 255, 51, 0, 255, 128], 653 * 4);
  const L = parseLevels(b.buffer);
  assert.ok(Math.abs(L.gain[1] - 1.3) < 1e-5 && Math.abs(L.gain[2] - 0.34) < 1e-5 && L.offset[0] === -100 && L.offset[1] === 200);
  assert.throws(() => parseLevels(b.buffer.slice(0, 653 * 4 + 5)));

  const N = LEVEL_CELLS, id = new Uint8Array(N * N), q = new Int16Array(N * N), raw = new Uint8Array(2 * N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { id[y * N + x] = x < 100 ? 7 : 201; q[y * N + x] = Math.round(100 * Math.sin(x / 9) * Math.cos(y / 11)); }
  const dx = (a: ArrayLike<number>, x: number, y: number): number => (y < 0 ? 0 : a[y * N + x] - (x ? a[y * N + x - 1] : 0));
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { raw[y * N + x] = dx(id, x, y); raw[N * N + y * N + x] = dx(q, x, y) - dx(q, x, y - 1); }
  const c = parseLevelCells(raw);
  assert.deepEqual(c.id, id);
  for (let i = 0; i < q.length; i += 331) assert.equal(c.more[i], q[i] * 3);
  // between the cells of its own picture only, and nothing for a picture that is not near
  assert.ok(Math.abs(moreAt(c, 7, 99.9, 40.5) - c.more[40 * N + 99]) < 1);
  assert.ok(Number.isNaN(moreAt(c, 55, 99.9, 40.5)));
});

test("the ten degree files: named after the south-west corner, and every tile knows which it reaches into", () => {
  assert.match(indexFile(0, 9).url, /E-180_N-10\/E-180_N-10_image_index\.tif$/);
  assert.match(indexFile(25, 7).url, /Ep070_Np10_image_index/);
  assert.equal(indexStart(4), 131_722);      // as in the files' own headers
  assert.equal(indexStart(25), 823_260);
  assert.deepEqual(indexCells(tileAt(13, 77.4, 18.4)), [{ col: 25, row: 7 }]);
  const edge = indexCells(tileAt(8, -179.9, 0.1));
  assert.ok(edge.some((c) => c.col === 35) && edge.some((c) => c.col === 0) && edge.some((c) => c.row === 9), "round the date line and over the equator");
});

test("a block is unpacked to the numbers that went in", () => {
  const n = BLOCK * BLOCK, a = new Uint8Array(n).map((_, i) => (i * 7 + (i >> 9)) & 255), d = a.slice();
  for (let y = 0; y < BLOCK; y++) for (let i = (y + 1) * BLOCK - 1; i > y * BLOCK; i--) d[i] = (d[i] - d[i - 1]) & 255;
  assert.deepEqual(undoDelta8(d), a);
  const f = new Float32Array(n).map((_, i) => Math.sin(i / 50) * 8000), src = new Uint8Array(f.buffer), p = new Uint8Array(n * 4);
  for (let y = 0; y < BLOCK; y++) {
    for (let x = 0; x < BLOCK; x++) for (let k = 0; k < 4; k++) p[y * 2048 + (3 - k) * BLOCK + x] = src[(y * BLOCK + x) * 4 + k];
    for (let i = y * 2048 + 2047; i > y * 2048; i--) p[i] = (p[i] - p[i - 1]) & 255;
  }
  assert.deepEqual(undoDeltaFloat(p), f);
});

test("a tile is made from a few blocks, never many: what a view costs to load", () => {
  let pics = 0, hs = 0, n = 0;
  for (let i = 0; i < 400; i++) {
    const lon = ((i * 137.5) % 360) - 180, lat = ((i * 61.8) % 160) - 80;
    pics += windowBlocks(CTX_FILE, tileWindow(CTX_FILE, CTX_MAX_LEVEL, tileAt(8 + (i % 6), lon, lat), TILE_PX, 0)).length;
    hs += windowBlocks(DEM_FILE, tileWindow(DEM_FILE, 11, tileAt(HEIGHT_LEVELS[i % 4], lon, lat), TILE_PX, HEIGHT_PAD + 1)).length;
    n++;
  }
  assert.ok(pics / n < 2.3 && hs / n < 2.8, `${pics / n} picture blocks and ${hs / n} height blocks a tile`);
  assert.deepEqual([4, 6, 7, 9, 10, 12, 13].map(heightLevelFor), [0, 5, 5, 7, 9, 11, 11]);
  assert.deepEqual(inTile({ level: 1, x: 3, y: 0 }, 179.99, 89.9)!.x > 0.99, true);
});
