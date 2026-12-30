// npx tsx --test client/src/lib/celestial/marsClose.test.ts
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import test from "node:test";
import { inflateSync } from "node:zlib";
import {
  CLOSE_FROM, CLOSE_GRID, CLOSE_HALF, CLOSE_HEIGHT_LEVEL, CLOSE_PATCHES, CLOSE_TO, SHEET, closeHeightTile, closeMiddle, closeTile, coarserHeights, heightLevelOf, leadsToPatch, marsCanSplit,
  marsMetresPerTexel, marsMinAltitudeM, parseCloseHeights, patchAt, patchOf, pictureLevelOf, sheetFor,
} from "./marsClose.ts";
import { MARS_SITES, marsSite } from "./marsMissions.ts";
import { MARS_RADIUS_M, TILE_PX, sampleTileM, tileAt } from "./marsTiles.ts";
import { marsSiteCard } from "./spaceCards.ts";

const DIR = new URL("../../../public/space/mars/", import.meta.url).pathname;
const D2R = Math.PI / 180;

test("every patch holds its craft well inside it, and every craft seen from orbit has one", () => {
  for (const p of CLOSE_PATCHES) {
    const s = marsSite(p.site)!, m = closeMiddle(p), east = (s.lon * D2R - m.lon) / CLOSE_HALF, north = (s.lat * D2R - m.lat) / CLOSE_HALF;
    assert.ok(Math.abs(east) <= 0.51 && Math.abs(north) <= 0.51, `${p.site}: ${east}, ${north}`);
    assert.equal(patchAt(s.lon, s.lat), p);
    assert.equal(patchAt(s.lon + 0.03, s.lat), null);
  }
  for (const s of MARS_SITES.filter((x) => x.seen)) {
    assert.ok(patchAt(s.lon, s.lat), s.id);
    const off = Math.hypot((s.lat - s.seen!.lat) * D2R, (s.lon - s.seen!.lon) * D2R * Math.cos(s.lat * D2R)) * MARS_RADIUS_M;
    assert.ok(off > 5 && off < 350, `${s.id} moved ${off} m`);       // farther than a map of Mars can be off, and it would be another rock
  }
});

test("the ground is cut on to 0.3 m a pixel inside a patch, and nowhere else past the mosaic", () => {
  const { lon, lat } = marsSite("curiosity")!;
  for (let l = 4; l < CLOSE_TO; l++) assert.ok(marsCanSplit(tileAt(l, lon, lat)), `level ${l}`);
  assert.ok(!marsCanSplit(tileAt(CLOSE_TO, lon, lat)));
  assert.ok(marsCanSplit(tileAt(12, 10, 10)) && !marsCanSplit(tileAt(13, 10, 10)) && !marsCanSplit(tileAt(15, 10, 10)));
  assert.ok(leadsToPatch(tileAt(13, lon, lat)) && !leadsToPatch(tileAt(13, 10, 10)));
  assert.equal(pictureLevelOf(tileAt(17, lon, lat)), 17);
  assert.equal(pictureLevelOf(tileAt(17, 10, 10)), 13);
  assert.deepEqual([13, 14, 15, 17].map((l) => heightLevelOf(tileAt(l, lon, lat))), [11, 11, CLOSE_HEIGHT_LEVEL, CLOSE_HEIGHT_LEVEL]);
  const p = marsSite("perseverance")!;
  assert.equal(heightLevelOf(tileAt(17, p.lon, p.lat)), 11, "no measured heights there: the estimate stays");
  assert.deepEqual([0, 5, 7, 9, 11, 14].map(coarserHeights), [0, 0, 5, 7, 9, 11]);
  assert.ok(marsMetresPerTexel(lon, lat) < 0.33 && marsMetresPerTexel(10, 10) > 5);
  assert.ok(marsMinAltitudeM(lon, lat, 900) < 100 && marsMinAltitudeM(10, 10, 900) > 1000);
});

test("each tile takes its own piece of the right file: together they cover the patch once, at every level", () => {
  const p = CLOSE_PATCHES[0];
  for (let l = CLOSE_FROM; l <= CLOSE_TO; l++) {
    const n = 2 << (l - CLOSE_FROM), seen = new Set<string>();
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const t = { level: l, x: ((p.x - 1) << (l - CLOSE_FROM)) + x, y: ((p.y - 1) << (l - CLOSE_FROM)) + y }, s = sheetFor(p, t);
      assert.equal(patchOf(t), p);
      assert.ok(s.x >= 0 && s.y >= 0 && s.x + TILE_PX * s.step <= SHEET && s.y + TILE_PX * s.step <= SHEET, JSON.stringify([t, s]));
      seen.add(`${s.file}/${s.x}/${s.y}`);
      // the same ground, by way of the file: its corner in level 17 pixels of the patch
      const m = /_(\d)(\d)\.webp$/.exec(s.file), scale = m ? 1 : 4, cx = (m ? Number(m[1]) * SHEET : 0) + s.x * scale, cy = (m ? Number(m[2]) * SHEET : 0) + s.y * scale;
      assert.deepEqual([cx, cy], [x, y].map((v) => v * TILE_PX * 2 ** (CLOSE_TO - l)));
    }
    assert.equal(seen.size, n * n);
  }
});

test("a tile averages the file's pixels and is whole: nothing under it shows through", () => {
  const sheet = new Uint8Array(SHEET * SHEET);
  for (let i = 0; i < sheet.length; i++) sheet[i] = 40 + ((i % SHEET) & 1) * 20 + ((i / SHEET) & 1) * 40;
  const one = closeTile(sheet, { step: 1, x: 256, y: 512 }), two = closeTile(sheet, { step: 2, x: 0, y: 512 });
  assert.deepEqual(Array.from(one.subarray(0, 4)), [40, 255, 60, 255]);
  assert.ok(two.every((v, i) => (i & 1 ? v === 255 : v === 70)));
});

test("the files are there, of the size the code reads, and small", () => {
  let all = 0;
  for (const p of CLOSE_PATCHES) {
    const names = [p.site, ...Array.from({ length: 16 }, (_, i) => `${p.site}_${i & 3}${i >> 2}`)];
    for (const n of names) {
      const b = readFileSync(`${DIR}close/${n}.webp`);
      assert.equal(b.toString("latin1", 12, 15), "VP8");
      if (b.toString("latin1", 12, 16) === "VP8 ") assert.deepEqual([b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff], [SHEET, SHEET], n);
      all += b.length;
    }
    assert.equal(existsSync(`${DIR}close/${p.site}.bin`), p.heights, p.site);
    if (p.heights) all += statSync(`${DIR}close/${p.site}.bin`).size;
  }
  assert.ok(all < 12e6, `${all} bytes`);
});

test("the measured heights: two tiles agree along their edge, the ground under a craft is no cliff, and it lies where the planet's does", () => {
  for (const p of CLOSE_PATCHES.filter((q) => q.heights)) {
    const g = parseCloseHeights(new Uint8Array(inflateSync(readFileSync(`${DIR}close/${p.site}.bin`)))), at = (x: number, y: number) => closeHeightTile(p, { level: 14, x, y }, g);
    const nw = at(p.x - 1, p.y - 1), ne = at(p.x, p.y - 1), sw = at(p.x - 1, p.y);
    for (const v of [0.02, 0.5, 0.98]) {
      assert.ok(Math.abs(sampleTileM(nw, 1, v) - sampleTileM(ne, 0, v)) < 0.05 && Math.abs(sampleTileM(nw, v, 1) - sampleTileM(sw, v, 0)) < 0.05, p.site);
    }
    const s = marsSite(p.site)!, t = tileAt(14, s.lon, s.lat), h = at(t.x, t.y), span = 180 / 2 ** 14, x = (s.lon + 180) / span - t.x, y = (90 - s.lat) / span - t.y, d = 4 / 651;
    const slope = Math.hypot(sampleTileM(h, x + d, y) - sampleTileM(h, x - d, y), sampleTileM(h, x, y + d) - sampleTileM(h, x, y - d)) / 8;
    assert.ok(slope < 0.45, `${p.site} would stand on a slope of ${slope}`);
    assert.ok(g.every((m) => m > -9000 && m < 22_000), p.site);
    assert.equal(g.length, CLOSE_GRID * CLOSE_GRID);
  }
});

test("the card says which craft stands on the very spot, and which may be a few hundred metres off", () => {
  assert.match(marsSiteCard("spirit")!.body!, /shows in a picture from orbit, and here it stands on that spot\. Our sharpest pictures here show 1 ft to a dot\./);
  assert.ok(marsSiteCard("spirit")!.technical!.some((t) => t.label === "Published place" && t.value === "-14.6004°, 175.5254° E"));
  for (const id of ["curiosity", "perseverance", "viking2", "opportunity"]) assert.match(marsSiteCard(id)!.body!, /within about 1,000 ft/);
  const heights = (id: string): string => marsSiteCard(id)!.technical!.find((t) => t.label === "Ground heights")!.value;
  assert.match(heights("curiosity"), /Measured from pairs of orbiter pictures/);
  assert.match(heights("perseverance"), /^A computer's estimate/);
});
