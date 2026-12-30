// marsTileWorker: fetches the blocks of Mars's pictures and heights and makes the drawn tiles out of them, off the page's
// own thread (Law II.5). marsTiles.ts has the maths. In: a MarsMaps once, then { id, kind, t } for each tile, or
// { id, cancel }. Out: { id, data } with its buffers transferred, { id, empty } where the file holds nothing there, or
// { id, error }.
import {
  BLOCK, CTX_FILE, LEVEL_CELLS, CTX_MAX_LEVEL, DEM_FILE, HEIGHT_MAX_LEVEL, HEIGHT_PAD, INDEX_HEAD_BYTES, TILE_PX, blocksWide, heightTile, indexCells, indexFile, indexLevelFor,
  indexStart, levelFile, levelTile, parseLevelCells, parseLevels, tileWindow, undoDelta8, undoDeltaFloat, windowBlocks, type BlockFile, type LevelCells, type PictureLevels,
} from "./marsTiles";
import { CLOSE_BYTES, SHEET, closeHeightTile, closeTile, parseCloseHeights, patchOf, sheetFor, type ClosePatch } from "./marsClose";
import type { TileId } from "../../render/tileCore.ts";

/** where our own files are: levels.bin, the folder it is in, and what goes after the name of a file in levels/. */
export interface MarsMaps { levels: string; base: string; tail: string }
export type MarsJob = { id: number; kind: "picture" | "height"; t: TileId };

/** Something many tiles may want at once: fetched once, dropped when nobody waits for it, kept while there is room. */
class Shared<T> {
  private readonly all = new Map<string, { p: Promise<T>; ctrl: AbortController; users: number; done: boolean }>();
  constructor(private readonly keep: number) {}
  async get(key: string, make: (s: AbortSignal) => Promise<T>, signal: AbortSignal): Promise<T> {
    let e = this.all.get(key);
    if (e) { this.all.delete(key); this.all.set(key, e); }      // newest last
    else {
      const ctrl = new AbortController(), made = { p: make(ctrl.signal), ctrl, users: 0, done: false };
      e = made;
      this.all.set(key, made);
      made.p.then(() => { made.done = true; this.trim(); }, () => { if (this.all.get(key) === made) this.all.delete(key); });
    }
    const mine = e;
    mine.users++;
    const leave = (): void => { mine.users--; if (!mine.users && !mine.done) { mine.ctrl.abort(); if (this.all.get(key) === mine) this.all.delete(key); } };
    return new Promise<T>((ok, no) => {
      const off = (): void => { leave(); no(new Error("aborted")); };
      if (signal.aborted) { off(); return; }
      signal.addEventListener("abort", off, { once: true });
      mine.p.then((v) => { signal.removeEventListener("abort", off); mine.users--; ok(v); }, (e) => { signal.removeEventListener("abort", off); mine.users--; no(e as Error); });
    });
  }
  private trim(): void {
    for (const [k, e] of Array.from(this.all)) { if (this.all.size <= this.keep) return; if (e.done && !e.users) this.all.delete(k); }
  }
}

let maps: MarsMaps = { levels: "", base: "", tail: "" };

async function bytes(url: string, from: number, n: number, signal: AbortSignal): Promise<ArrayBuffer> {
  const r = await fetch(url, { headers: { Range: `bytes=${from}-${from + n - 1}` }, signal });
  if (r.status !== 206) throw new Error(`HTTP ${r.status}`);
  return r.arrayBuffer();
}
async function inflate(b: ArrayBuffer, want: number): Promise<Uint8Array> {
  const out = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  if (out.length !== want) throw new Error(`a block of ${out.length} bytes, expected ${want}`);
  return out;
}

// the lists of block positions, 512 entries at a time and one more: the next block's position gives this one's length
const LIST = 512;
const lists = new Shared<BigUint64Array>(200);
/** where a block is and how long, or null where the file has none. */
async function where(f: BlockFile, level: number, bx: number, by: number, signal: AbortSignal): Promise<{ at: number; n: number } | null> {
  const i = by * blocksWide(f, level) + bx, part = Math.floor(i / LIST), from = f.at[level] + part * LIST * 8;
  const l = await lists.get(`${f.url}|${from}`, async (s) => new BigUint64Array(await bytes(f.url, from, (LIST + 1) * 8, s)), signal);
  const at = Number(l[i % LIST]);
  if (!at) return null;
  // each block has its length before it and four bytes after it
  const n = Number(l[(i % LIST) + 1]) - at - 8;
  if (n > 0 && n < 2_000_000) return { at, n };
  return { at, n: new DataView(await bytes(f.url, at - 4, 4, signal)).getUint32(0, true) };
}
// 0.25 MB a picture block, 1 MB of heights
const pictures = new Shared<Uint8Array | null>(64), heights = new Shared<Float32Array | null>(20), names = new Shared<Int16Array | null>(48), heads = new Shared<ArrayBuffer>(12), cells = new Shared<LevelCells>(12);

async function pictureTile(t: TileId, L: PictureLevels, signal: AbortSignal): Promise<Uint8Array> {
  const w = tileWindow(CTX_FILE, CTX_MAX_LEVEL, t, TILE_PX, 0), got = new Map<string, Uint8Array | null>(), ids = new Map<string, Int16Array | null>(), evens = new Map<string, LevelCells>();
  const jobs: Promise<void>[] = windowBlocks(CTX_FILE, w).map(async ({ bx, by }) => {
    got.set(`${bx}/${by}`, await pictures.get(`${w.level}/${bx}/${by}`, async (s) => {
      const at = await where(CTX_FILE, w.level, bx, by, s);
      return at && undoDelta8(await inflate(await bytes(CTX_FILE.url, at.at, at.n, s), BLOCK * BLOCK));
    }, signal));
  });
  const il = indexLevelFor(w.level), span = 180 / 2 ** t.level, perDeg = 1_185_494 / 360 / 2 ** il;
  for (const c of indexCells(t)) {
    const f = indexFile(c.col, c.row), lon = c.col * 10, x0 = indexStart(c.col) / 2 ** il, y0 = indexStart(c.row) / 2 ** il;
    jobs.push(cells.get(`${c.col}_${c.row}`, async (q) => {
      const r = await fetch(`${maps.base}${levelFile(c.col, c.row)}${maps.tail}`, { signal: q });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return parseLevelCells(await inflate(await r.arrayBuffer(), 2 * LEVEL_CELLS * LEVEL_CELLS));
    }, signal).then((v) => { evens.set(`${c.col}_${c.row}`, v); }));
    // this tile's own corner of the file, two pixels generous
    const west = t.x * span + (t.x * span < lon - 180 ? 360 : t.x * span > lon + 190 ? -360 : 0);
    const cut = (v: number, n: number): number => Math.max(0, Math.min(Math.ceil(Math.ceil(n / 2 ** il) / BLOCK) - 1, Math.floor(v / BLOCK)));
    const bx0 = cut(west * perDeg - x0 - 2, f.w), bx1 = cut((west + span) * perDeg - x0 + 2, f.w), by0 = cut(t.y * span * perDeg - y0 - 2, f.h), by1 = cut((t.y + 1) * span * perDeg - y0 + 2, f.h);
    for (let by = by0; by <= by1; by++) for (let bx = bx0; bx <= bx1; bx++) {
      const key = `${c.col}/${c.row}/${bx}/${by}`;
      jobs.push((async () => {
        ids.set(key, await names.get(`${il}|${key}`, async (s) => {
          const head = new DataView(await heads.get(f.url, (q) => bytes(f.url, 0, INDEX_HEAD_BYTES, q), s)), wide = Math.ceil(Math.ceil(f.w / 2 ** il) / BLOCK), high = Math.ceil(Math.ceil(f.h / 2 ** il) / BLOCK), i = by * wide + bx;
          const at = Number(head.getBigUint64(f.at[il] + i * 8, true)), n = head.getUint32(f.at[il] + wide * high * 8 + i * 4, true);
          return at && n ? new Int16Array((await inflate(await bytes(f.url, at, n, s), BLOCK * BLOCK * 2)).buffer) : null;
        }, signal));
      })());
    }
  }
  await Promise.all(jobs);
  return levelTile(t, (bx, by) => got.get(`${bx}/${by}`) ?? null, (col, row, bx, by) => ids.get(`${col}/${row}/${bx}/${by}`) ?? null, (col, row) => evens.get(`${col}_${row}`) ?? null, L);
}

async function groundTile(t: TileId, signal: AbortSignal): Promise<ReturnType<typeof heightTile>> {
  const w = tileWindow(DEM_FILE, HEIGHT_MAX_LEVEL, t, TILE_PX, HEIGHT_PAD + 1), got = new Map<string, Float32Array | null>();
  await Promise.all(windowBlocks(DEM_FILE, w).map(async ({ bx, by }) => {
    got.set(`${bx}/${by}`, await heights.get(`${w.level}/${bx}/${by}`, async (s) => {
      const at = await where(DEM_FILE, w.level, bx, by, s);
      return at && undoDeltaFloat(await inflate(await bytes(DEM_FILE.url, at.at, at.n, s), BLOCK * BLOCK * 4));
    }, signal));
  }));
  return heightTile(t, (bx, by) => got.get(`${bx}/${by}`) ?? null);
}

// ── the close-ups round the craft: our own files, already evened out and laid in place (marsClose.ts) ──
// 1 MB each
const sheets = new Shared<Uint8Array>(20), closeHeights = new Shared<Float32Array>(3);
async function ours(file: string, signal: AbortSignal): Promise<Response> {
  const r = await fetch(`${maps.base}${file}`, { signal });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r;
}
async function closePicture(p: ClosePatch, t: TileId, signal: AbortSignal): Promise<Uint8Array> {
  const at = sheetFor(p, t);
  return closeTile(await sheets.get(at.file, async (s) => {
    const bmp = await createImageBitmap(await (await ours(at.file, s)).blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    if (bmp.width !== SHEET || bmp.height !== SHEET) throw new Error(`${at.file} is ${bmp.width} by ${bmp.height}`);
    const cx = new OffscreenCanvas(SHEET, SHEET).getContext("2d", { willReadFrequently: true })!;
    cx.drawImage(bmp, 0, 0);
    bmp.close();
    const px = cx.getImageData(0, 0, SHEET, SHEET).data, g = new Uint8Array(SHEET * SHEET);
    for (let i = 0; i < g.length; i++) g[i] = px[i * 4 + 1];
    return g;
  }, signal), at);
}
const closeGround = async (p: ClosePatch, t: TileId, signal: AbortSignal): Promise<ReturnType<typeof heightTile>> =>
  closeHeightTile(p, t, await closeHeights.get(p.site, async (s) => parseCloseHeights(await inflate(await (await ours(`close/${p.site}.bin`, s)).arrayBuffer(), CLOSE_BYTES)), signal));

let levels: Promise<PictureLevels> | null = null;
const askLevels = (): Promise<PictureLevels> => (levels ??= fetch(maps.levels).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.arrayBuffer(); }).then(parseLevels)
  .catch((e) => { levels = null; throw e; }));

const open = new Map<number, AbortController>();
self.onmessage = async (ev: MessageEvent<MarsMaps | MarsJob | { id: number; cancel: true }>) => {
  const m = ev.data, post = (self as unknown as Worker).postMessage.bind(self);
  if ("levels" in m) { maps = m; return; }
  if ("cancel" in m) { open.get(m.id)?.abort(); return; }
  const ctrl = new AbortController();
  open.set(m.id, ctrl);
  try {
    const close = patchOf(m.t);
    if (m.kind === "picture") {
      const data = close ? await closePicture(close, m.t, ctrl.signal) : await pictureTile(m.t, await askLevels(), ctrl.signal);
      if (!ctrl.signal.aborted) post({ id: m.id, data }, [data.buffer]);
    } else {
      const data = await (close ? closeGround(close, m.t, ctrl.signal) : groundTile(m.t, ctrl.signal));
      if (ctrl.signal.aborted) return;
      if (data) post({ id: m.id, data }, [data.grid.buffer, data.slope.buffer, ...data.levels.map((l) => l.d.buffer)]);
      else post({ id: m.id, empty: true });
    }
  } catch (e) {
    if (!ctrl.signal.aborted) post({ id: m.id, error: String((e as Error)?.message || e) });
  } finally {
    open.delete(m.id);
  }
};
