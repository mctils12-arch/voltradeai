// POWER GRID IN A FEW SETS — the ~165 state, province and country files of the power grid reach the map as about 19 sources
// instead of one each.
//
// WHY (owner, 2026-12-28, every layer on: "What about more than that just 20", "Figure out how to get to like 100"). Every
// source and every style layer costs a little in every frame, drawn or not: MapLibre goes through all of them to work out
// tiles, styles, labels and what to draw. The grid had 7 style layers for each file: 1,162 of the map's layers.
//
// WHAT THIS DOES. Files of one continent that stop at the same zoom form a set, one source with the same 7 layers. The set
// has an address of its own (`vtgrid://`): asked for a tile, it asks the files whose box touches that tile and hands on what
// they hold. One file has it nearly everywhere: its bytes go through untouched. On a border the pieces of two or more are put
// in one tile. Nothing is thinned, cut or moved, and the files stay as they are.
//
// The last zoom has to be the same in a set because MapLibre enlarges a source's last tiles beyond it: with files of
// different depth in one source, the shallow ones would go missing further in.
//
// Hermetic: no maplibre, no DOM. `npx tsx --test client/src/lib/gridSets.test.ts`.

import FILES from "./gridFiles.json";
import type { GridFamilyKey } from "./gridHandoff";

type Box = readonly [number, number, number, number];
const table = FILES as unknown as Record<string, [number, number, number, number, number]>;
const stem = (file: string): string => file.replace(/^power_/, "").replace(/\.pmtiles$/, "");

const MASTERS = new Set(["us", "canada", "southamerica", "europe", "asia"]);
const familyOf = (k: string): GridFamilyKey | null => MASTERS.has(k) ? null : ((/^(ca|sa|eu|as)_/.exec(k)?.[1] ?? "us") as GridFamilyKey);

export interface GridSet { id: string; files: string[]; maxzoom: number; bounds: Box; tiles: string }

/** the sets for the files that are on. A file the table does not know yet gets a set of its own, read as before. */
export function gridSets(fam: GridFamilyKey, files: readonly string[]): { sets: GridSet[]; alone: string[] } {
  const by = new Map<number, string[]>(), alone: string[] = [];
  for (const f of files) {
    const t = table[stem(f)];
    if (!t) alone.push(f);
    else by.set(t[0], [...(by.get(t[0]) ?? []), f]);
  }
  const sets = Array.from(by, ([maxzoom, list]): GridSet => {
    // the box of every file such a set can hold, on or off, so that it stays the same when one is switched
    const id = `powergrid_${fam}_z${maxzoom}`, boxes = Object.entries(table).filter(([k, t]) => t[0] === maxzoom && familyOf(k) === fam).map(([, t]) => t);
    const edge = (i: number, pick: (...n: number[]) => number) => pick(...boxes.map((b) => b[i]));
    return {
      id, files: list, maxzoom, bounds: [edge(1, Math.min), edge(2, Math.min), edge(3, Math.max), edge(4, Math.max)],
      // which files are in it is part of the address, so a switch asks for the tiles again
      tiles: `${GRID_SCHEME}://${id}/{z}/{x}/{y}?${list.map(stem).join(".")}`,
    };
  });
  return { sets: sets.sort((a, b) => a.maxzoom - b.maxzoom), alone };
}

/** every set id a continent can have: what is no longer on is taken off the map */
export const gridSetIds = (fam: GridFamilyKey): string[] =>
  Array.from({ length: 23 }, (_, z) => `powergrid_${fam}_z${z}`);

export const GRID_SCHEME = "vtgrid";

/** the box of a tile in degrees */
export function tileBox(z: number, x: number, y: number): Box {
  const n = 2 ** z, lat = (v: number) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * v) / n))) * 180) / Math.PI;
  return [(x / n) * 360 - 180, lat(y + 1), ((x + 1) / n) * 360 - 180, lat(y)];
}

/** the files of an address whose box touches the tile */
export function filesAt(stems: readonly string[], z: number, x: number, y: number): string[] {
  const [w, s, e, n] = tileBox(z, x, y);
  return stems.filter((k) => { const t = table[k]; return !!t && t[1] <= e && t[3] >= w && t[2] <= n && t[4] >= s; });
}

/** the `vtgrid://` address book for MapLibre: `read` answers one file's tile, or null where it has none */
export function gridProtocol(read: (file: string, z: number, x: number, y: number, signal?: AbortSignal) => Promise<Uint8Array | null>) {
  return async (req: { url: string }, abort?: AbortController): Promise<{ data: Uint8Array }> => {
    const m = /^vtgrid:\/\/[^/]+\/(\d+)\/(\d+)\/(\d+)\?(.*)$/.exec(req.url);
    if (!m) throw new Error(`not a power grid address: ${req.url}`);
    const [z, x, y] = [Number(m[1]), Number(m[2]), Number(m[3])];
    const got = await Promise.all(filesAt(m[4].split("."), z, x, y).map((k) => read(`power_${k}.pmtiles`, z, x, y, abort?.signal)));
    return { data: joinTiles(got.filter((t): t is Uint8Array => !!t && t.length > 0)) };
  };
}

// ── joining vector tiles ────────────────────────────────────────────────────────────────────────────────────────────────
// A tile is a list of layers; a layer has its features, and the names and values they point to by number. Two tiles' layers
// of one name become one: the features are copied as they are, only their pointers are written anew.

interface Layer { name: string; extent: number; version: number; keys: string[]; values: Uint8Array[]; features: Uint8Array[] }

function reader(b: Uint8Array) {
  let p = 0;
  const varint = (): number => { let r = 0, s = 1, c; do { c = b[p++]; r += (c & 127) * s; s *= 128; } while (c > 127); return r; };
  const bytes = (): Uint8Array => { const n = varint(); return b.subarray(p, (p += n)); };
  const skip = (wire: number): void => { if (wire === 0) varint(); else if (wire === 1) p += 8; else if (wire === 2) bytes(); else if (wire === 5) p += 4; else throw new Error(`unknown wire type ${wire}`); };
  return { varint, bytes, skip, more: () => p < b.length, at: () => p };
}

const text = new TextDecoder();

function layersOf(tile: Uint8Array): Layer[] {
  const out: Layer[] = [], r = reader(tile);
  while (r.more()) {
    const tag = r.varint();
    if (tag !== 26) { r.skip(tag & 7); continue; }
    const l: Layer = { name: "", extent: 4096, version: 1, keys: [], values: [], features: [] }, q = reader(r.bytes());
    while (q.more()) {
      const t = q.varint();
      if (t === 10) l.name = text.decode(q.bytes());
      else if (t === 18) l.features.push(q.bytes());
      else if (t === 26) l.keys.push(text.decode(q.bytes()));
      else if (t === 34) l.values.push(q.bytes());
      else if (t === 40) l.extent = q.varint();
      else if (t === 120) l.version = q.varint();
      else q.skip(t & 7);
    }
    out.push(l);
  }
  return out;
}

class Out {
  private b = new Uint8Array(1 << 16);
  private p = 0;
  private room(n: number): void { if (this.p + n > this.b.length) { const next = new Uint8Array(Math.max(this.b.length * 2, this.p + n)); next.set(this.b.subarray(0, this.p)); this.b = next; } }
  varint(v: number): this { this.room(10); while (v > 127) { this.b[this.p++] = (v % 128) | 128; v = Math.floor(v / 128); } this.b[this.p++] = v; return this; }
  raw(x: Uint8Array): this { this.room(x.length); this.b.set(x, this.p); this.p += x.length; return this; }
  field(tag: number, x: Uint8Array): this { return this.varint(tag).varint(x.length).raw(x); }
  done(): Uint8Array { return this.b.slice(0, this.p); }
  clear(): this { this.p = 0; return this; }
  view(): Uint8Array { return this.b.subarray(0, this.p); }
}

/** the feature with its names and values pointing into the joined lists */
function repoint(f: Uint8Array, key: readonly number[], value: readonly number[], out: Out, tags: Out): Uint8Array {
  const r = reader(f);
  out.clear();
  while (r.more()) {
    const from = r.at(), t = r.varint();
    if (t !== 18) { r.skip(t & 7); out.raw(f.subarray(from, r.at())); continue; }
    const q = reader(r.bytes());
    tags.clear();
    while (q.more()) tags.varint(key[q.varint()]).varint(value[q.varint()]);
    out.field(18, tags.view());
  }
  return out.view();
}

/** Tiles of the same place in one. One tile is handed on as it is. */
export function joinTiles(tiles: readonly Uint8Array[]): Uint8Array {
  if (tiles.length < 2) return tiles[0] ?? new Uint8Array();
  const names = new Map<string, Layer[]>();
  for (const t of tiles) for (const l of layersOf(t)) {
    const parts = names.get(l.name) ?? [];
    // places are counted in steps of the layer's own grid (4096 in every file): two different grids can't be put together
    if (parts.length && parts[0].extent !== l.extent) throw new Error(`power grid files with different tile grids: ${parts[0].extent}, ${l.extent}`);
    names.set(l.name, [...parts, l]);
  }
  const enc = new TextEncoder(), tile = new Out(), layer = new Out(), one = new Out(), tags = new Out();
  names.forEach((parts) => {
    const keys = new Map<string, number>(), values = new Map<string, number>(), valueBytes: Uint8Array[] = [];
    layer.clear().varint(120).varint(parts[0].version).field(10, enc.encode(parts[0].name));
    for (const p of parts) {
      const key = p.keys.map((k) => { let i = keys.get(k); if (i === undefined) keys.set(k, (i = keys.size)); return i; });
      const value = p.values.map((v) => {
        const k = String.fromCharCode(...Array.from(v.subarray(0, 4096))) + (v.length > 4096 ? `#${values.size}` : "");
        let i = values.get(k);
        if (i === undefined) { values.set(k, (i = values.size)); valueBytes.push(v); }
        return i;
      });
      for (const f of p.features) layer.field(18, repoint(f, key, value, one, tags));
    }
    keys.forEach((_i, k) => layer.field(26, enc.encode(k)));
    for (const v of valueBytes) layer.field(34, v);
    layer.varint(40).varint(parts[0].extent);
    tile.field(26, layer.view());
  });
  return tile.done();
}
