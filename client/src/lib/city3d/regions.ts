// WHOLE COUNTRIES of 3D tiles, kept in the tiles bucket and served by this site (server/cityTiles.ts). A country's list
// of tiles is megabytes, so it comes in zoom-9 pieces: nothing is asked for until the camera is inside the country's box,
// then only the pieces around it. A country that is not built yet answers 404: that is not an error, and nothing shows.
//
// index_parts.json: { z: 9, parts: { "x_y": [file, tiles, bytes] } }   a piece: { tiles: same as index.json }
import type { City } from "./kits.ts";
import type { GridIndex } from "./worldGrid.ts";

/** box: z15 tiles, west, north, east, south, all included */
export interface Region { id: string; base: string; box: readonly [number, number, number, number]; about: string }
export const REGIONS: readonly Region[] = [{
  id: "nl", base: "/tiles-r2/city3d/nl/", box: [16_670, 10_560, 17_052, 11_020],
  about: "The Netherlands. Building shapes, roofs and heights: 3DBAG by tudelft3d and 3DGI. Roof photos: Beeldmateriaal.nl. Trees and ground: AHN laser scan. Wall colors and windows are estimated. Detail adjusts to this device.",
}];

const OPEN = "Outlines, heights and setbacks: Overture Maps, mostly from OpenStreetMap contributors. Wall colors are the source's where it gives them, else estimated. Windows are estimated. Roof color: the map's own aerial photo. Detail adjusts to this device.";
/** Places built from open outlines and served with the site (scripts/city3d/open_buildings.py): what the settings row says there. */
export const PLACES: readonly (Pick<Region, "box" | "about"> & { city: City })[] = [
  { city: "ny", box: [9645, 12_300, 9657, 12_324], about: `New York. ${OPEN} Trees: USGS laser scan, 2013 to 2014, public domain.` },
  { city: "london", box: [16_364, 10_889, 16_385, 10_902], about: `London. About half the heights are typical ones for the area, not measured. ${OPEN}` },
];
const placeAt = (x: number, y: number) => PLACES.find(({ box: [w, n, e, s] }) => x >= w && x <= e && y >= n && y <= s);
export function placeAbout(x: number, y: number): string { return placeAt(x, y)?.about ?? ""; }
/** whose building types stand here (kits.ts) */
export function cityAt(x: number, y: number): City { return placeAt(x, y)?.city ?? ""; }

const CELL = 64, KEEP = 9, RETRY_MS = 30_000, ABSENT_MS = 600_000;
type Tiles = GridIndex["tiles"];
interface Piece { keys: string[]; used: number }

export function regionAt(x: number, y: number, regions: readonly Region[] = REGIONS): Region | null {
  return regions.find(({ box: [w, n, e, s] }) => x >= w && x <= e && y >= n && y <= s) ?? null;
}

/** Puts the tiles around the camera into `into`, and takes far ones out again. */
export class RegionTiles {
  private readonly parts = new Map<string, Record<string, [string, number, number]>>();
  private readonly pieces = new Map<string, Piece>();
  private readonly waitUntil = new Map<string, number>();
  private readonly ctl = new AbortController();
  private readonly into: Tiles;
  private readonly regions: readonly Region[];
  private readonly get: typeof fetch;
  private asking = false;

  constructor(into: Tiles, regions: readonly Region[] = REGIONS, get: typeof fetch = (u, o) => fetch(u, o)) { this.into = into; this.regions = regions; this.get = get; }

  /** The region at this z15 tile, once its list is known. */
  here(x: number, y: number): Region | null { const r = regionAt(x, y, this.regions); return r && this.parts.has(r.id) ? r : null; }

  /** One step: asks for at most one file. Throws only for a real failure, never for a country that is not there yet. */
  async step(x: number, y: number, reach: number, now: number): Promise<void> {
    if (this.asking || this.ctl.signal.aborted) return;
    const r = regionAt(x, y, this.regions);
    if (!r) return;
    const parts = this.parts.get(r.id), want: string[] = [];
    if (parts) for (let b = Math.floor((y - reach) / CELL); b <= Math.floor((y + reach) / CELL); b++) for (let a = Math.floor((x - reach) / CELL); a <= Math.floor((x + reach) / CELL); a++) {
      const id = `${r.id}/${a}_${b}`, held = this.pieces.get(id);
      if (held) held.used = now; else if (parts[`${a}_${b}`]) want.push(id);
    }
    const id = parts ? want.find((k) => now >= (this.waitUntil.get(k) ?? 0)) : now >= (this.waitUntil.get(r.id) ?? 0) ? r.id : undefined;
    if (!id) return;
    this.asking = true;
    this.waitUntil.set(id, now + RETRY_MS);
    try {
      const file = parts ? parts[id.slice(r.id.length + 1)][0] : "index_parts.json", res = await this.get(r.base + file, { signal: this.ctl.signal });
      if (!parts && res.status === 404) { this.waitUntil.set(id, now + ABSENT_MS); return; }
      if (!res.ok) throw new Error(`${res.status}`);
      const j = await res.json();
      if (this.ctl.signal.aborted) return;
      if (!parts) { this.parts.set(r.id, j.parts); return; }
      const keys = Object.keys(j.tiles as Tiles);
      for (const k of keys) this.into[k] = Object.fromEntries(Object.entries(j.tiles[k] as Tiles[string]).map(([kind, f]) => [kind, [r.base + f![0], f![1], f![2]]]));
      this.pieces.set(id, { keys, used: now });
      for (const [k, p] of [...this.pieces].sort((a, b) => a[1].used - b[1].used).slice(0, Math.max(0, this.pieces.size - KEEP))) { for (const t of p.keys) delete this.into[t]; this.pieces.delete(k); }
    } catch (e) { if (!this.ctl.signal.aborted) throw e; } finally { this.asking = false; }
  }

  dispose(): void { this.ctl.abort(); }
}
