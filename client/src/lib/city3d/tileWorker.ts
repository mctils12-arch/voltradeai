// Unpacks a tile and builds its walls or its trees away from the page: 70 to 160 ms of work for a tile of towers, which the map
// felt as a stop each time one arrived.
import type { City } from "./kits.ts";
import { gunzip, type MeshTile } from "./meshTile.ts";
import { buildAnyMesh } from "./solidTile.ts";
import { growTrees, gzip, parseTrees, type TreePhoto } from "./treeTile.ts";

export type TileJob = { walls: ArrayBuffer; city: City } | { trees: ArrayBuffer; exag: number; photo?: TreePhoto };
export type TileDone = MeshTile | { spz: Uint8Array; unitsPerM: number };
export type TileAsk = { id: number; job: TileJob };
export type TileSaid = { id: number; done: TileDone } | { id: number; error: string };

export async function doTile(job: TileJob): Promise<TileDone> {
  if ("walls" in job) return buildAnyMesh(await gunzip(job.walls), job.city);
  const t = parseTrees(await gunzip(job.trees));
  return { spz: await gzip(growTrees(t, job.exag, job.photo)), unitsPerM: t.unitsPerM };
}
/** the memory behind a result, each piece once: it is handed over, not copied */
export function buffersOf(o: object): ArrayBuffer[] {
  const all = new Set<ArrayBuffer>();
  for (const v of Object.values(o)) if (ArrayBuffer.isView(v)) all.add(v.buffer as ArrayBuffer);
  return [...all];
}

// inert outside a worker (the page imports doTile for when a helper cannot start, and so do the tests)
if (typeof self !== "undefined" && typeof document === "undefined" && typeof self.postMessage === "function") {
  self.onmessage = (e: MessageEvent<TileAsk>) => {
    const { id, job } = e.data, say = (m: TileSaid, give: Transferable[] = []) => (self as unknown as Worker).postMessage(m, give);
    doTile(job).then((done) => say({ id, done }, buffersOf(done)), (err) => say({ id, error: err instanceof Error ? err.message : String(err) }));
  };
}
