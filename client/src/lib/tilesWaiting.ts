// tilesWaiting — "is this layer's data all here?" is answered by one tile that isn't, not by going through all of them.
//
// WHY (owner 2026-12-29: "work on speed fixes for all the layers"). MapLibre tells the page about every tile it asks for,
// gets or gives up, and each time adds whether the whole source is loaded. For that it lists all tiles of the source and
// looks for one that isn't. A fast zoom out in a large window with every layer on asks for hundreds of tiles a frame, so
// the list is made hundreds of times: 6 of the page's 80 ms a frame (2560 x 1440, the site's page run without a screen).
//
// WHAT THIS DOES. The tile found waiting last time is asked first. While it still waits on the map, the answer is no.
// Otherwise the tiles are gone through as before. Same answer, always: it is worked out from the tiles as they are.
//
// It reads MapLibre internals, pinned by the test against the installed source; if one is missing the map behaves as stock.

type Restore = () => void;
const none: Restore = () => undefined;

interface TileLike { state?: string }
interface Manager {
  _sourceErrored?: boolean; _sourceLoaded?: boolean; _updated?: boolean; used?: boolean; usedForTerrain?: boolean;
  _source?: { loaded?(): boolean };
  _inViewTiles?: { _tiles?: Record<string, TileLike | undefined> };
  loaded(): boolean;
}
interface MapLike { style?: { tileManagers?: Record<string, Manager> }; once?(type: string, then: () => void): unknown; off?(type: string, then: () => void): unknown }

const waits = (t: TileLike | undefined): boolean => t !== undefined && t.state !== "loaded" && t.state !== "errored";

/** Patch the class behind one tile manager. Returns undo. */
export function askTheWaitingTileFirst(manager: object | null | undefined): Restore {
  const m = manager as Manager | null | undefined, proto = m && Object.getPrototypeOf(m) as Manager, stock = proto?.loaded;
  if (!m || !proto || typeof stock !== "function" || typeof m._source?.loaded !== "function" || !m._inViewTiles?._tiles || typeof m._updated !== "boolean") return none;
  const last = new WeakMap<Manager, { key: string; tile: TileLike }>();
  const loaded = function (this: Manager): boolean {
    const tiles = this._inViewTiles?._tiles;
    if (!tiles || typeof this._source?.loaded !== "function") return stock.call(this);
    if (this._sourceErrored) return true;
    if (!this._sourceLoaded || !this._source.loaded()) return false;
    if ((this.used !== undefined || this.usedForTerrain !== undefined) && !this.used && !this.usedForTerrain) return true;
    if (!this._updated) return false;
    const l = last.get(this);
    if (l && tiles[l.key] === l.tile && waits(l.tile)) return false;
    for (const key in tiles) if (waits(tiles[key])) { last.set(this, { key, tile: tiles[key]! }); return false; }
    last.delete(this);
    return true;
  };
  proto.loaded = loaded;
  return () => { if (proto.loaded === loaded) proto.loaded = stock; };
}

/** Attach once the map has a source. Returns undo. */
export function installTilesWaiting(map: unknown): Restore {
  const m = map as MapLike | null;
  let undo: Restore | null = null, off = false;
  const attach = () => { const one = Object.values(m?.style?.tileManagers ?? {})[0]; if (!undo && !off && one) undo = askTheWaitingTileFirst(one); };
  attach();
  const type = "sourcedataloading";
  const later = () => { attach(); if (!undo && !off) m?.once?.(type, later); };
  if (!undo) m?.once?.(type, later);
  return () => { off = true; m?.off?.(type, later); undo?.(); undo = null; };
}
