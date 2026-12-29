// settledTiles — a layer that has everything the view needs does nothing that frame.
//
// WHY (owner on a call, 2026-12-28: "if they're static and they don't move, then why
// redraw them?"; "all 200, 300 layers on"). While the camera moves, MapLibre goes
// through every source on every frame: it walks the tile tree for the tiles in view,
// makes a list of what to keep, and compares that with what it has. Nearly always the
// answer is that nothing changes. With 70 layers this is 7 of 30 ms a frame, and with
// 300 it is held to a budget, so that a layer waits several frames for its turn.
//
// WHAT THIS DOES, for sources made of points, lines and areas, inside one round of
// updates (one camera). Sources cut the same way (tile size, first and last level)
// share one walk. And where the tiles in view are exactly the ones the source has,
// all of them loaded and none fading out, MapLibre's own work would change nothing:
// it is skipped. So is the work of a source that still waits for tiles, when nothing
// has come or gone since MapLibre last went through it: what it keeps follows from
// the tiles in view, the tiles it has and whether each has loaded, and those are the
// same. In every other case MapLibre does what it always did.
//
// It reads MapLibre internals, pinned by settledTiles.test.ts; if one is missing the
// map behaves as stock.

type Restore = () => void;
const none: Restore = () => undefined;

interface Id { key: string }
interface Tile { state?: string; hasData(): boolean; holdingForSymbolFade(): boolean }
interface Source { type: string; tileID?: unknown; hasTile?: (id: Id) => boolean; tileSize: number; minzoom: number; maxzoom: number; roundZoom?: boolean; reparseOverscaled?: boolean; calculateTileZoom?: unknown }
export interface Manager {
  used?: boolean; usedForTerrain?: boolean; _sourceLoaded?: boolean; _paused?: boolean; _updated?: boolean;
  transform?: unknown; terrain?: unknown; map?: { _zoomLevelsToOverscale?: number; } | null;
  _source: Source;
  _inViewTiles: { getTileById(key: string): Tile | undefined; getAllIds(): string[] };
  _outOfViewCache?: { order?: string[] };
  update(transform: unknown, terrain?: unknown): void;
  updateCacheSize(transform: unknown): void;
  handleWrapJump(lng: number): void;
}
interface Style { tileManagers?: Record<string, Manager>; _updateSources?: (transform: unknown) => unknown }

/** All that MapLibre's walk is told about a source. */
function cut(tm: Manager, terrain: unknown, ids: Map<unknown, number>): string {
  const s = tm._source, over = s.type === "vector" ? tm.map?._zoomLevelsToOverscale : undefined; // these stop that many levels before the map's own last
  const of = (o: unknown) => { let n = ids.get(o); if (n === undefined) ids.set(o, n = ids.size); return n; };
  return `${s.tileSize},${s.minzoom},${over === undefined ? s.maxzoom : `-${over}`},${!!s.roundZoom},${!!s.reparseOverscaled},${of(s.calculateTileZoom)},${of(terrain)}`;
}

/** Whether MapLibre would find this source has all of `ideal` and nothing else. */
function settled(tm: Manager, ideal: readonly Id[]): boolean {
  const view = tm._inViewTiles, has = tm._source.hasTile;
  let n = 0;
  for (const id of ideal) {
    if (has && !has.call(tm._source, id)) continue;
    const t = view.getTileById(id.key);
    if (!t || !t.hasData() || t.holdingForSymbolFade()) return false;
    n++;
  }
  return view.getAllIds().length === n;
}

/** What a source had when MapLibre last went through it, still waiting for tiles. */
interface Wait { ideal: readonly Id[]; wanted: string; levels: string; cache: string; source: Source; ids: string[]; tiles: Tile[]; states: (string | undefined)[] }

/** the map's level for a source, rounded both ways (which one counts is the source's own affair) */
function levels(transform: unknown, s: Source): string {
  const t = transform as { zoom: number; tileSize: number }, z = t.zoom + Math.log2(t.tileSize / s.tileSize);
  return `${Math.floor(z)},${Math.round(z)}`;
}
/** which of the tiles in view the source says it has: a region's file, or wideTiles.ts passing a level over for now */
const wants = (s: Source, ideal: readonly Id[]) => { let w = ""; if (s.hasTile) for (const id of ideal) w += s.hasTile(id) ? "1" : "0"; return w; };
const sameIds = (a: readonly Id[], b: readonly Id[]) => a === b || (a.length === b.length && a.every((x, i) => x.key === b[i].key));

/** what waits in the source's cache may stand in for a missing tile (wideTiles.ts) */
const cached = (tm: Manager) => { const o = tm._outOfViewCache?.order; return o ? `${o.length},${o[0]},${o[o.length - 1]}` : ""; };

/** null when one wasn't asked for yet (wideTiles.ts: on the way out) */
function waitOf(tm: Manager, ideal: readonly Id[], at: string): Wait | null {
  const ids = tm._inViewTiles.getAllIds(), tiles: Tile[] = [], states: (string | undefined)[] = [];
  for (const id of ids) {
    const t = tm._inViewTiles.getTileById(id);
    if (!t || t.state === undefined) return null;
    tiles.push(t); states.push(t.state);
  }
  const wanted = wants(tm._source, ideal);
  if (ideal.some((id, i) => wanted[i] !== "0" && !tm._inViewTiles.getTileById(id.key))) return null;
  return { ideal, wanted, levels: at, cache: cached(tm), source: tm._source, ids, tiles, states };
}
function stillWaiting(tm: Manager, w: Wait, ideal: readonly Id[], at: string): boolean {
  if (w.source !== tm._source || w.levels !== at || w.cache !== cached(tm) || !sameIds(w.ideal, ideal) || w.wanted !== wants(tm._source, ideal)) return false;
  const ids = tm._inViewTiles.getAllIds();
  if (ids.length !== w.ids.length) return false;
  for (let i = 0; i < ids.length; i++) {
    const t = w.tiles[i];
    if (ids[i] !== w.ids[i] || tm._inViewTiles.getTileById(ids[i]) !== t || t.state !== w.states[i] || t.holdingForSymbolFade()) return false; // a fade ends by the clock
  }
  return true;
}

/** Call after the other changes to `style._updateSources`. Returns undo and a count. */
export function installSettledTiles(map: unknown): { stats(): { skipped: number; waited: number; walked: number }; undo: Restore } {
  const style = (map as { style?: Style } | null)?.style, before = style?._updateSources;
  let skipped = 0, waited = 0, walked = 0;
  const stats = () => ({ skipped, waited, walked });
  if (!style || typeof before !== "function") return { stats, undo: none };
  let walks: Map<string, Id[]> | null = null, ids = new Map<unknown, number>(), undoClass: Restore | null = null;
  const waits = new WeakMap<Manager, Wait>();

  const patch = (one: Manager): Restore => {
    const proto = Object.getPrototypeOf(one) as Manager, stock = proto.update;
    if (typeof stock !== "function" || typeof proto.updateCacheSize !== "function" || typeof proto.handleWrapJump !== "function"
      || typeof one._inViewTiles?.getTileById !== "function" || typeof one._inViewTiles.getAllIds !== "function") return none;
    const update = function (this: Manager, transform: unknown, terrain?: unknown): void {
      const s = this._source;
      if (!walks || !this._sourceLoaded || this._paused || !this.used || this.usedForTerrain || s.tileID || (s.type !== "vector" && s.type !== "geojson")) return stock.call(this, transform, terrain);
      const key = cut(this, terrain, ids), known = walks.get(key);
      if (known && this._updated) {
        // what comes before the walk; it can rename the tiles (once round the world)
        this.transform = transform; this.terrain = terrain;
        this.updateCacheSize(transform);
        this.handleWrapJump((transform as { center: { lng: number } }).center.lng);
        if (settled(this, known)) { skipped++; return; }
        const w = waits.get(this);
        if (w && stillWaiting(this, w, known, levels(transform, s))) { waited++; return; }
      }
      walked++;
      const after = (ideal: readonly Id[]) => { const w = waitOf(this, ideal, levels(transform, s)); if (w) waits.set(this, w); else waits.delete(this); };
      if (known) { stock.call(this, transform, terrain); return after(known); }
      // MapLibre shows each tile of the walk to `hasTile`, in order
      const seen: Id[] = [], own = Object.prototype.hasOwnProperty.call(s, "hasTile"), has = s.hasTile;
      s.hasTile = (id) => { seen.push(id); return has ? has.call(s, id) : true; };
      try { stock.call(this, transform, terrain); walks.set(key, seen); } finally { if (own) s.hasTile = has; else delete s.hasTile; }
      after(seen);
    };
    proto.update = update;
    return () => { if (proto.update === update) proto.update = stock; };
  };

  const round = function (this: unknown, transform: unknown): unknown {
    if (!undoClass) { const one = Object.values(style.tileManagers ?? {})[0]; if (one) undoClass = patch(one); }
    walks = new Map(); ids = new Map();
    try { return before.call(this, transform); } finally { walks = null; }
  };
  const own = Object.prototype.hasOwnProperty.call(style, "_updateSources");
  style._updateSources = round;
  return {
    stats,
    undo: () => {
      undoClass?.(); undoClass = none;
      if (style._updateSources !== round) return;
      if (own) style._updateSources = before; else delete style._updateSources;
    },
  };
}
