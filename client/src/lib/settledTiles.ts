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
// it is skipped. In every other case MapLibre does what it always did.
//
// It reads MapLibre internals, pinned by settledTiles.test.ts; if one is missing the
// map behaves as stock.

type Restore = () => void;
const none: Restore = () => undefined;

interface Id { key: string }
interface Tile { hasData(): boolean; holdingForSymbolFade(): boolean }
interface Source { type: string; tileID?: unknown; hasTile?: (id: Id) => boolean; tileSize: number; minzoom: number; maxzoom: number; roundZoom?: boolean; reparseOverscaled?: boolean; calculateTileZoom?: unknown }
export interface Manager {
  used?: boolean; usedForTerrain?: boolean; _sourceLoaded?: boolean; _paused?: boolean; _updated?: boolean;
  transform?: unknown; terrain?: unknown; map?: { _zoomLevelsToOverscale?: number; } | null;
  _source: Source;
  _inViewTiles: { getTileById(key: string): Tile | undefined; getAllIds(): string[] };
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

/** Call after the other changes to `style._updateSources`. Returns undo and a count. */
export function installSettledTiles(map: unknown): { stats(): { skipped: number; walked: number }; undo: Restore } {
  const style = (map as { style?: Style } | null)?.style, before = style?._updateSources;
  let skipped = 0, walked = 0;
  const stats = () => ({ skipped, walked });
  if (!style || typeof before !== "function") return { stats, undo: none };
  let walks: Map<string, Id[]> | null = null, ids = new Map<unknown, number>(), undoClass: Restore | null = null;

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
      }
      walked++;
      if (known) return stock.call(this, transform, terrain);
      // MapLibre shows each tile of the walk to `hasTile`, in order
      const seen: Id[] = [], own = Object.prototype.hasOwnProperty.call(s, "hasTile"), has = s.hasTile;
      s.hasTile = (id) => { seen.push(id); return has ? has.call(s, id) : true; };
      try { stock.call(this, transform, terrain); walks.set(key, seen); } finally { if (own) s.hasTile = has; else delete s.hasTile; }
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
