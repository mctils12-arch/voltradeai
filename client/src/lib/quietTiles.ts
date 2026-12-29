// QUIET TILES — before each frame MapLibre asks every tile of every source whether it has something new for the graphics chip.
//
// MEASURED (owner's PC, every layer on, 2026-12-28): 1.3 ms of a frame's 17.7, and the answer is no for nearly all of them: a
// tile is sent once, when it lands or when a feature in it is highlighted. Most of the time went into listing each source's
// tiles afresh, walking each tile's parts by name, and making empty lists for "which features changed" per source.
//
// Here the parts of a tile are listed once, a tile found with nothing left to send isn't looked through again while it keeps
// its parts (new data comes as new parts, a highlight through the source's list of changes), and only a tile with something to send goes MapLibre's own way (tile.upload,
// tile.prepare). The same things are sent, in the same frame, in the same order.
//
// Hermetic. `npx tsx --test client/src/lib/quietTiles.test.ts`.

interface Programs { needsUpload?: boolean }
interface Bucket { uploaded?: boolean; programConfigurations?: Programs; text?: { programConfigurations: Programs }; icon?: { programConfigurations: Programs }; uploadPending?(): boolean }
interface Atlas { uploaded?: boolean; haveRenderCallbacks?: string[] }
export interface QuietTile { buckets?: Record<string, Bucket>; imageAtlas?: Atlas | null; glyphAtlasImage?: object | null; upload(context: unknown): void; prepare(images: unknown): void }
interface State { stateChanges?: object; deletedStates?: object; coalesceChanges(tiles: unknown, painter: unknown): void }
interface Manager {
  _source?: { prepare?(): void }; _state?: State; map?: { painter?: unknown; style: { imageManager: { updatedImages?: object } } };
  _inViewTiles?: { _tiles?: Record<string, QuietTile>; getAllTiles?(): QuietTile[] };
  prepare?(context: unknown): void; __vtQuiet?: true;
}

const any = (o: object): boolean => { for (const _ in o) return true; return false; };

/** what each tile's parts are; the object they are in is replaced whenever they change */
function partsOf(): (t: QuietTile) => readonly Bucket[] {
  const lists = new WeakMap<object, readonly Bucket[]>();
  return (t) => {
    const b = t.buckets as object;
    let l = lists.get(b);
    if (!l) {
      l = Object.values(t.buckets as Record<string, Bucket>);
      if (l.length) lists.set(b, l); // an empty one may still be filled
    }
    return l;
  };
}
const waits = (b: Bucket): boolean => {
  if (b.uploaded !== true) return true;
  if (b.programConfigurations) return b.programConfigurations.needsUpload !== false;
  if (b.text && b.icon) return b.text.programConfigurations.needsUpload !== false || b.icon.programConfigurations.needsUpload !== false;
  return b.uploadPending ? b.uploadPending() : true; // a kind of its own: asked its own way
};

/** Patch the class of MapLibre's tile managers; `manager` is any one of them. */
export function quietTiles(manager: object | null | undefined): () => void {
  const none = () => undefined;
  if (!manager) return none;
  const proto = Object.getPrototypeOf(manager) as Manager, stock = proto.prepare;
  const one = manager as Manager;
  if (typeof stock !== "function" || proto.__vtQuiet || !one._inViewTiles?._tiles || typeof one._state?.coalesceChanges !== "function"
    || !one._state.stateChanges || !one._state.deletedStates) return none;
  const parts = partsOf(), calm = new WeakMap<object, (object | undefined)[]>();
  const quiet = function (this: Manager, context: unknown): void {
    const state = this._state, tiles = this._inViewTiles?._tiles, images = this.map?.style.imageManager;
    if (!state?.stateChanges || !state.deletedStates || !tiles || !images?.updatedImages) { (stock as (c: unknown) => void).call(this, context); return; }
    this._source?.prepare?.();
    const list = this._inViewTiles?.getAllTiles?.() ?? Object.values(tiles);
    let sent = calm.get(list); // the parts each tile had when nothing of it was left to send
    if (any(state.stateChanges) || any(state.deletedStates)) { state.coalesceChanges(this._inViewTiles, this.map?.painter ?? null); sent = undefined; }
    if (!sent) calm.set(list, sent = []);
    let changed = any(images.updatedImages);
    for (let i = 0; i < list.length; i++) {
      const t = list[i], atlas = t.imageAtlas;
      if (t.buckets && t.buckets === sent[i] && !t.glyphAtlasImage && (!atlas || (atlas.uploaded && !changed && atlas.haveRenderCallbacks && !atlas.haveRenderCallbacks.length))) continue;
      let send = !!t.glyphAtlasImage || (!!atlas && !atlas.uploaded);
      if (!send && t.buckets) for (const b of parts(t)) if (waits(b)) { send = true; break; }
      if (send) t.upload(context); else if (t.buckets && parts(t).length) sent[i] = t.buckets;
      // a moving picture among its icons, or one that was changed
      if (atlas && (!atlas.haveRenderCallbacks || atlas.haveRenderCallbacks.length || any(images.updatedImages))) { t.prepare(images); changed = any(images.updatedImages); }
    }
  };
  proto.prepare = quiet;
  proto.__vtQuiet = true;
  return () => { if (proto.prepare === quiet) proto.prepare = stock; delete proto.__vtQuiet; };
}
