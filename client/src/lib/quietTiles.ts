// QUIET TILES — before each frame MapLibre asks every tile of every source whether it has something new for the graphics chip.
//
// MEASURED (owner's PC, every layer on, 2026-12-28): 1.3 ms of a frame's 17.7, and the answer is no for nearly all of them: a
// tile is sent once, when it lands or when a feature in it is highlighted. Most of the time went into listing each source's
// tiles afresh, walking each tile's parts by name, and making empty lists for "which features changed" per source.
//
// Here the parts of a tile are listed once, a source whose tiles have nothing left to send is passed over until one
// of them gets new data or a highlight (tileNews.ts), and only a tile with something to send goes MapLibre's own way (tile.upload,
// tile.prepare). The same things are sent, in the same frame, in the same order.
//
// Hermetic. `npx tsx --test client/src/lib/quietTiles.test.ts`.

import { newsOf } from "./tileNews.ts";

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
  const parts = partsOf(), calm = new WeakMap<object, number>(); // a source's list of tiles, and the news when nothing of it was left to send
  const quiet = function (this: Manager, context: unknown): void {
    const state = this._state, tiles = this._inViewTiles?._tiles, images = this.map?.style.imageManager;
    if (!state?.stateChanges || !state.deletedStates || !tiles || !images?.updatedImages) { (stock as (c: unknown) => void).call(this, context); return; }
    this._source?.prepare?.();
    const list = this._inViewTiles?.getAllTiles?.() ?? Object.values(tiles), news = newsOf.get(list), now = news?.sure ? news.parts : -1;
    const changes = any(state.stateChanges) || any(state.deletedStates), patched = any(images.updatedImages);
    if (changes) state.coalesceChanges(this._inViewTiles, this.map?.painter ?? null);
    else if (now >= 0 && !patched && calm.get(list) === now) return;
    let rest = !changes; // is there nothing left that this frame or the next has to look at?
    for (let i = 0; i < list.length; i++) {
      const t = list[i], atlas = t.imageAtlas;
      let send = !!t.glyphAtlasImage || (!!atlas && !atlas.uploaded);
      if (!send && t.buckets) for (const b of parts(t)) if (waits(b)) { send = true; break; }
      if (send) { t.upload(context); rest = false; }
      // a moving picture among its icons, or one that was changed
      if (atlas && (!atlas.haveRenderCallbacks || atlas.haveRenderCallbacks.length)) { t.prepare(images); rest = false; }
      else if (atlas && any(images.updatedImages)) t.prepare(images);
    }
    if (rest) calm.set(list, now);
  };
  proto.prepare = quiet;
  proto.__vtQuiet = true;
  return () => { if (proto.prepare === quiet) proto.prepare = stock; delete proto.__vtQuiet; };
}
