// tileNews — a source says when something about its tiles changed, so that nobody has to go and ask every tile.
//
// WHY (2026-12-29; owner: "I should be able to have all the layer on as well and have speed"). In a large window with every
// layer on, 2,600 to 4,300 tiles are in view. Several times a frame each of them was asked whether it shows and whether it has
// something new for the graphics chip. The questions are short, but the tiles lie all over the memory, and going to each costs
// more than the question: 3 to 6 of 35 ms a frame on a map of real data run without a screen, sampled.
//
// WHAT THIS DOES. MapLibre writes these things into a tile in a few places, one assignment each. The tile class gets setters for
// them that also count one up for the source the tile is in. The values are kept beside, and read as before.
//
// `shows`: whether a tile is drawn, or its labels (loaded, faded, held for its labels, its place in the world).
// `parts`: what it is made of (its data, icons and letters).
//
// It reads MapLibre internals, pinned by tileNews.test.ts. Tiles that are not of that class are never counted: `sure` is false,
// and whoever asks goes to every tile as before.

/** Two counts that only go up, and whether they can be relied on. */
export interface News { shows: number; parts: number; sure: boolean }

interface Wired {
  __vtNews?: News | null;
  __vtState: unknown; __vtFadeEnd: unknown; __vtFade: unknown; __vtHeld: unknown; __vtPlace: unknown; __vtBuckets: unknown; __vtIcons: unknown; __vtLetters: unknown;
}
const shows = (t: Wired): void => { if (t.__vtNews) t.__vtNews.shows++; };
const parts = (t: Wired): void => { if (t.__vtNews) t.__vtNews.parts++; };
/** Written out one by one: each stays as quick as a plain field. */
const FIELDS: PropertyDescriptorMap & ThisType<Wired> = {
  state: { get() { return this.__vtState; }, set(v) { if (v !== this.__vtState) { this.__vtState = v; shows(this); } } },
  fadeEndTime: { get() { return this.__vtFadeEnd; }, set(v) { if (v !== this.__vtFadeEnd) { this.__vtFadeEnd = v; shows(this); } } },
  fadeOpacity: { get() { return this.__vtFade; }, set(v) { if (v !== this.__vtFade) { this.__vtFade = v; shows(this); } } },
  symbolFadeHoldUntil: { get() { return this.__vtHeld; }, set(v) { if (v !== this.__vtHeld) { this.__vtHeld = v; shows(this); } } },
  tileID: { get() { return this.__vtPlace; }, set(v) { if (v !== this.__vtPlace) { this.__vtPlace = v; shows(this); } } },
  buckets: { get() { return this.__vtBuckets; }, set(v) { if (v !== this.__vtBuckets) { this.__vtBuckets = v; parts(this); } } },
  imageAtlas: { get() { return this.__vtIcons; }, set(v) { if (v !== this.__vtIcons) { this.__vtIcons = v; parts(this); } } },
  glyphAtlasImage: { get() { return this.__vtLetters; }, set(v) { if (v !== this.__vtLetters) { this.__vtLetters = v; parts(this); } } },
};
const NAMES = Object.keys(FIELDS);
const has = (o: object, name: string): boolean => Object.prototype.hasOwnProperty.call(o, name);

/** MapLibre's own tile class, which these fields are all there is to */
function wireClass(tile: object): boolean {
  const proto = Object.getPrototypeOf(tile) as object;
  if (has(proto, "__vtWired")) return true;
  if (!["isRenderable", "hasData", "holdingForSymbolFade", "loadVectorData", "unloadVectorData"].every((n) => has(proto, n)) || NAMES.some((n) => n in proto)) return false;
  // a highlight given to a tile as it comes changes what it has to send
  const p = proto as { setFeatureState?(this: Wired, ...a: unknown[]): unknown }, light = p.setFeatureState;
  if (typeof light !== "function") return false;
  p.setFeatureState = function (...a) { parts(this); return light.apply(this, a); };
  Object.defineProperties(proto, { ...Object.fromEntries(NAMES.map((n) => [n, { ...FIELDS[n], configurable: true, enumerable: false }])), __vtWired: { value: true } });
  return true;
}
/** `tile` is in the source of `news` from now on. */
export function joins(tile: object, news: News): void {
  if (!wireClass(tile)) { news.sure = false; return; }
  const t = tile as unknown as Record<string, unknown>;
  // a tile made before the class was changed holds the values itself
  if (has(tile, "state")) for (const n of NAMES) if (has(tile, n)) { const v = t[n]; delete t[n]; t[n] = v; }
  (tile as Wired).__vtNews = news;
  news.shows++; news.parts++;
}
export function leaves(tile: object | undefined, news: News): void {
  if (tile && (tile as Wired).__vtNews === news) (tile as Wired).__vtNews = null;
  news.shows++; news.parts++;
}
/** Whose tiles are these? For the lists of tiles that loadedMap.ts hands out. */
export const newsOf = new WeakMap<object, News>();
