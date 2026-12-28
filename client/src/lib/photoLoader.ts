// photoLoader — satellite photo tiles are fetched and unpacked in a worker, many at a time.
//
// WHY (owner 2026-12-28: "make it faster some how not decreasing quality"). A
// photo tile went through MapLibre's image queue as an <img>:
//   1. a place in the queue is given back only when the page gets round to the
//      tile's load event, and each one waits for the frame being drawn, 40 to
//      110 ms on the owner's laptop; so 32 places were mostly waiting, not loading;
//   2. while the camera moves MapLibre cuts the queue from 32 to 8, for all
//      sources together: just when new ground comes into view;
//   3. an <img> is unpacked by the draw call that first uses it, on the page's
//      own thread.
//
// WHAT THIS DOES. The worker keeps PHOTOS_AT_ONCE requests going, moving or not, starts
// the next one itself, and hands over a picture that is ready to use. Same
// address, same bytes, same browser cache: nothing extra is stored.
//
// It goes through MapLibre's own addProtocol. Without a worker, or if a piece
// is missing, tiles load the way they did.

/** Requests at a time. The photo server answers over one shared connection. */
export const PHOTOS_AT_ONCE = 48;
export const PHOTO_SCHEME = "vtphoto";

interface Answer { id: number; image?: ImageBitmap; status?: number; error?: string }
export type PhotoWorkerLike = Pick<Worker, "postMessage" | "onmessage" | "onerror">;
interface Waiting { url: string; ok(image: ImageBitmap): void; no(e: Error): void }

export interface PhotoLoader { get(url: string, signal?: AbortSignal): Promise<ImageBitmap>; readonly dead: boolean }

/** The queue in front of the worker: first come first served, `places` at a time. */
export function createPhotoLoader(worker: PhotoWorkerLike, places = PHOTOS_AT_ONCE): PhotoLoader {
  let next = 1, going = 0, dead = false;
  const all = new Map<number, Waiting>(), queue: number[] = [], sent = new Set<number>();
  const pump = () => {
    while (going < places && queue.length) {
      const id = queue.shift()!, w = all.get(id);
      if (!w) continue; // given up while it waited
      going++; sent.add(id);
      worker.postMessage({ id, url: w.url });
    }
  };
  const finish = (id: number): Waiting | undefined => {
    const w = all.get(id);
    all.delete(id);
    if (sent.delete(id)) going--;
    return w;
  };
  worker.onmessage = (ev: MessageEvent<Answer>) => {
    const { data } = ev;
    const w = finish(data.id);
    pump();
    if (!w) { data.image?.close(); return; }
    if (data.image) w.ok(data.image);
    else w.no(Object.assign(new Error(data.error ?? "photo"), { status: data.status ?? 0 }));
  };
  worker.onerror = () => { // it did not start: whoever waits is told, later tiles go the ordinary way
    dead = true;
    for (const id of [...all.keys()]) finish(id)?.no(Object.assign(new Error("photo worker"), { status: 0 }));
  };
  return {
    get dead() { return dead; },
    get: (url, signal) => new Promise((ok, no) => {
      const id = next++;
      const gone = () => Object.assign(new Error("given up"), { name: "AbortError" });
      if (signal?.aborted) return no(gone());
      all.set(id, { url, ok, no });
      signal?.addEventListener("abort", () => {
        if (!all.has(id)) return;
        if (sent.has(id)) worker.postMessage({ id });
        finish(id);
        no(gone());
        pump();
      }, { once: true });
      queue.push(id);
      pump();
    }),
  };
}

interface MapLibreLike {
  addProtocol(name: string, load: (p: { url: string }, stop: AbortController) => Promise<{ data: ImageBitmap }>): void;
  config?: { MAX_PARALLEL_IMAGE_REQUESTS: number; MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: number };
}
interface SourceLike { tiles?: string[]; loadTile(tile: unknown): Promise<unknown> }

const HTTPS = "https://";

/** Send the photo source's tiles through the worker. Returns undo, or null when it stays as it was. */
export function installPhotoLoader(lib: MapLibreLike | null | undefined, source: unknown, makeWorker: () => PhotoWorkerLike | null): (() => void) | null {
  const src = source as SourceLike | null | undefined, cfg = lib?.config;
  if (!src || typeof src.loadTile !== "function" || typeof lib?.addProtocol !== "function" || !cfg || typeof cfg.MAX_PARALLEL_IMAGE_REQUESTS !== "number") return null;
  let loader: PhotoLoader;
  try { const w = makeWorker(); if (!w) return null; loader = createPhotoLoader(w); } catch { return null; }
  lib.addProtocol(PHOTO_SCHEME, async (p, stop) => ({ data: await loader.get(HTTPS + p.url.slice(PHOTO_SCHEME.length + 3), stop.signal) }));
  // A photo still takes a place in MapLibre's own queue. It brings that place along,
  // so photos never wait there and every other source keeps exactly the places it had.
  const room = (n: 1 | -1) => { cfg.MAX_PARALLEL_IMAGE_REQUESTS += n; cfg.MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME += n; };

  const stock = src.loadTile, own = Object.prototype.hasOwnProperty.call(src, "loadTile");
  let from: string[] | undefined, to: string[] = [];
  const patched = async function (this: unknown, tile: unknown): Promise<unknown> {
    const real = (this ?? src) as SourceLike;
    if (loader.dead || !real.tiles?.every((u) => u.startsWith(HTTPS))) return stock.call(real, tile);
    if (from !== real.tiles) { from = real.tiles; to = from.map((u) => `${PHOTO_SCHEME}://${u.slice(HTTPS.length)}`); }
    // MapLibre reads the address from `this.tiles`; everything else is the source itself
    room(1);
    try { return await stock.call(Object.create(real, { tiles: { value: to } }) as SourceLike, tile); }
    finally { room(-1); }
  };
  src.loadTile = patched;
  return () => { if (src.loadTile !== patched) return; if (own) src.loadTile = stock; else delete (src as Partial<SourceLike>).loadTile; };
}
