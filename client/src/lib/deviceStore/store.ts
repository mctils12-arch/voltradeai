// deviceStore/store.ts — a size-limited store of map files on the visitor's
// device, on top of the browser's Cache Storage.
//
// Cache Storage has no size limit of its own and no "least recently used". So
// the store keeps TWO boxes, the current one and the one before it:
//   - a new file goes into the current box;
//   - a file found in the older box is copied forward when it is used;
//   - when the current box holds half the limit, the older box is thrown away
//     whole and the current one takes its place.
// So the total never passes the limit by more than one file, whatever was used
// recently stays, and no per-file index has to be kept in step.
//
// The byte counts are written beside the boxes. A worker the browser stops
// mid-session loses at most the last few counts (FLUSH_EVERY files), which only
// delays the next swap.

export interface CacheLike {
  match(key: string, opts?: { ignoreVary?: boolean }): Promise<Response | undefined>;
  put(key: string, res: Response): Promise<void>;
}
export interface CachesLike {
  open(name: string): Promise<CacheLike>;
  delete(name: string): Promise<boolean>;
  keys(): Promise<string[]>;
}

export const BOX_PREFIX = "vt-map-";
export const META_BOX = "vt-mapmeta";
const META_KEY = "https://device-store.invalid/meta";
const FLUSH_EVERY = 16;

/** one file may be at most this large (the largest whole file kept is 5 MB) */
export const MAX_FILE_BYTES = 12 * 1024 * 1024;
export const MAX_BUDGET = 512 * 1024 * 1024;
export const MIN_BUDGET = 48 * 1024 * 1024;

/** A tenth of what the browser offers this site, within fixed bounds. */
export function budgetFor(quota: number | undefined): number {
  if (!quota || !Number.isFinite(quota) || quota <= 0) return 128 * 1024 * 1024;
  return Math.round(Math.min(MAX_BUDGET, Math.max(Math.min(MIN_BUDGET, quota / 3), quota / 10)));
}

export interface StoreStats { bytes: number; budget: number; hits: number; misses: number; bytesServed: number }

/** headers worth keeping with a file */
const KEPT = ["content-type", "etag"] as const;

export class DeviceStore {
  private gen = 1;
  private cur = 0;
  private prev = 0;
  private sinceFlush = 0;
  private ready: Promise<void> | null = null;
  private swapping: Promise<void> | null = null;
  /** bumped by clear(): a write that began before it must not land after it */
  private epoch = 0;
  hits = 0; misses = 0; bytesServed = 0;

  constructor(private readonly caches: CachesLike, readonly budget: number) {}

  private init(): Promise<void> {
    return (this.ready ??= (async () => {
      const gens = (await this.caches.keys()).filter((n) => n.startsWith(BOX_PREFIX)).map((n) => Number(n.slice(BOX_PREFIX.length))).filter(Number.isFinite);
      if (gens.length) this.gen = Math.max(...gens);
      // anything older than the previous box is a swap that was cut short
      for (const g of gens) if (g < this.gen - 1) await this.caches.delete(BOX_PREFIX + g);
      const m = await (await this.caches.open(META_BOX)).match(META_KEY);
      const d = m ? await m.json().catch(() => null) as { gen?: number; cur?: number; prev?: number } | null : null;
      if (d && d.gen === this.gen) { this.cur = Number(d.cur) || 0; this.prev = Number(d.prev) || 0; }
      // counts from before a swap that was not written down: the last known size is the older box's
      else if (d && d.gen === this.gen - 1) this.prev = Number(d.cur) || 0;
    })());
  }

  private async flush(): Promise<void> {
    this.sinceFlush = 0;
    const box = await this.caches.open(META_BOX);
    await box.put(META_KEY, new Response(JSON.stringify({ gen: this.gen, cur: this.cur, prev: this.prev })));
  }

  /** The kept answer, or null. A partial file comes back as the partial answer it was. */
  async get(key: string): Promise<{ res: Response; promote: (() => Promise<void>) | null } | null> {
    await this.init();
    const hit = await (await this.caches.open(BOX_PREFIX + this.gen)).match(key, { ignoreVary: true });
    if (hit) return { res: this.served(hit), promote: null };
    if (this.gen > 1) {
      const old = await (await this.caches.open(BOX_PREFIX + (this.gen - 1))).match(key, { ignoreVary: true });
      if (old) {
        const copy = old.clone();
        return { res: this.served(old), promote: () => this.write(key, copy) };
      }
    }
    this.misses++;
    return null;
  }

  private served(r: Response): Response {
    this.hits++;
    this.bytesServed += Number(r.headers.get("content-length")) || 0;
    const cr = r.headers.get("x-vt-content-range");
    if (!cr) return r;
    const h = new Headers(r.headers);
    h.delete("x-vt-content-range");
    h.set("content-range", cr);
    h.set("accept-ranges", "bytes");
    return new Response(r.body, { status: 206, statusText: "Partial Content", headers: h });
  }

  /** Keep a network answer. Refuses anything that is not a complete, plain success. */
  async put(key: string, range: [number, number] | null, res: Response): Promise<boolean> {
    if (res.type === "opaque" || res.type === "error") return false; // unreadable: its size cannot be known
    const epoch = this.epoch;
    let cr: string | null = null;
    if (range) {
      if (res.status !== 206) return false;
      cr = res.headers.get("content-range");
      const m = cr ? /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(cr) : null;
      if (!m || Number(m[1]) !== range[0]) return false;
      const body = await res.arrayBuffer();
      if (body.byteLength !== Number(m[2]) - Number(m[1]) + 1) return false; // cut short
      return this.store(key, body, res.headers, cr, epoch);
    }
    if (res.status !== 200) return false;
    const body = await res.arrayBuffer();
    const said = Number(res.headers.get("content-length"));
    // a compressed answer states its compressed length, so only a plain one can be checked
    if (!res.headers.get("content-encoding") && said > 0 && said !== body.byteLength) return false;
    if (body.byteLength === 0) return false;
    return this.store(key, body, res.headers, null, epoch);
  }

  private async store(key: string, body: ArrayBuffer, from: Headers, cr: string | null, epoch: number): Promise<boolean> {
    if (body.byteLength > MAX_FILE_BYTES || body.byteLength > this.budget / 4) return false;
    if (epoch !== this.epoch) return false;
    const h = new Headers({ "content-length": String(body.byteLength) });
    for (const k of KEPT) { const v = from.get(k); if (v) h.set(k, v); }
    if (cr) h.set("x-vt-content-range", cr);
    await this.write(key, new Response(body, { status: 200, headers: h }));
    return true;
  }

  private async write(key: string, res: Response): Promise<void> {
    await this.init();
    const size = Number(res.headers.get("content-length")) || 0;
    if (this.cur + size > this.budget / 2) await this.swap();
    try {
      await (await this.caches.open(BOX_PREFIX + this.gen)).put(key, res);
      this.cur += size;
    } catch {
      // the device is out of room: give back the older box and go on without this file
      await this.swap().catch(() => {});
      return;
    }
    if (++this.sinceFlush >= FLUSH_EVERY) await this.flush();
  }

  private swap(): Promise<void> {
    return (this.swapping ??= (async () => {
      const dead = this.gen - 1;
      this.gen++;
      this.prev = this.cur;
      this.cur = 0;
      if (dead >= 1) await this.caches.delete(BOX_PREFIX + dead);
      await this.flush();
    })().finally(() => { this.swapping = null; }));
  }

  async stats(): Promise<StoreStats> {
    await this.init();
    return { bytes: this.cur + this.prev, budget: this.budget, hits: this.hits, misses: this.misses, bytesServed: this.bytesServed };
  }

  /** Delete everything kept on the device. */
  async clear(): Promise<void> {
    this.epoch++;
    await this.init();
    for (const n of await this.caches.keys()) if (n.startsWith(BOX_PREFIX) || n === META_BOX) await this.caches.delete(n);
    this.gen = 1; this.cur = 0; this.prev = 0; this.sinceFlush = 0; this.hits = 0; this.misses = 0; this.bytesServed = 0;
  }
}
