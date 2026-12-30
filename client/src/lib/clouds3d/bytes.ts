// bytes - reading NOAA's open weather files straight from their public store.
//
// The browser asks Amazon's copy (NOAA Open Data Dissemination, public domain)
// for exactly the bytes it needs, so our own server does no work and holds no
// memory for this layer. Pure except for the fetch that is passed in.

export type FetchLike = (url: string, init?: { headers?: Record<string, string>; signal?: AbortSignal }) => Promise<Response>;

export interface Stored { key: string; size: number }

/** The files under a prefix, by name (one page of the store's own XML listing: 1,000 at most). */
export async function listStore(host: string, prefix: string, get: FetchLike): Promise<Stored[]> {
  const r = await get(`${host}/?list-type=2&prefix=${encodeURIComponent(prefix)}`);
  if (!r.ok) throw new Error(`listing ${prefix}: HTTP ${r.status}`);
  const xml = await r.text(), out: Stored[] = [];
  for (const m of xml.matchAll(/<Contents>.*?<Key>([^<]+)<\/Key>.*?<Size>(\d+)<\/Size>.*?<\/Contents>/gs)) out.push({ key: m[1], size: Number(m[2]) });
  return out;
}

/** Bytes [start, end) of a file. A server that answers with the whole file instead is refused before it is read. */
export async function readRange(url: string, start: number, end: number, get: FetchLike): Promise<Uint8Array> {
  const r = await get(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
  if (r.status !== 206) { void r.body?.cancel().catch(() => undefined); throw new Error(`reading ${url.split("/").pop()}: HTTP ${r.status}`); }
  return new Uint8Array(await r.arrayBuffer());
}

/** zlib or gzip bytes, unpacked by the browser's own code. */
export async function inflate(b: Uint8Array, kind: "deflate" | "gzip"): Promise<Uint8Array> {
  const s = new Blob([b as unknown as BlobPart]).stream().pipeThrough(new DecompressionStream(kind));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

/** Runs jobs a few at a time (a store is not flooded, a phone's memory neither); the first failure stops the rest. */
export async function pool<T, R>(items: readonly T[], width: number, job: (item: T, i: number) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0, failed = false;
  await Promise.all(Array.from({ length: Math.min(width, items.length) }, async () => {
    while (next < items.length && !failed) {
      const i = next++;
      try { out[i] = await job(items[i], i); } catch (e) { failed = true; throw e; }
    }
  }));
  return out;
}
