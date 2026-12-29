// fieldWorker — fetches NOAA's fields and does all the arithmetic off the page's
// thread: decoding (about 25 ms a field), colour tiles, streak paths, labels.
// One hour's messages are kept in the browser's Cache Storage, so a reload or a
// second visit within the hour downloads nothing.

import { FieldEngine, readField, type PointReading, type TileKind } from "./fieldEngine.ts";
import { fetchFields, fetchStep, gfsPath, type FetchLike, type FieldId, type GfsStep } from "./gfs.ts";
import type { Clearing, FlowTile, Lattice } from "./field.ts";

export type WorkerRequest =
  | { id: number; type: "load"; kind: TileKind; nowMs: number; step: GfsStep | null; host: string | null }
  | { id: number; type: "drop"; kind: TileKind }
  | { id: number; type: "tile"; kind: TileKind; z: number; x: number; y: number; size: number }
  | { id: number; type: "flow"; z: number; x: number; y: number; perSide: number; clear: Clearing[] }
  | { id: number; type: "labels"; lattice: Lattice }
  | { id: number; type: "point"; lon: number; lat: number };

export type WorkerReply =
  | { id: number; ok: false; error: string }
  | { id: number; ok: true; step?: GfsStep; host?: string; image?: ImageBitmap | null; flow?: FlowTile | null; points?: PointReading[]; point?: PointReading };

const CACHE = "vt-gfs-v1";
const FIELDS: Record<TileKind, FieldId[]> = { wind: ["u10", "v10"], temp: ["t2"] };
const cacheKey = (step: GfsStep, f: FieldId) => `https://vt.invalid${gfsPath(step)}/${f}`;

async function openCache(): Promise<Cache | null> {
  // private windows and some embedded browsers refuse storage: the layer then just downloads again
  try { return typeof caches === "undefined" ? null : await caches.open(CACHE); } catch (e) { console.warn("[weather] no cache storage:", e); return null; }
}

async function fromCache(cache: Cache | null, step: GfsStep, fields: FieldId[]): Promise<Record<string, ArrayBuffer> | null> {
  if (!cache) return null;
  const out: Record<string, ArrayBuffer> = {};
  for (const f of fields) {
    const hit = await cache.match(cacheKey(step, f));
    if (!hit) return null;
    out[f] = await hit.arrayBuffer();
  }
  return out;
}

/** keep this hour's messages, drop every other hour's */
async function store(cache: Cache | null, step: GfsStep, bytes: Record<string, ArrayBuffer>): Promise<void> {
  if (!cache) return;
  try {
    const keep = `https://vt.invalid${gfsPath(step)}/`;
    for (const k of await cache.keys()) if (!k.url.startsWith(keep)) await cache.delete(k);
    for (const f of Object.keys(bytes)) await cache.put(cacheKey(step, f as FieldId), new Response(bytes[f]));
  } catch (e) { console.warn("[weather] this hour was not cached:", e); }
}

async function load(engine: FieldEngine, m: Extract<WorkerRequest, { type: "load" }>): Promise<{ step: GfsStep; host: string }> {
  const fields = FIELDS[m.kind], cache = await openCache();
  const doFetch: FetchLike = (url, init) => fetch(url, init);
  let step = m.step, host = m.host, bytes: Record<string, ArrayBuffer> | null = null;
  // the other layer already picked an hour and a run: use the same one, so both describe one moment
  if (step && host) bytes = await fromCache(cache, step, fields) ?? await fetchFields(host, step, fields, doFetch).catch(() => null);
  if (!bytes) {
    const got = await fetchStep(fields, m.nowMs, doFetch, (s) => fromCache(cache, s, fields));
    step = got.step; host = got.host; bytes = got.bytes;
  }
  const grids = fields.map((f) => readField(f, bytes![f], step!));
  if (m.kind === "wind") engine.setWind(grids[0], grids[1]); else engine.setTemp(grids[0]);
  await store(cache, step!, bytes);
  return { step: step!, host: host! };
}

async function answer(engine: FieldEngine, m: WorkerRequest): Promise<{ reply: WorkerReply; transfer: Transferable[] }> {
  switch (m.type) {
    case "load": return { reply: { id: m.id, ok: true, ...(await load(engine, m)) }, transfer: [] };
    case "drop": engine.drop(m.kind); return { reply: { id: m.id, ok: true }, transfer: [] };
    case "tile": {
      const px = engine.tile(m.kind, m.z, m.x, m.y, m.size);
      if (!px) return { reply: { id: m.id, ok: true, image: null }, transfer: [] };
      const image = await createImageBitmap(new ImageData(px, m.size, m.size));
      return { reply: { id: m.id, ok: true, image }, transfer: [image] };
    }
    case "flow": {
      const flow = engine.flow(m.z, m.x, m.y, m.perSide, m.clear);
      return { reply: { id: m.id, ok: true, flow }, transfer: flow ? [flow.data.buffer, flow.seeds.buffer] : [] };
    }
    case "labels": return { reply: { id: m.id, ok: true, points: engine.labels(m.lattice) }, transfer: [] };
    case "point": return { reply: { id: m.id, ok: true, point: engine.at(m.lon, m.lat) }, transfer: [] };
  }
}

interface WorkerScope { onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null; postMessage(m: WorkerReply, t: Transferable[]): void }

export function installWorker(scope: WorkerScope): void {
  const engine = new FieldEngine();
  scope.onmessage = (e) => {
    const m = e.data;
    answer(engine, m).then(
      ({ reply, transfer }) => scope.postMessage(reply, transfer),
      (err) => scope.postMessage({ id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) }, []),
    );
  };
}

// a dedicated worker has no `window`; node tests import this file without installing it
if (typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope !== "undefined") installWorker(globalThis as unknown as WorkerScope);
