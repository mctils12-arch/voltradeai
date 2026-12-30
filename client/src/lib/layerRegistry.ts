// layerRegistry — the /data layers panel's ONE registry load
// (/api/data/layers), made retryable.
//
// [REPAIR 2026-10-14] The panel's every toggle row comes from this one
// response. It used to be a bare one-shot fetch whose .catch set the list to
// [] for the whole session: one failure at page start (Chrome restoring the
// tab before the network is up, a deploy switching containers, a blip) and
// every layer group silently vanished. The panel went straight from the
// dashboard launchers to CELESTIAL with no error. Meanwhile the map's own
// layers kept polling and recovered, so the page looked alive with its
// controls missing. The human hit this on startup. Now any failure (network
// error, non-2xx, non-JSON, empty list) THROWS, so runResilientLoad retries
// it with backoff. The panel says it is retrying instead of rendering
// nothing.
//
// DOM/React-free and fetch-injectable so tsx --test exercises it directly.

export interface LayerRegistryPayload<T> {
  layers: T[];
  /** the release a tab is compared with: the page visitors get now (page_version), else
   *  the server's own version; null when the response has neither */
  serverVersion: string | null;
}

/** Pure: validate a parsed registry body. Throws on any shape that would
 *  leave the panel empty — an empty registry is never a real state (the
 *  static datacore/layers.json always has rows), so it is retried, not shown. */
export function parseLayerRegistry<T = unknown>(body: unknown): LayerRegistryPayload<T> {
  const b = body as { layers?: unknown; server_version?: unknown; page_version?: unknown } | null;
  if (!b || !Array.isArray(b.layers)) throw new Error("layer registry: no layers array");
  if (b.layers.length === 0) throw new Error("layer registry: empty layers array");
  const release = b.page_version || b.server_version;
  return {
    layers: b.layers as T[],
    serverVersion: release != null && release !== "" ? String(release) : null,
  };
}

/** After a resume (lib/tabResume.ts) from at least this long away, re-check
 *  the server version: an overnight tab is usually a deploy or two behind.
 *  Only the skew notice updates; the layer list is left alone (vessels and
 *  fires remount when it changes). */
export const VERSION_RECHECK_AWAY_MS = 30 * 60_000;

type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{
  ok: boolean; status: number; json: () => Promise<unknown>;
}>;

/** How often an open Layers panel asks again how old each layer's data is. */
export const LAYER_AGES_MS = 10 * 60_000;

/** The current verdict of every layer by id (GET /api/data/freshness?layers=1). The registry
 *  is read once per visit, so without this the ages on its rows stand still. Throws on any
 *  failure: the rows then keep what they had. */
export async function fetchLayerAges<C>(fetchFn: FetchLike, signal?: AbortSignal): Promise<Record<string, C>> {
  const r = await fetchFn("/api/data/freshness?layers=1", { signal });
  if (!r.ok) throw new Error(`layer ages: HTTP ${r.status}`);
  const list = ((await r.json()) as { layers?: unknown } | null)?.layers;
  if (!Array.isArray(list) || !list.length) throw new Error("layer ages: no list");
  return Object.fromEntries((list as Array<C & { id?: unknown }>).filter((l) => typeof l?.id === "string").map((l) => [l.id as string, l]));
}

/** One attempt: fetch + status check + parse. Throws on every failure mode
 *  so runResilientLoad's backoff takes over. */
export async function fetchLayerRegistry<T = unknown>(
  fetchFn: FetchLike, signal?: AbortSignal,
): Promise<LayerRegistryPayload<T>> {
  const r = await fetchFn("/api/data/layers", { signal });
  if (!r.ok) throw new Error(`layer registry: HTTP ${r.status}`);
  return parseLayerRegistry<T>(await r.json());
}
