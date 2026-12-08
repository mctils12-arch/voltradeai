// tileset.ts — how a /data layer finds and describes its baked tileset
// (tileset sublayer contract, research/tileset_contract.md, section 7).
//
// A layer never names an archive file or a version. It asks for its tileset
// by id; the server says which version is being served (GET
// /api/data/tilesets, read from the bucket's pointers) and this module turns
// that into the MapLibre source and the words for the layer's status line.
// A data refresh therefore reaches every open page at its next read of that
// route, with no new bundle.
//
// FUTURE LAYERS: `const t = await loadTilesets(); const e = t.tilesets[id];`
// then `map.addSource(srcId, tilesetSource(e))`, sublayer ids as
// `source-layer`, and `tilesetStatusWords(e, Date.now())` on the status line.

export interface TilesetSublayer {
  id: string;
  geometry: "point" | "line" | "polygon";
  feature_count: number;
  by_confidence?: { source?: number; derived?: number; approximate?: number };
}

export interface TilesetManifestView {
  dataset_id: string;
  version: string;
  built_at: string;
  attribution?: string;
  /** the OLDEST source date: what the data's age is measured from */
  source_date?: string | null;
  sources?: Array<{ name: string; as_of?: string | null; licence?: string }>;
  tileset: { file: string; minzoom: number; maxzoom: number; bounds: [number, number, number, number]; sublayers: TilesetSublayer[] };
}

export interface TilesetEntryView {
  manifest: TilesetManifestView;
  read_at: number;
  held: { since: number; reason: string } | null;
}

export interface TilesetsView {
  tilesets: Record<string, TilesetEntryView>;
  unavailable: Record<string, string>;
}

const FILE_RE = /^[a-z0-9_]+\.pmtiles$/;

/** Parse the route's answer; null when it is not one (an HTML page, an older server, `{}`). */
export function parseTilesets(x: unknown): TilesetsView | null {
  if (!x || typeof x !== "object") return null;
  const o = x as Record<string, unknown>;
  if (!o.tilesets || typeof o.tilesets !== "object" || Array.isArray(o.tilesets)) return null;
  const out: TilesetsView = { tilesets: {}, unavailable: {} };
  for (const [id, raw] of Object.entries(o.tilesets as Record<string, unknown>)) {
    const e = raw as Partial<TilesetEntryView> | null;
    const t = e?.manifest?.tileset;
    // an entry this page cannot draw from is treated as unavailable, never half-used
    if (!e || !e.manifest || !t || typeof t.file !== "string" || !FILE_RE.test(t.file) || !Array.isArray(t.sublayers) || t.sublayers.length === 0
      || !Number.isInteger(t.minzoom) || !Number.isInteger(t.maxzoom)) {
      out.unavailable[id] = "the server's answer for this tileset could not be read";
      continue;
    }
    out.tilesets[id] = { manifest: e.manifest, read_at: typeof e.read_at === "number" ? e.read_at : 0, held: e.held ?? null };
  }
  if (o.unavailable && typeof o.unavailable === "object") {
    for (const [id, why] of Object.entries(o.unavailable as Record<string, unknown>)) if (!(id in out.tilesets)) out.unavailable[id] = String(why);
  }
  return out;
}

/** The MapLibre vector source of a served tileset (PMTiles through the same-origin proxy). */
export function tilesetSource(e: TilesetEntryView): { type: "vector"; url: string; minzoom: number; maxzoom: number; attribution?: string } {
  const t = e.manifest.tileset;
  return { type: "vector", url: `pmtiles:///tiles-r2/${t.file}`, minzoom: t.minzoom, maxzoom: t.maxzoom, ...(e.manifest.attribution ? { attribution: e.manifest.attribution } : {}) };
}

/** Feature count of one sublayer, or of the whole tileset. */
export function tilesetFeatureCount(e: TilesetEntryView, sublayer?: string): number {
  const subs = e.manifest.tileset.sublayers;
  return subs.filter((s) => !sublayer || s.id === sublayer).reduce((n, s) => n + (Number.isFinite(s.feature_count) ? s.feature_count : 0), 0);
}

/** How many features of the tileset are estimates (drawn dashed / hollow), for the Legend and status line. */
export function tilesetApproximateCount(e: TilesetEntryView): number {
  return e.manifest.tileset.sublayers.reduce((n, s) => n + (s.by_confidence?.approximate ?? 0), 0);
}

const DAY_MS = 86_400_000;
function daysAgoWords(iso: string | null | undefined, nowMs: number): string | null {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const d = Math.max(0, Math.floor((nowMs - t) / DAY_MS));
  return d === 0 ? "today" : d === 1 ? "1 day ago" : `${d} days ago`;
}

/**
 * The status line of a tileset layer (Law V: every layer says how old its
 * data is): the source data's date, the build's date, and, when the server
 * could not re-read the pointer, that what is drawn is the last version it read.
 */
export function tilesetStatusWords(e: TilesetEntryView, nowMs: number): string {
  const m = e.manifest;
  const src = daysAgoWords(m.source_date ?? null, nowMs);
  const built = daysAgoWords(m.built_at, nowMs);
  const parts = [
    src ? `source data as of ${String(m.source_date).slice(0, 10)} (${src})` : "the sources' dates are not stated",
    built ? `built ${built}` : null,
  ].filter((x): x is string => !!x);
  const approx = tilesetApproximateCount(e);
  if (approx > 0) parts.push(`${approx.toLocaleString()} drawn as estimates`);
  if (e.held) parts.push("the server could not re-read the published version; this is the last one it read");
  return parts.join(" · ");
}

// ── one read per page, shared by every layer ────────────────────────────────
let pending: Promise<TilesetsView> | null = null;
let readAt = 0;
export const TILESETS_REFRESH_MS = 5 * 60_000;
const EMPTY: TilesetsView = { tilesets: {}, unavailable: {} };

/** The served tilesets. Never rejects: a failed read is an empty view (each layer then says it has no tileset). */
export function loadTilesets(fetchImpl: typeof fetch = fetch, nowMs: number = Date.now()): Promise<TilesetsView> {
  if (pending && nowMs - readAt < TILESETS_REFRESH_MS) return pending;
  readAt = nowMs;
  // a failed read (no answer, an error status, or an answer that is not the route's) is not kept
  // for the whole refresh period: the next caller tries again
  const failed = (): TilesetsView => {
    if (pending === mine) pending = null;
    return EMPTY;
  };
  const mine: Promise<TilesetsView> = fetchImpl("/api/data/tilesets")
    .then((r) => (r.ok ? r.json() : null))
    .then((j) => parseTilesets(j) ?? failed())
    .catch(failed);
  pending = mine;
  return mine;
}

/** test seam */
export function resetTilesetsForTest(): void {
  pending = null;
  readAt = 0;
}
