// tilesetPointers.ts — which version of each baked tileset is being served
// (tileset sublayer contract, research/tileset_contract.md, section 2 and 7).
//
// A tileset's archive lives in the tiles bucket under an immutable,
// content-named file. WHICH file is current is said by a small pointer beside
// it, `tiles/<id>.current.json`, whose content is that version's manifest.
// Publishing a data refresh is "upload the archive, then write the pointer":
// no deploy, so no bot restart.
//
// This module reads the pointers over the bucket's PUBLIC url (the same one
// the /tiles-r2/ proxy reads; no keys), checks each is a manifest for the id
// asked for, and keeps the last good answer per tileset: a failed or
// malformed read never takes a served tileset away (Law V: failover does not
// block first paint), it marks the entry as held and says since when.

export const TILESET_ID_RE = /^[a-z0-9_]+$/;
export const TILESET_FILE_RE = /^[a-z0-9_]+\.pmtiles$/;
export const POINTER_TTL_MS = 5 * 60_000;
export const POINTER_TIMEOUT_MS = 8_000;
/** a pointer is a small JSON file; anything larger is not one */
export const POINTER_MAX_BYTES = 512 * 1024;

export interface TilesetManifest {
  dataset_id: string;
  version: string;
  built_at: string;
  tileset: { contract: number; file: string; minzoom: number; maxzoom: number; bounds: number[]; sublayers: Array<{ id: string; geometry: string; feature_count: number }> };
  [k: string]: unknown;
}

export interface TilesetEntry {
  /** the manifest being served: the pointer's content at `read_at` */
  manifest: TilesetManifest;
  /** when this manifest was last read successfully (ms) */
  read_at: number;
  /** set when the newest read failed and `manifest` is the one before it */
  held: { since: number; reason: string } | null;
}

export interface TilesetState {
  tilesets: Record<string, TilesetEntry>;
  /** ids declared but never read successfully, with the reason */
  unavailable: Record<string, string>;
  checked_at: number | null;
}

/** Why a pointer's content cannot be served, or null when it can. */
export function manifestProblem(id: string, m: unknown): string | null {
  if (!m || typeof m !== "object" || Array.isArray(m)) return "not a JSON object";
  const o = m as Record<string, unknown>;
  if (o.dataset_id !== id) return `dataset_id is ${JSON.stringify(o.dataset_id)}, not ${JSON.stringify(id)}`;
  if (typeof o.version !== "string" || !o.version) return "no version";
  if (typeof o.built_at !== "string" || !Number.isFinite(Date.parse(o.built_at))) return "built_at is not a time";
  // a rejected or merely built candidate must never be served
  if (o.status !== "published") return `status is ${JSON.stringify(o.status)}, not "published"`;
  const t = o.tileset as Record<string, unknown> | undefined;
  if (!t || typeof t !== "object") return "no tileset block";
  if (t.contract !== 1) return `tileset contract ${JSON.stringify(t.contract)} is not one this server reads`;
  if (typeof t.file !== "string" || !TILESET_FILE_RE.test(t.file)) return "tileset.file is not a name the tile proxy passes";
  if (!t.file.startsWith(`${id}_`)) return `tileset.file ${t.file} does not belong to ${id}`;
  if (!Number.isInteger(t.minzoom) || !Number.isInteger(t.maxzoom) || (t.minzoom as number) < 0 || (t.maxzoom as number) < (t.minzoom as number)) return "tileset zooms are not valid";
  if (!Array.isArray(t.bounds) || t.bounds.length !== 4 || !t.bounds.every((n) => typeof n === "number" && Number.isFinite(n))) return "tileset.bounds is not four numbers";
  if (!Array.isArray(t.sublayers) || t.sublayers.length === 0) return "tileset has no sublayers";
  for (const s of t.sublayers as Array<Record<string, unknown>>) {
    if (!s || typeof s.id !== "string" || !TILESET_ID_RE.test(s.id)) return "a sublayer has no valid id";
    if (!Number.isInteger(s.feature_count) || (s.feature_count as number) <= 0) return `sublayer ${s.id} has no features`;
  }
  return null;
}

export type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

/** Read one pointer. Never throws: a failure is `{ error }`. */
export async function readPointer(base: string, id: string, fetchImpl: FetchLike, timeoutMs = POINTER_TIMEOUT_MS): Promise<{ manifest: TilesetManifest } | { error: string }> {
  if (!TILESET_ID_RE.test(id)) return { error: "not a tileset id" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetchImpl(`${base.replace(/\/+$/, "")}/tiles/${id}.current.json`, { signal: ctl.signal });
    if (!r.ok) return { error: r.status === 404 ? "no pointer in the bucket (never published)" : `bucket answered ${r.status}` };
    const text = await r.text();
    if (text.length > POINTER_MAX_BYTES) return { error: "pointer is too large to be a manifest" };
    let parsed: unknown;
    try { parsed = JSON.parse(text); } catch (e) { return { error: "pointer is not JSON" }; }
    const problem = manifestProblem(id, parsed);
    return problem ? { error: `pointer refused: ${problem}` } : { manifest: parsed as TilesetManifest };
  } catch (e) {
    return { error: ctl.signal.aborted ? `no answer in ${Math.round(timeoutMs / 1000)} s` : "bucket could not be reached" };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * One refresh of every declared tileset, folded onto the previous state:
 * a good read replaces the entry; a bad read keeps the previous manifest and
 * marks it held (keeping the time it was FIRST held); an id never read well
 * is listed under `unavailable`. An id no longer declared is dropped.
 */
export async function refreshTilesets(prev: TilesetState, ids: readonly string[], base: string, fetchImpl: FetchLike, now: number): Promise<TilesetState> {
  const results = await Promise.all(ids.map((id) => readPointer(base, id, fetchImpl)));
  const next: TilesetState = { tilesets: {}, unavailable: {}, checked_at: now };
  ids.forEach((id, i) => {
    const r = results[i];
    const before = prev.tilesets[id];
    if ("manifest" in r) next.tilesets[id] = { manifest: r.manifest, read_at: now, held: null };
    else if (before) next.tilesets[id] = { ...before, held: { since: before.held?.since ?? now, reason: r.error } };
    else next.unavailable[id] = r.error;
  });
  return next;
}

/**
 * The tilesets this server reads pointers for: the rows of datacore/datasets.json whose storage is "r2".
 * A row is added in the change that first publishes that tileset, so a tileset is never declared
 * before it exists (a declared, never-published tileset shows as dead on the freshness table).
 */
export function declaredTilesetIds(registry: unknown): string[] {
  const rows = (registry as { datasets?: unknown } | null)?.datasets;
  if (!Array.isArray(rows)) return [];
  return rows
    .filter((r): r is { id: string; storage: string } => !!r && typeof r === "object" && (r as { storage?: unknown }).storage === "r2" && typeof (r as { id?: unknown }).id === "string")
    .map((r) => r.id)
    .filter((id) => TILESET_ID_RE.test(id));
}

/** The path the page reads a tileset's archive at (the same-origin proxy). */
export function tilesetArchivePath(m: TilesetManifest): string {
  return `/tiles-r2/${m.tileset.file}`;
}

// ── the process-wide cache ──────────────────────────────────────────────────
let state: TilesetState = { tilesets: {}, unavailable: {}, checked_at: null };
let inFlight: Promise<TilesetState> | null = null;

/** Current state, refreshed when older than the TTL. Concurrent callers share one refresh. */
export async function getTilesets(ids: readonly string[], base: string, fetchImpl: FetchLike = fetch as unknown as FetchLike, now: number = Date.now()): Promise<TilesetState> {
  if (state.checked_at !== null && now - state.checked_at < POINTER_TTL_MS) return state;
  if (!inFlight) {
    inFlight = refreshTilesets(state, ids, base, fetchImpl, now)
      .then((s) => { state = s; return s; })
      .finally(() => { inFlight = null; });
  }
  return inFlight;
}

/** Last known state without reading anything (the freshness table's input). */
export function tilesetsSnapshot(): TilesetState {
  return state;
}

/** test seam */
export function resetTilesetsForTest(): void {
  state = { tilesets: {}, unavailable: {}, checked_at: null };
  inFlight = null;
}
