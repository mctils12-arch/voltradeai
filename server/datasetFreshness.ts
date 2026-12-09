// datasetFreshness.ts — the built map datasets' rows in the ONE freshness
// table (server/freshnessTable.ts -> GET /api/data/freshness, the Data quality
// page, and /api/health's informational `freshness` block). /data map work
// order Part 2, piece 3: every built dataset declares how old it may get
// (datacore/datasets.json max_age_h); past that its row is "stale", which
// degrades the block and never gates a deploy (healthGate.ts decides those).
//
// Where each manifest comes from:
//   storage "repo"  datacore/dataset_manifests.json, bundled with this server:
//                   it describes exactly the bytes this build serves.
//   storage "r2"    a baked tileset's bucket pointer (tiles/<id>.current.json),
//                   read by the tileset pointer module (server/tilesetPointers.ts).
//                   This module reads that module's last snapshot and never
//                   starts a read itself: the pointers are read when the map
//                   asks for them (GET /api/data/tilesets, at most every 5 min).
//                   Each r2 row says, in words, which of these it is:
//                     read        the pointer's manifest, judged by age
//                     held        the pointer could not be re-read: the last
//                                 version read is served, since when and why
//                                 (late, unless its age already makes it stale)
//                     unavailable declared but never published (dead)
//                     not read    the snapshot has not been taken yet (idle)
// The judgement itself is shared/datasetFreshness.ts, the same one the layer
// status lines use. Reads only bundled JSON and the registered snapshot:
// nothing here fetches or scans.
import registryJson from "../datacore/datasets.json";
import indexJson from "../datacore/dataset_ages.json";
import {
  datasetAge, datasetAgeSentence, type DatasetDecl, type DatasetManifestLite, type LastRun, type RefusedBuild,
} from "../shared/datasetFreshness";
import type { FreshRow } from "./freshnessTable";
import { tilesetsSnapshot, type TilesetState } from "./tilesetPointers";

export const DATASET_DECLS = (registryJson as unknown as { datasets: DatasetDecl[] }).datasets;
const INDEX = indexJson as unknown as {
  datasets: Record<string, DatasetManifestLite>; refused?: Record<string, RefusedBuild>; last_run?: Record<string, LastRun>;
};

/** The part of server/tilesetPointers.ts tilesetsSnapshot() this module reads. */
export interface TilesetSnapshotLite {
  tilesets: Record<string, { manifest: DatasetManifestLite; read_at: string; held: { since: string; reason: string } | null }>;
  unavailable: Record<string, string>;
}

/** The pointer module's state in the shape this module reads; null before its first read. */
export function tilesetSnapshotLite(s: TilesetState): TilesetSnapshotLite | null {
  if (s.checked_at === null) return null;
  const iso = (ms: number) => new Date(ms).toISOString();
  const tilesets: TilesetSnapshotLite["tilesets"] = {};
  for (const [id, e] of Object.entries(s.tilesets)) {
    tilesets[id] = {
      manifest: e.manifest as unknown as DatasetManifestLite,
      read_at: iso(e.read_at),
      held: e.held ? { since: iso(e.held.since), reason: e.held.reason } : null,
    };
  }
  return { tilesets, unavailable: s.unavailable };
}

type TilesetSource = () => TilesetSnapshotLite | null;
const fromPointerModule: TilesetSource = () => tilesetSnapshotLite(tilesetsSnapshot());
let tilesetSource: TilesetSource | null = fromPointerModule;
/** Test seam: replace where the snapshot comes from (null = no source: every r2 row reads "not read yet"). */
export function setTilesetManifestSource(fn: TilesetSource | null): void { tilesetSource = fn; }
/** Back to the pointer module's own snapshot (what the server runs with). */
export function useTilesetPointerModule(): void { tilesetSource = fromPointerModule; }
function tilesetSnapshotNow(): TilesetSnapshotLite | null {
  try { return tilesetSource ? tilesetSource() : null; } catch { return null; }
}

function judged(d: DatasetDecl, m: DatasetManifestLite | null | undefined, refused: RefusedBuild | undefined, nowMs: number, lastRun?: LastRun) {
  const a = datasetAge(d, m ?? null, nowMs);
  return {
    newest: a.as_of, age_h: a.age_h, status: (a.status === "unjudged" ? "session" : a.status) as FreshRow["status"],
    // a bucket pointer is only checked for what the tile reader needs, so a count may be absent: then none is stated
    note: `${m ? `${m.version}${typeof m.feature_count === "number" ? `, ${m.feature_count.toLocaleString("en-US")} ${m.count_unit ?? "features"}` : ""}; ` : ""}${datasetAgeSentence(d, a, refused, lastRun)}`
      + (m?.verification === "header" ? "; header-verified only: size, ETag and counts read from the bucket, sha256 not yet read" : ""),
  };
}

export function datasetRows(
  decls: readonly DatasetDecl[],
  repo: Record<string, DatasetManifestLite>,
  refused: Record<string, RefusedBuild>,
  tilesets: TilesetSnapshotLite | null,
  nowMs: number,
  lastRuns: Record<string, LastRun> = {},
): FreshRow[] {
  return decls.map((d): FreshRow => {
    const base = { id: `dataset:${d.id}`, group: "dataset" as const, label: d.label, cadence_h: d.rebuild_every_h };
    if (d.storage === "repo" || d.storage === "bucket") return { ...base, ...judged(d, repo[d.id], refused[d.id], nowMs, lastRuns[d.id]) };
    if (tilesets == null) {
      return { ...base, newest: null, age_h: null, status: "idle", note: "the tileset pointers have not been read yet" };
    }
    const why = tilesets.unavailable?.[d.id];
    const t = tilesets.tilesets?.[d.id];
    if (!t) {
      return { ...base, newest: null, age_h: null, status: "dead",
        note: `declared but not published: ${why ?? "no pointer in the bucket for this tileset"}` };
    }
    const j = judged(d, t.manifest, refused[d.id], nowMs, lastRuns[d.id]);
    if (!t.held) return { ...base, ...j, note: `${j.note}; pointer read ${t.read_at.slice(0, 16).replace("T", " ")} UTC` };
    return {
      ...base, ...j, status: j.status === "stale" ? "stale" : "late",
      note: `${j.note}; HELD: the pointer could not be re-read since ${t.held.since.slice(0, 16).replace("T", " ")} UTC (${t.held.reason}), so the version last read ${t.read_at.slice(0, 16).replace("T", " ")} UTC is served`,
    };
  });
}

/** The rows from the bundled registry and manifests plus the tileset pointer snapshot. */
export function liveDatasetRows(nowMs = Date.now()): FreshRow[] {
  return datasetRows(DATASET_DECLS, INDEX.datasets, INDEX.refused ?? {}, tilesetSnapshotNow(), nowMs, INDEX.last_run ?? {});
}
