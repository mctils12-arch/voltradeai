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
//                   read by the tileset pointer module (server/tilesetPointers.ts),
//                   which hands its snapshot here with setTilesetManifestSource().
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
import indexJson from "../datacore/dataset_manifests.json";
import {
  datasetAge, datasetAgeSentence, type DatasetDecl, type DatasetManifestLite, type RefusedBuild,
} from "../shared/datasetFreshness";
import type { FreshRow } from "./freshnessTable";

export const DATASET_DECLS = (registryJson as unknown as { datasets: DatasetDecl[] }).datasets;
const INDEX = indexJson as unknown as { datasets: Record<string, DatasetManifestLite>; refused?: Record<string, RefusedBuild> };

/** The part of server/tilesetPointers.ts tilesetsSnapshot() this module reads. */
export interface TilesetSnapshotLite {
  tilesets: Record<string, { manifest: DatasetManifestLite; read_at: string; held: { since: string; reason: string } | null }>;
  unavailable: Record<string, string>;
}

type TilesetSource = () => TilesetSnapshotLite | null;
let tilesetSource: TilesetSource | null = null;
/** The tileset pointer module registers its snapshot here (null = not taken yet). */
export function setTilesetManifestSource(fn: TilesetSource | null): void { tilesetSource = fn; }
function tilesetSnapshotNow(): TilesetSnapshotLite | null {
  try { return tilesetSource ? tilesetSource() : null; } catch { return null; }
}

function judged(d: DatasetDecl, m: DatasetManifestLite | null | undefined, refused: RefusedBuild | undefined, nowMs: number) {
  const a = datasetAge(d, m ?? null, nowMs);
  return {
    newest: a.as_of, age_h: a.age_h, status: a.status,
    note: `${m ? `${m.version}, ${m.feature_count.toLocaleString("en-US")} features; ` : ""}${datasetAgeSentence(d, a, refused)}`,
  };
}

export function datasetRows(
  decls: readonly DatasetDecl[],
  repo: Record<string, DatasetManifestLite>,
  refused: Record<string, RefusedBuild>,
  tilesets: TilesetSnapshotLite | null,
  nowMs: number,
): FreshRow[] {
  return decls.map((d): FreshRow => {
    const base = { id: `dataset:${d.id}`, group: "dataset" as const, label: d.label, cadence_h: d.rebuild_every_h };
    if (d.storage === "repo") return { ...base, ...judged(d, repo[d.id], refused[d.id], nowMs) };
    if (tilesets == null) {
      return { ...base, newest: null, age_h: null, status: "idle", note: "the tileset pointers have not been read yet" };
    }
    const why = tilesets.unavailable?.[d.id];
    const t = tilesets.tilesets?.[d.id];
    if (!t) {
      return { ...base, newest: null, age_h: null, status: "dead",
        note: `declared but not published: ${why ?? "no pointer in the bucket for this tileset"}` };
    }
    const j = judged(d, t.manifest, refused[d.id], nowMs);
    if (!t.held) return { ...base, ...j, note: `${j.note}; pointer read ${t.read_at.slice(0, 16).replace("T", " ")} UTC` };
    return {
      ...base, ...j, status: j.status === "fresh" ? "late" : j.status,
      note: `${j.note}; HELD: the pointer could not be re-read since ${t.held.since.slice(0, 16).replace("T", " ")} UTC (${t.held.reason}), so the version last read ${t.read_at.slice(0, 16).replace("T", " ")} UTC is served`,
    };
  });
}

/** The rows from the bundled registry and manifests plus the tileset pointer snapshot. */
export function liveDatasetRows(nowMs = Date.now()): FreshRow[] {
  return datasetRows(DATASET_DECLS, INDEX.datasets, INDEX.refused ?? {}, tilesetSnapshotNow(), nowMs);
}
