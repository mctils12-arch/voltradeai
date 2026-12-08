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
//                   read by the lead's tileset pointer module, which registers
//                   itself here with setTilesetManifestSource(). Until it has
//                   read a pointer the row says "not loaded", never a guess.
// The judgement itself is shared/datasetFreshness.ts, the same one the layer
// status lines use. Reads only bundled JSON and the registered cache: nothing
// here fetches or scans.
import registryJson from "../datacore/datasets.json";
import indexJson from "../datacore/dataset_manifests.json";
import {
  datasetAge, datasetAgeSentence, type DatasetDecl, type DatasetManifestLite, type RefusedBuild,
} from "../shared/datasetFreshness";
import type { FreshRow } from "./freshnessTable";

export const DATASET_DECLS = (registryJson as unknown as { datasets: DatasetDecl[] }).datasets;
const INDEX = indexJson as unknown as { datasets: Record<string, DatasetManifestLite>; refused?: Record<string, RefusedBuild> };

type TilesetManifests = () => Record<string, DatasetManifestLite> | null;
let tilesetSource: TilesetManifests | null = null;
/** The tileset pointer module registers its cache here (null = not read yet). */
export function setTilesetManifestSource(fn: TilesetManifests | null): void { tilesetSource = fn; }
function tilesetManifestsNow(): Record<string, DatasetManifestLite> | null {
  try { return tilesetSource ? tilesetSource() : null; } catch { return null; }
}

export function datasetRows(
  decls: readonly DatasetDecl[],
  repo: Record<string, DatasetManifestLite>,
  refused: Record<string, RefusedBuild>,
  tilesets: Record<string, DatasetManifestLite> | null,
  nowMs: number,
): FreshRow[] {
  return decls.map((d): FreshRow => {
    const base = { id: `dataset:${d.id}`, group: "dataset" as const, label: d.label, cadence_h: d.rebuild_every_h };
    if (d.storage === "r2" && tilesets == null) {
      return { ...base, newest: null, age_h: null, status: "idle", note: "the tileset's bucket pointer has not been read yet" };
    }
    const m = d.storage === "repo" ? repo[d.id] : tilesets![d.id];
    const a = datasetAge(d, m ?? null, nowMs);
    return {
      ...base, newest: a.as_of, age_h: a.age_h, status: a.status,
      note: `${m ? `${m.version}, ${m.feature_count.toLocaleString("en-US")} features; ` : ""}${datasetAgeSentence(d, a, refused[d.id])}`,
    };
  });
}

/** The rows from the bundled registry and manifests plus the tileset pointer cache. */
export function liveDatasetRows(nowMs = Date.now()): FreshRow[] {
  return datasetRows(DATASET_DECLS, INDEX.datasets, INDEX.refused ?? {}, tilesetManifestsNow(), nowMs);
}
