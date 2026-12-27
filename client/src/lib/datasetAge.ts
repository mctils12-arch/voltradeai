// datasetAge.ts — a built map dataset's data age on its layer's own status
// line (/data map work order Part 2, piece 3; RENDERING & MOTION LAW, Law V:
// "every layer surfaces its own data age"). The judgement is the shared one
// (shared/datasetFreshness.ts) that the server's freshness table uses, so the
// layer line and the Data quality page can never disagree. A stale dataset is
// still drawn: its line says STALE, nothing is hidden.
//
// Repo-shipped datasets read the manifest bundled with this build
// (datacore/dataset_manifests.json): it describes exactly the bytes this build
// serves. A baked tileset passes the manifest its pointer served
// (client/src/lib/tileset.ts) to datasetAgeNote().
import registryJson from "../../../datacore/datasets.json";
import indexJson from "../../../datacore/dataset_ages.json";
import {
  datasetAge, datasetAgeSentence, type DatasetDecl, type DatasetManifestLite, type RefusedBuild,
} from "../../../shared/datasetFreshness";

const DECLS = (registryJson as unknown as { datasets: DatasetDecl[] }).datasets;
const INDEX = indexJson as unknown as { datasets: Record<string, DatasetManifestLite>; refused?: Record<string, RefusedBuild> };

export function datasetDecl(id: string): DatasetDecl | null {
  return DECLS.find((d) => d.id === id) ?? null;
}

/** "Data as of 2026-12-07, 1 d old; stale after 90 d" (or STALE …), for any manifest. */
export function datasetAgeNote(decl: DatasetDecl, manifest: DatasetManifestLite | null, nowMs = Date.now(), refused?: RefusedBuild | null): string {
  // brief: the layer line names a source with its own limit only once that source is STALE; the Data
  // quality table lists every such source with its date and limit (server/datasetFreshness.ts)
  const s = datasetAgeSentence(decl, datasetAge(decl, manifest, nowMs), refused, null, { brief: true });
  return s.charAt(0).toUpperCase() + s.slice(1) + ".";
}

/** A layer's status note with its repo dataset's age appended. An id with no declaration leaves the note as it was. */
export function withDatasetAge(note: string, datasetId: string, nowMs = Date.now()): string {
  const d = datasetDecl(datasetId);
  if (!d || d.storage !== "repo") return note;
  return `${note} ${datasetAgeNote(d, INDEX.datasets[datasetId] ?? null, nowMs, INDEX.refused?.[datasetId])}`;
}
