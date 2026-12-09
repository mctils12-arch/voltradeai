import { test } from "node:test";
import assert from "node:assert/strict";
import { datasetAgeNote, datasetDecl, withDatasetAge } from "./datasetAge";
import { FRESH_GROUP_LABEL } from "./freshnessView";
import indexJson from "../../../datacore/dataset_manifests.json";

const H = 3_600_000;
const idx = indexJson as unknown as { datasets: Record<string, { source_date: string; version: string; built_at: string; feature_count: number; dataset_id: string }> };

test("each committed layer dataset gets its data age on its status line, from the manifest bundled with this build", () => {
  for (const id of ["submarine_cables", "offshore_platforms", "pipelines"]) {
    const d = datasetDecl(id)!;
    assert.ok(d, id);
    const src = Date.parse(/T/.test(idx.datasets[id].source_date) ? idx.datasets[id].source_date : `${idx.datasets[id].source_date}T00:00:00Z`);
    const fresh = withDatasetAge("Cables (8,764 segments).", id, src + 2 * 24 * H);
    assert.match(fresh, new RegExp(`^Cables \\(8,764 segments\\)\\. Data as of ${idx.datasets[id].source_date.slice(0, 10)}, 2 d old; stale after 90 d\\.$`));
    // past the declared limit the SAME line says STALE; the layer is not hidden (the note is all that changes)
    const stale = withDatasetAge("Cables.", id, src + (d.max_age_h + 24) * H);
    assert.match(stale, /STALE: past its 90 d limit; rebuild due \(every 30 d\)\.$/);
  }
});

test("an undeclared id leaves the note untouched; a declared one without a manifest says so", () => {
  assert.equal(withDatasetAge("Weather radar.", "weather"), "Weather radar.");
  const d = datasetDecl("pipelines")!;
  assert.equal(datasetAgeNote(d, null, 0), "No manifest recorded: what is served is not described (scripts/dataset_manifest.py).");
});

test("the Data quality table names the new kind", () => {
  assert.equal(FRESH_GROUP_LABEL.dataset, "built map dataset");
});

// 2026-12-09: the cables file now joins an annual FCC report that carries its own 18-month limit
test("a source with its own limit is named on the layer line only once it is stale", () => {
  const d = datasetDecl("submarine_cables")!;
  const m = { dataset_id: "submarine_cables", version: "v", built_at: "2026-12-07", source_date: "2026-12-07", feature_count: 8764,
    source_limits: [{ id: "fcc", as_of: "2025-12-17", max_age_h: 13140 }] };
  const day = (iso: string) => Date.parse(`${iso}T00:00:00Z`);
  // inside its limit: the line is the dataset's own clock and nothing else
  assert.equal(datasetAgeNote(d, m, day("2026-12-09")), "Data as of 2026-12-07, 2 d old; stale after 90 d.");
  // past its limit while the register is fresh: the line says STALE and names the source
  const later = { ...m, source_date: "2027-06-19", built_at: "2027-06-19" };
  assert.equal(datasetAgeNote(d, later, day("2027-06-20")),
    "Data as of 2027-06-19, 1 d old; stale after 90 d; STALE source fcc: as of 2025-12-17, past its own 548 d limit.");
  // and the committed cables manifest is read that way through the bundled view
  assert.match(withDatasetAge("Cables.", "submarine_cables", day("2026-12-09")), /^Cables\. Data as of 2026-12-07, 2 d old; stale after 90 d\.$/);
});
