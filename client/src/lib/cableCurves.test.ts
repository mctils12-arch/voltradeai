// Curved long cable lines (2026-12-16): the committed cable files, densified
// once per load by curveCableLines (lib/submarineCables.ts → shared/geodesic.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { curveCableLines, CABLE_GC_MAX_SEG_KM, CABLE_GC_MAX_ADDED, CABLE_GC_NOTE } from "./submarineCables.ts";
import { gcDistanceKm, type Position } from "../../../shared/geodesic.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const load = (f: string) => JSON.parse(readFileSync(path.join(here, "../../public/cables", f), "utf8"));
type Feat = { properties: Record<string, unknown>; geometry: { type: string; coordinates: unknown } };
const linesOf = (g: Feat["geometry"]): Position[][] =>
  g.type === "LineString" ? [g.coordinates as Position[]] : g.type === "MultiLineString" ? (g.coordinates as Position[][]) : [];

for (const file of ["submarine_cables.json", "submarine_cables_extra.json", "submarine_cables_approx.json"]) {
  test(`${file}: every source vertex kept, properties untouched, no piece longer than the threshold, within budget`, () => {
    const raw = load(file);
    const { doc, stats } = curveCableLines(raw);
    assert.ok(stats && doc);
    assert.equal(stats.capped, false);
    assert.ok(stats.outputVertices - stats.inputVertices <= CABLE_GC_MAX_ADDED);
    assert.equal(doc.features.length, raw.features.length);
    for (let i = 0; i < raw.features.length; i++) {
      const a = raw.features[i] as Feat, b = (doc.features as Feat[])[i];
      assert.equal(b.properties, a.properties, "same properties object (labels such as confidence=approximate carry over)");
      const src = linesOf(a.geometry).flat(), out = linesOf(b.geometry).flat();
      let j = 0;
      for (const p of out) if (j < src.length && p[0] === src[j][0] && p[1] === src[j][1]) j++;
      assert.equal(j, src.length, `feature ${String(a.properties.id)} keeps every source vertex in order`);
      for (const ln of linesOf(b.geometry)) {
        for (let k = 1; k < ln.length; k++) {
          assert.ok(Math.abs(ln[k][0] - ln[k - 1][0]) < 180, "no antimeridian jump inside a part");
          assert.ok(gcDistanceKm(ln[k - 1], ln[k]) <= CABLE_GC_MAX_SEG_KM + 1e-6, `piece ${k} of ${String(a.properties.id)}`);
        }
      }
    }
  });
}

test("short, charted features are the very same objects (no copy, no change)", () => {
  const raw = load("submarine_cables.json");
  const { doc } = curveCableLines(raw);
  let same = 0;
  raw.features.forEach((f: unknown, i: number) => { if (doc!.features![i] === f) same++; });
  assert.ok(same > raw.features.length * 0.9, `${same} of ${raw.features.length} untouched`);
});

test("the honesty note says no route detail is added", () => {
  assert.match(CABLE_GC_NOTE, /great circle/);
  assert.match(CABLE_GC_NOTE, /no route detail is added/);
});
