// The power-grid zoom handoff (lib/gridHandoff.ts).
// Run: npx tsx --test client/src/lib/gridHandoff.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { GRID_FAMILIES, NO_MAXZOOM, gridSourcesDrawing, gridZoomPlan, handoffZoom, masterLayerZoom, regionFamily, regionLayerZoom } from "./gridHandoff";

const here = dirname(fileURLToPath(import.meta.url));

test("master off: regions draw from their own minzoom and the master is uncapped (the old behaviour)", () => {
  const p = gridZoomPlan("us", false, 51, 51);
  assert.deepEqual(p, { regionFloor: 0, masterMaxzoom: NO_MAXZOOM });
  assert.deepEqual(regionLayerZoom(undefined, p), [0, NO_MAXZOOM]);
  assert.deepEqual(regionLayerZoom(6, p), [6, NO_MAXZOOM]);
});

test("master on: regions start one zoom above the master's file, so the master alone draws low zoom", () => {
  const p = gridZoomPlan("us", true, 3, 51);
  assert.equal(p.regionFloor, 10); // grid_us.pmtiles is z0-9
  assert.deepEqual(regionLayerZoom(undefined, p), [10, NO_MAXZOOM]); // hv
  assert.deepEqual(regionLayerZoom(11, p), [11, NO_MAXZOOM]); // low keeps its own higher floor
  // some regions off: the master keeps drawing at every zoom so those regions are never blank
  assert.equal(p.masterMaxzoom, NO_MAXZOOM);
  assert.deepEqual(masterLayerZoom(9, p), [9, NO_MAXZOOM]);
});

test("master on and every region on: the master hands off at the same zoom — no band drawn twice, none left empty", () => {
  for (const fam of Object.keys(GRID_FAMILIES) as (keyof typeof GRID_FAMILIES)[]) {
    const p = gridZoomPlan(fam, true, 10, 10);
    const h = handoffZoom(fam);
    assert.equal(p.masterMaxzoom, h);
    assert.equal(p.regionFloor, h);
    // the master's hv line shows for zoom < h, the regions' for zoom >= h: contiguous, no overlap
    const [mMin, mMax] = masterLayerZoom(undefined, p);
    const [rMin] = regionLayerZoom(undefined, p);
    assert.equal(mMin, 0);
    assert.equal(mMax, rMin);
  }
});

test("a master sublayer whose own minzoom is above the cap becomes an empty band, never min > max", () => {
  const p = gridZoomPlan("us", true, 51, 51); // cap 10
  const [min, max] = masterLayerZoom(11, p); // a sublayer that starts above the cap
  assert.ok(min <= max);
  assert.equal(max, 10);
});

test("an empty family never caps its master", () => {
  assert.equal(gridZoomPlan("eu", true, 0, 0).masterMaxzoom, NO_MAXZOOM);
});

test("each family's master source and toggle are the ids datamap.tsx wires", () => {
  const src = readFileSync(join(here, "..", "pages", "datamap.tsx"), "utf8");
  for (const f of Object.values(GRID_FAMILIES)) {
    assert.ok(src.includes(`enabled.${f.master}`), `datamap has no toggle ${f.master}`);
    assert.ok(src.includes(`addGrid("${f.masterSource}"`), `datamap never adds source ${f.masterSource}`);
  }
});

test("datamap places every grid source in the hand-off (a source added without a role draws at every zoom again)", () => {
  const src = readFileSync(join(here, "..", "pages", "datamap.tsx"), "utf8");
  const calls = src.match(/addGrid\([^)]*\)/g) ?? [];
  assert.ok(calls.length >= 10, `expected the master + region addGrid calls, found ${calls.length}`);
  for (const c of calls) {
    if (c.startsWith("addGrid = ") || /addGrid\(src: string/.test(c)) continue;
    assert.match(c, /\{ fam: "(us|ca|sa|eu|as)", master: (true|false) \}/, `addGrid call without a hand-off role: ${c}`);
  }
  for (const [fam, f] of Object.entries(GRID_FAMILIES)) {
    // the file name comes from the same row as its max zoom, so the two cannot drift apart
    assert.ok(new RegExp(`addGrid\\("${f.masterSource}", GRID_FAMILIES\\.${fam}\\.file, \\{ fam: "${fam}", master: true \\}\\)`).test(src),
      `${f.masterSource} is not added as the ${fam} master`);
  }
  assert.ok(/setLayerZoomRange\(id, lo, hi\)/.test(src), "the hand-off never applies its zoom ranges");
});

// ── ALL-LAYERS REGRESSION GUARD (structural half; human directive 2026-12-14) ──
// CI runs no browser (workflows are frozen), so the frame-time half of the guard
// lives in the visual harness (`npm run visual -- --all-layers`). This half is
// deterministic: with EVERY registry layer on, the number of power-grid sources
// loading tiles at any zoom stays inside a fixed budget. On 2026-12-14 the live
// site drew ~170 grid sources at once (1,014 of 1,101 style layers).
test("every registry layer on: the grid loads at most the 5 continent files below each hand-off, and never draws a band twice", async () => {
  const reg = JSON.parse(readFileSync(join(here, "..", "..", "..", "datacore", "layers.json"), "utf8"));
  const rows: { id: string }[] = Array.isArray(reg) ? reg : reg.layers;
  const ids = rows.map((r) => r.id);
  // the registry and the code agree on the families (a new continent needs a GRID_FAMILIES row)
  const regions = ids.filter((id) => regionFamily(id));
  assert.ok(regions.length >= 150, `expected the ~160 per-region grid toggles, got ${regions.length}`);
  for (const f of Object.values(GRID_FAMILIES)) assert.ok(ids.includes(f.master), `registry has no ${f.master}`);
  for (let z = 0; z <= 7; z++) {
    const drawing = gridSourcesDrawing(ids, ids, z);
    assert.ok(drawing.length <= 5, `z${z}: ${drawing.length} grid sources draw with all layers on (budget 5): ${drawing.slice(0, 8).join(", ")}…`);
  }
  // above every hand-off only regions draw (the masters stepped aside): one draw per ground
  const high = gridSourcesDrawing(ids, ids, 12);
  for (const f of Object.values(GRID_FAMILIES)) assert.ok(!high.includes(f.masterSource), `${f.masterSource} still draws at z12 with all its regions on`);
  assert.equal(high.length, regions.length);
});

test("regionFamily reads the registry's id scheme (California is a US state, Canada's provinces are ca_)", () => {
  assert.equal(regionFamily("powergrid_ca"), "us");
  assert.equal(regionFamily("powergrid_ca_on"), "ca");
  assert.equal(regionFamily("powergrid_as_gcc"), "as");
  assert.equal(regionFamily("powergrid_eu_de"), "eu");
  assert.equal(regionFamily("powergrid_sa_br"), "sa");
  for (const id of ["powergrid", "powergrid_canada", "powergrid_hifld", "powergrid_hifld_sub", "powergrid_asia"]) assert.equal(regionFamily(id), null, id);
});
