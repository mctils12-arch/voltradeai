import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { bandRange, fmtBandHeight, bandLegendRows, type HeightLegendLayer } from "./heightLegend";
import { HEIGHT_BANDS } from "../../../shared/heightBands";

const REG: HeightLegendLayer[] = (JSON.parse(readFileSync("datacore/layers.json", "utf8")).layers as HeightLegendLayer[]);
const on = (...ids: string[]) => Object.fromEntries(ids.map((id) => [id, true]));

test("nothing off the surface: no section", () => {
  const surf = REG.filter((l) => l.band?.id === "surface").slice(0, 5).map((l) => l.id);
  assert.ok(surf.length === 5);
  assert.deepEqual(bandLegendRows(REG, on(...surf), "metric"), []);
  assert.deepEqual(bandLegendRows(REG, {}, "metric"), []);
});

test("rows run top to bottom in HEIGHT_BANDS order and list only ON layers", () => {
  const rows = bandLegendRows(REG, on("orbital_sats", "aircraft", "gnss_cloud", "spaceweather", "seafloor", "powerplants", "meteors"), "metric");
  const order = HEIGHT_BANDS.map((b) => b.id);
  const idx = rows.map((r) => order.indexOf(r.band));
  assert.deepEqual(idx, [...idx].sort((a, b) => a - b), "top to bottom");
  const listed = rows.flatMap((r) => r.layers.map((l) => l.id));
  for (const id of ["orbital_sats", "aircraft", "gnss_cloud", "spaceweather", "seafloor", "meteors"]) assert.ok(listed.includes(id), id);
  assert.ok(!listed.includes("flight_restrictions"), "off layers are not listed");
});

test("surface collapses to a count, never a name list", () => {
  const surf = REG.filter((l) => l.band?.id === "surface").slice(0, 7).map((l) => l.id);
  const rows = bandLegendRows(REG, on("aircraft", ...surf), "metric");
  const s = rows.find((r) => r.band === "surface")!;
  assert.equal(s.count, 7);
  assert.deepEqual(s.layers, []);
});

test("each listed layer carries the registry's own basis and note, verbatim", () => {
  const rows = bandLegendRows(REG, on("submarine_cables", "flight_restrictions"), "metric");
  const all = rows.flatMap((r) => r.layers);
  for (const e of all) {
    const reg = REG.find((l) => l.id === e.id)!;
    assert.equal(e.basis, reg.band!.basis);
    assert.equal(e.note, reg.band!.note ?? null);
  }
  const cab = all.find((e) => e.id === "submarine_cables")!;
  assert.equal(cab.basis, "nominal");
  assert.match(cab.note ?? "", /for now/, "a nominal layer says it is still drawn on the surface");
});

test("a row without a band is counted as undeclared, never placed", () => {
  const rows = bandLegendRows([{ id: "x", name: "X" }, ...REG], on("x", "aircraft"), "metric");
  const u = rows.find((r) => r.label === "Height not declared")!;
  assert.equal(u.count, 1);
  assert.ok(!rows.some((r) => r.layers.some((l) => l.id === "x")));
});

test("band ranges go through the unit formatters in both systems", () => {
  assert.equal(bandRange("flight_levels", "metric"), "3 km to 14 km");
  assert.equal(bandRange("flight_levels", "imperial"), "10k ft to 45k ft");
  assert.equal(bandRange("low_airspace", "imperial"), "ground to 10k ft");
  assert.equal(bandRange("orbit", "metric"), "above 160 km");
  assert.equal(bandRange("orbit", "imperial"), "above 99 mi");
  assert.equal(bandRange("ionosphere", "metric"), "80 km to 1000 km");
  assert.equal(fmtBandHeight(0, "imperial"), "ground");
  for (const b of HEIGHT_BANDS) {
    for (const sys of ["metric", "imperial"] as const) {
      const r = bandRange(b.id, sys);
      assert.ok(r.length > 0, `${b.id} has a range phrase`);
      assert.ok(!/no data/.test(r), `${b.id} ${sys}`);
    }
  }
});
