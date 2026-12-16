import { test } from "node:test";
import assert from "node:assert/strict";
import {
  GIBS_SST, SST_MAX_ZOOM, SST_LATENCY_DAYS, SST_STOPS_C, sstGradientCss, sstTicks, sstStatus,
  maxFeatures, vramBudget, dispose, bindDisposeMap,
} from "./seaSurfaceTemp.ts";
import { gibsTileUrl, gibsDefaultDate } from "./gibs.ts";
import { verifyLayerContract } from "../render/layerContract.ts";

test("tile URL follows the shared GIBS factory at the layer's verified matrix set", () => {
  assert.equal(
    gibsTileUrl(GIBS_SST, "2026-12-14"),
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/GHRSST_L4_MUR_Sea_Surface_Temperature/default/2026-12-14/GoogleMapsCompatible_Level7/{z}/{y}/{x}.png",
  );
  assert.equal(SST_MAX_ZOOM, 7);
  assert.equal(gibsDefaultDate(Date.parse("2026-12-16T09:00:00Z"), SST_LATENCY_DAYS), "2026-12-14");
});

test("legend stops are GIBS's colour map, cold to warm, every 2 °C from 0 to 32", () => {
  assert.equal(SST_STOPS_C.length, 17);
  assert.deepEqual(SST_STOPS_C.map(([c]) => c), Array.from({ length: 17 }, (_, i) => i * 2));
  assert.equal(SST_STOPS_C[0][1], "#2d001c");   // class [0.00,0.15)
  assert.equal(SST_STOPS_C[9][1], "#1ba548");   // 18 °C
  assert.equal(SST_STOPS_C[16][1], "#6b0200");  // "≥ 32.00"
  const g = sstGradientCss();
  assert.match(g, /^linear-gradient\(90deg, #2d001c 0\.00%/);
  assert.match(g, /#6b0200 100\.00%\)$/);
});

test("ticks follow the unit setting; open-ended classes say so", () => {
  assert.deepEqual(sstTicks("metric").map((t) => t.label), ["≤ 0 °C", "8 °C", "16 °C", "24 °C", "≥ 32 °C"]);
  assert.deepEqual(sstTicks("imperial").map((t) => t.label), ["≤ 32 °F", "46 °F", "61 °F", "75 °F", "≥ 90 °F"]);
  assert.deepEqual(sstTicks("metric").map((t) => t.pct), [0, 25, 50, 75, 100]);
});

test("status states the date, the lag and that there is no value read-out", () => {
  const s = sstStatus("2026-12-14", true);
  assert.match(s, /2026-12-14/);
  assert.match(s, /2-day lag/);
  assert.match(s, /colour scale only/);
  assert.match(s, /newest day GIBS has published/);
});

test("Law IV contract + idempotent teardown", () => {
  assert.deepEqual(verifyLayerContract("seaSurfaceTemp", { maxFeatures, vramBudget, dispose }), []);
  const removed: string[] = [];
  const have = new Set(["gibs-sst"]);
  const m = {
    getLayer: (id: string) => have.has(id) || undefined, removeLayer: (id: string) => { removed.push("L:" + id); },
    getSource: (id: string) => have.has(id) || undefined, removeSource: (id: string) => { removed.push("S:" + id); have.delete(id); },
  };
  bindDisposeMap(m);
  dispose(); dispose();
  assert.deepEqual(removed, ["L:gibs-sst", "S:gibs-sst"]);
  bindDisposeMap(null);
});
