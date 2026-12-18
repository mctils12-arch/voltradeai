import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./auroraShellLayer.ts";
import { AuroraShellLayer } from "./auroraShellLayer.ts";
import {
  auroraCard, auroraCellsOf, auroraRgba, buildShellGeometry, pickCell, shellStatusNote, worstCaseBytes,
  AURORA_CEIL_M, AURORA_FLOOR_M, AURORA_LAYER_ID, AURORA_LOD, SHELL_STRIDE, maxFeatures, vramBudget, type AuroraCell,
} from "./auroraShellModel.ts";
import type { Map as MapLibreMap } from "maplibre-gl";

// the shape /api/data/spaceweather serves (server/spaceWeather.ts parseOvation)
function payload(cells: Array<[number, number, number]>, aggDeg = 2) {
  return {
    kind: "raw", kp_recent: [{ t: "2026-12-17T18:00:00", kp: 4.33 }],
    scales: { current: { r: "0", s: "0", g: "1" } },
    wind: { speedKms: 512, bzNt: -6 },
    xray_flare: { label: "C2.1" },
    aurora: { obs: "x", forecast: "2026-12-17T19:30:00Z", max: 60, aggDeg, minVal: 2, cells },
  };
}

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("auroraShell", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
});

test("cells: read from the served tuples; junk rows are skipped, never guessed", () => {
  const r = auroraCellsOf(payload([[-160, 62, 12], [-158, 62, 25], [Number.NaN, 1, 1], [1, 2] as unknown as [number, number, number]]));
  assert.equal(r.cells.length, 2);
  assert.deepEqual(r.cells[0], { west: -160, south: 62, deg: 2, p: 12 });
  assert.equal(r.capped, false);
  assert.deepEqual(auroraCellsOf({}), { cells: [], total: 0, capped: false }, "the harness's {} is no aurora");
  assert.deepEqual(auroraCellsOf(null).cells, []);
});

test("cells: above the cap the faintest go first and the cap is reported", () => {
  const many: Array<[number, number, number]> = [];
  for (let i = 0; i < maxFeatures + 50; i++) many.push([(i % 180) * 2 - 180, 50 + Math.floor(i / 180) * 0.01, i < 50 ? 1 : 30]);
  const r = auroraCellsOf(payload(many));
  assert.equal(r.cells.length, maxFeatures);
  assert.equal(r.total, maxFeatures + 50);
  assert.equal(r.capped, true);
  assert.ok(r.cells.every((c) => c.p === 30), "the 50 faintest cells were the ones dropped");
});

test("geometry: every vertex sits at the modelled floor or ceiling, 100-300 km", () => {
  const cells: AuroraCell[] = [{ west: -160, south: 62, deg: 2, p: 40 }];
  const g = buildShellGeometry(cells);
  // a lone cell: top + bottom + 4 walls
  assert.equal(g.indices.length, 6 * 6);
  assert.equal(g.verts.length, 6 * 4 * SHELL_STRIDE);
  const alts = new Set<number>();
  for (let i = 2; i < g.verts.length; i += SHELL_STRIDE) alts.add(g.verts[i]);
  assert.deepEqual([...alts].sort((a, b) => a - b), [AURORA_FLOOR_M, AURORA_CEIL_M]);
  for (let i = 0; i < g.verts.length; i += SHELL_STRIDE) {
    assert.ok(g.verts[i] >= 0 && g.verts[i] <= 1 && g.verts[i + 1] >= 0 && g.verts[i + 1] <= 1, "mercator 0..1");
  }
});

test("geometry: walls only on the oval's outer edge (neighbours share none), across the antimeridian too", () => {
  const row: AuroraCell[] = [-180, -178, -176].map((w) => ({ west: w, south: 64, deg: 2, p: 20 }));
  // 3 in a row: 3 x (top+bottom) + south/north walls for each (6) + one west + one east
  assert.equal(buildShellGeometry(row).indices.length / 6, 3 * 2 + 6 + 2);
  const wrap: AuroraCell[] = [{ west: 178, south: 64, deg: 2, p: 20 }, { west: -180, south: 64, deg: 2, p: 20 }];
  // 178 and -180 touch at the antimeridian: no wall between them
  assert.equal(buildShellGeometry(wrap).indices.length / 6, 2 * 2 + 4 + 2);
});

test("colour: the surface fill's ramp kept (legend chips unchanged); stronger is more opaque", () => {
  const [r2, g2, b2, a2] = auroraRgba(2);
  assert.deepEqual([r2, g2, b2].map((x) => Math.round(x * 255)), [0x1f, 0x8f, 0x4f]);
  const [r9, g9] = auroraRgba(95);
  assert.deepEqual([Math.round(r9 * 255), Math.round(g9 * 255)], [0xff, 0x3b]);
  assert.ok(auroraRgba(60)[3] > a2);
  assert.ok(auroraRgba(100)[3] < 0.5, "translucent: seen through top and bottom");
});

test("pick: the cell whose projected face holds the point; the strongest of overlapping hits", () => {
  const cells: AuroraCell[] = [{ west: 0, south: 60, deg: 2, p: 10 }, { west: 0, south: 60, deg: 2, p: 50 }, { west: 10, south: 60, deg: 2, p: 90 }];
  const project = (lon: number, lat: number) => ({ x: lon * 10, y: -lat * 10 });
  assert.equal(pickCell(cells, project, 10, -610), 1);
  assert.equal(pickCell(cells, project, 110, -610), 2);
  assert.equal(pickCell(cells, project, 500, -610), -1);
  assert.equal(pickCell(cells, () => null, 10, -610), -1, "behind the globe: no pick");
});

test("card: forecast labelled, height labelled modelled, observed readings carried, no filler", () => {
  const c = auroraCard({ west: -158, south: 62, deg: 2, p: 25 }, payload([[-158, 62, 25]]));
  const text = JSON.stringify(c);
  assert.match(c.subtitle, /25% viewing probability/);
  assert.match(c.body, /MODEL FORECAST/);
  assert.match(c.body, /modelled height/);
  assert.ok(c.facts.some((f) => f.label === "Height (modelled)" && /100–300 km/.test(f.value)));
  assert.ok(c.facts.some((f) => f.label === "Cell" && f.value === "62°N 158°W, 2° square"));
  for (const want of ["Kp", "G", "SW KM/S", "Bz", "X-ray flare"]) assert.ok(c.stats.some((s) => s.label === want), want);
  assert.doesNotMatch(text, /NaN|undefined/);
  const bare = auroraCard({ west: 0, south: -70, deg: 2, p: 5 }, {});
  assert.equal(bare.stats.length, 0, "no reading -> no chip, never a placeholder");
  assert.doesNotMatch(JSON.stringify(bare), /NaN|undefined/);
});

test("status note: says the shell is hidden below the envelope, silent above", () => {
  assert.match(shellStatusNote(500) ?? "", /hidden below 800 km/);
  assert.equal(shellStatusNote(5000), null);
  assert.equal(shellStatusNote(null), null);
});

test("the registry row is the one source: band, lod and renderKind held equal", async () => {
  const fs = await import("node:fs");
  const reg = JSON.parse(fs.readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const row = reg.layers.find((l: { id: string }) => l.id === "spaceweather");
  assert.equal(row.renderKind, "volume");
  assert.deepEqual(row.lod, { ...AURORA_LOD });
  assert.equal(row.band.floorM, AURORA_FLOOR_M);
  assert.equal(row.band.ceilM, AURORA_CEIL_M);
  assert.equal(row.band.basis, "modelled");
  assert.equal(row.kind, "raw");
});

// ── the layer, with a fake map and a manual frame loop ───────────────────────
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>();
  const impl = {
    getCenter: () => ({ lng: -150, lat: 65 }),
    getZoom: () => 2, getPitch: () => 0, getBearing: () => 0,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    removeLayer: (id: string) => { layers.delete(id); },
    triggerRepaint: onRepaint,
  };
  return { layers, map: impl as unknown as MapLibreMap };
}
function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}

test("layer: a payload is only stored; RENDER builds the shell; no read of its own; torn down cleanly", () => {
  let repaints = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(AURORA_LAYER_ID);
  const { loop, step } = manualLoop();
  const hiddenCalls: boolean[] = [];
  const layer = new AuroraShellLayer({ map: fm.map, loop, onHiddenChange: (h) => hiddenCalls.push(h) });
  layer.setPayload(payload([[-160, 62, 12], [-158, 62, 25]]));
  assert.equal(layer.getCells().length, 0, "stored, not drawn, until the frame loop runs (Law I)");
  step(16);
  assert.equal(layer.getCells().length, 2);
  assert.deepEqual(layer.getCounts(), { drawn: 2, total: 2, capped: false });
  assert.ok(repaints > 0);
  assert.equal(hiddenCalls.length, 1, "the hidden state is reported once on the first frame");
  assert.equal(liveLayers().some((l) => l.id === AURORA_LAYER_ID), true);
  layer.setPayload({});
  step(16);
  assert.equal(layer.getCells().length, 0, "a payload with no aurora clears the shell, never leaves the old one up");
  layer.dispose();
  layer.dispose();
  assert.equal(fm.layers.has(AURORA_LAYER_ID), false);
  assert.equal(liveLayers().some((l) => l.id === AURORA_LAYER_ID), false, "teardown leaves the live registry");
  layer.setPayload(payload([[-160, 62, 12]]));
  step(16);
  assert.equal(layer.getCells().length, 0, "a disposed layer ignores late payloads");
});
