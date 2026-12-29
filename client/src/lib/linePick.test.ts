// Line pick (human 2026-12-10: "click on it and it tell you what it is").
// Run: npx tsx --test client/src/lib/linePick.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  pickLine, lineLayerIds, isNotAPick, clickTargetCandidates, describeLine, formatOsmVoltage,
  humanizeLayerId, tzSidesAt, PICK_RADII_FINE, type LinePickMap, type LinePickFeature,
} from "./linePick.ts";
import { attachLayerInteractions, clickTargetFor, type InteractiveMap } from "./mapInteractions.ts";

// a fake map whose lines sit at fixed screen x positions (vertical lines)
function fakeMap(lines: Array<{ id: string; x: number; props?: Record<string, unknown> }>, extraLayers: Array<{ id: string; type: string }> = []): LinePickMap & { queries: number } {
  const m = {
    queries: 0,
    getStyle: () => ({ layers: [...lines.map((l) => ({ id: l.id, type: "line" })), ...extraLayers] }),
    queryRenderedFeatures(box: [[number, number], [number, number]], opts?: { layers?: string[] }): LinePickFeature[] {
      m.queries++;
      const [[x0], [x1]] = box;
      return lines
        .filter((l) => (!opts?.layers || opts.layers.includes(l.id)) && l.x >= x0 && l.x <= x1)
        .map((l) => ({ layer: { id: l.id, type: "line" }, properties: l.props ?? {} }));
    },
  };
  return m;
}

test("pickLine: a near-miss within tolerance finds the line; far away finds nothing", () => {
  const map = fakeMap([{ id: "cable-active", x: 105 }]);
  assert.equal(pickLine(map, { x: 100, y: 50 }, PICK_RADII_FINE)?.layerId, "cable-active");
  assert.equal(pickLine(map, { x: 50, y: 50 }, PICK_RADII_FINE), null);
});

test("pickLine: the smallest radius wins, so the NEARER of two lines is picked", () => {
  const map = fakeMap([{ id: "far", x: 109 }, { id: "near", x: 102 }]);
  assert.equal(pickLine(map, { x: 100, y: 0 }, PICK_RADII_FINE)?.layerId, "near");
});

test("pickLine: only line layers are queried, and the open plane trail never is", () => {
  const map = fakeMap([{ id: "trail-line", x: 100 }], [{ id: "fires-sym", type: "symbol" }]);
  assert.deepEqual(lineLayerIds(map), []);
  assert.equal(pickLine(map, { x: 100, y: 0 }, PICK_RADII_FINE), null);
});

test("pickLine: a shared border returns every feature of that layer in the box", () => {
  // near a tripoint: two border lines in the box, each naming both of its sides
  const map = fakeMap([{ id: "borders-country", x: 100, props: { k: "b", a: "France", ca: "FR", b: "Spain", cb: "ES" } }, { id: "borders-country", x: 101, props: { k: "b", a: "Spain", ca: "ES", b: "France", cb: "FR" } }]);
  const hit = pickLine(map, { x: 100, y: 0 }, PICK_RADII_FINE)!;
  assert.equal(hit.features.length, 2);
  const card = describeLine(hit.layerId, hit.features)!;
  assert.equal(card.title, "International border");
  assert.equal(card.subtitle, "France — Spain");
});

test("clickTargetCandidates: outline strokes route to the fill/point layer that owns the card", () => {
  assert.deepEqual(clickTargetCandidates("cable-active"), ["cable-active"]);
  const c = clickTargetCandidates("coalmine-outline");
  assert.equal(c[0], "coalmine-outline");
  assert.ok(c.includes("coalmine-fill") && c.includes("coalmine-pt"));
});

test("registry: a layer bound with attachLayerInteractions is reachable for near-miss clicks, and detach removes it", () => {
  const map: InteractiveMap = { on() {}, off() {}, getCanvas: () => ({ style: { cursor: "" } }) };
  let opened = 0;
  const detach = attachLayerInteractions(map, ["pipelines-line"], () => { opened++; });
  const h = clickTargetFor(map, "pipelines-line");
  assert.ok(h, "handler registered");
  h!({ features: [{ properties: {} }], originalEvent: {} });
  assert.equal(opened, 1, "the near-miss reaches the SAME card handler");
  detach();
  assert.equal(clickTargetFor(map, "pipelines-line"), undefined);
});

test("formatOsmVoltage: OSM volts → kV, multi-voltage lines, explicit kV, junk", () => {
  assert.equal(formatOsmVoltage("380000;220000"), "380 / 220 kV");
  assert.equal(formatOsmVoltage("138000"), "138 kV");
  assert.equal(formatOsmVoltage("400"), "0.4 kV", "a bare 400 is 400 V by OSM convention, never 400 kV");
  assert.equal(formatOsmVoltage("400 kV"), "400 kV");
  assert.equal(formatOsmVoltage(""), null);
  assert.equal(formatOsmVoltage("unknown"), null);
});

test("OSM power line card: real tags shown, untagged stays untagged", () => {
  const card = describeLine("powergrid_europe_src-hv", [{ properties: { power: "line", voltage: "400000", name: "Kontek", operator: "Energinet", circuits: "2" } }])!;
  assert.equal(card.kind, "transmission");
  assert.equal(card.title, "Power line");
  assert.match(card.subtitle, /400 kV · Kontek · Energinet/);
  assert.equal(card.stats!.find((s) => s.label === "Circuits")!.value, "2");
  const bare = describeLine("powergrid_us-unknown", [{ properties: { power: "cable", location: "underwater" } }])!;
  assert.equal(bare.title, "Submarine power cable");
  assert.match(bare.subtitle, /voltage untagged/);
  assert.match(bare.body, /OpenStreetMap/);
});

test("state line card names its country", () => {
  const card = describeLine("borders-state", [{ properties: { adm0: "Brazil", iso: "BR" } }])!;
  assert.equal(card.title, "State / province boundary");
  assert.equal(card.subtitle, "Inside Brazil");
});

test("time zone line: the two clocks either side, read from the real zone data", () => {
  // central Kansas (Central) vs eastern Colorado (Mountain) — a few western
  // Kansas counties keep Mountain time, so the east sample sits well inside
  const sides = tzSidesAt([{ lng: -99.0, lat: 38.5 }, { lng: -103.5, lat: 38.5 }], Date.UTC(2026, 11, 10, 15, 0));
  assert.equal(sides.length, 2);
  assert.deepEqual(sides.map((s) => s.offsetMin), [-420, -360], "west→east: MST then CST in December");
  const card = describeLine("tz-borders", [{ properties: { kind: "border" } }], { tzSides: sides })!;
  assert.equal(card.kind, "timezone");
  assert.equal(card.title, "Time zone border");
  assert.match(card.subtitle, /\|/);
  assert.equal(card.stats!.length, 2);
});

test("a line with no card of its own still says what it is", () => {
  const card = describeLine("radiation-area-line", [{ properties: { name: "Exclusion zone", color: "#f00", rank: 3 } }])!;
  assert.equal(card.kind, "line");
  assert.equal(card.title, "Exclusion zone");
  assert.equal(card.subtitle, "Radiation area line");
  assert.ok(!card.facts!.some((f) => /color|rank/i.test(f.label)), "styling fields are hidden");
  assert.equal(humanizeLayerId("coalmine-outline"), "Coalmine outline");
});

test("lines that mark an edge or an estimate have their own card; no card prints the source's field names", () => {
  const anch = describeLine("portdwell-anchorage-line", [{ properties: { id: "a1", port_id: "port_lb", name: "ANCHORAGE GROUND D", source_date: "20230801" } }])!;
  assert.equal(anch.title, "Anchorage Ground D");
  assert.equal(anch.subtitle, "Charted anchorage area");
  assert.deepEqual(anch.facts, [{ label: "Chart date", value: "Aug 1, 2023" }]);
  const ring = describeLine("nuke-ring-year", [{ properties: { y: 1954, kt: 15000 } }])!;
  assert.equal(ring.title, "Estimated blast ring");
  assert.equal(ring.subtitle, "Nuclear test, 1954 · 15,000 kilotons");
  const fov = describeLine("lightning-fov-line", [{ properties: { sat: 19 } }])!;
  assert.equal(fov.title, "Edge of GOES-19 (GOES-East)'s lightning view");
  assert.equal(describeLine("seafloor-confidence-relief-mariana-extent", [{ properties: { region: "mariana" } }])!.subtitle, "Mariana");
  const other = describeLine("some-new-line", [{ properties: { port_id: "x", fid_2: 9, lod: 3 } }], { layerName: "Some layer" })!;
  assert.equal(other.title, "Some layer");
  for (const c of [anch, ring, fov, other]) assert.doesNotMatch(JSON.stringify(c), /port_id|Port id|fid|"lod|Portdwell|Nuke|fov/i);
});

test("a halo, an open float's track, a procedure or the Time Machine's drawing is not picked by itself", () => {
  for (const id of ["pipelines-halo", "argo-track-line", "vt-proc-legs", "replay-straits-line", "replay-tfr-line", "roads-oneway", "trail-line"]) assert.equal(isNotAPick(id), true, id);
  for (const id of ["roads-line", "pipelines", "powergrid_us-hv", "nuke-ring-year"]) assert.equal(isNotAPick(id), false, id);
  assert.deepEqual(lineLayerIds(fakeMap([{ id: "pipelines-halo", x: 1 }, { id: "pipelines", x: 1 }])), ["pipelines"]);
});
