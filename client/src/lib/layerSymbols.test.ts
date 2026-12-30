// The Layers list and the tapped card show the map's own symbols. Run:
// npx tsx --test client/src/lib/layerSymbols.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { iconNames } from "./mapIcons.ts";
import { ROW_SHAPES } from "./rowShapes.ts";
import { layerSymbol, layerSymbolIds, symbolOfFeature, UNDRAWN } from "./layerSymbols.ts";
import { stampClickedSymbol, type ClickStamp } from "./mapInteractions.ts";
import { DAM_HAZARD_COLOR, DAM_KIND_ICON } from "./dams.ts";
import { RESID_BINS, TIDE_ICON } from "./tideGauges.ts";
import { AIR_MONITOR_ICON } from "./airMonitors.ts";
import { DC_ICON } from "./dataCenters.ts";
import { CABLE_SHIP_ICON } from "./cableShips.ts";
import { CAMERA_ICON } from "./cameras.ts";
import { SENSOR_KIND_ICON } from "./oceanSensors.ts";
import { HEIGHT_CLASS_COLOR, TOWER_CLASS_ICON } from "./commTowers.ts";
import { CAP_CLASS_COLOR, TURBINE_KIND_ICON } from "./windTurbines.ts";
import { READER_MAKER_COLOR } from "./plateReaders.ts";
import { MINERAL_CATEGORY_COLOR } from "./criticalMinerals.ts";
import { FLOW_CLASSES } from "./riverGauges.ts";
import { REFINERY_KIND_ICON } from "./refineries.ts";
import { PLATFORM_KIND_ICON } from "./offshorePlatforms.ts";
import { OFF_MAP } from "./filingsPages";   // rows the list leaves out; their symbols stay so a row can be put back

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");

const registry: Array<{ id: string; status: string }> = JSON.parse(readFileSync(new URL("../../../datacore/layers.json", import.meta.url), "utf8")).layers;
/** how far a colour is from gray, 0..255 */
const chroma = (hex: string) => { const v = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)); return Math.max(...v) - Math.min(...v); };

test("every layer in the registry has a drawn symbol in a real colour, never a gray one beside coloured ones", () => {
  assert.ok(registry.length >= 300);
  for (const { id } of registry) {
    const s = layerSymbol(id);
    assert.notDeepEqual(s, UNDRAWN, `${id} has no symbol: give it one in lib/layerSymbols.ts (draw it in lib/rowShapes.ts if the map draws none)`);
    assert.ok(chroma(s.color) >= 45, `${id}: ${s.color} reads as gray`);
  }
  assert.ok(chroma(UNDRAWN.color) >= 45, "a layer newer than the page is coloured too");
  // the drawings are all used, none twice for two different layers' rows
  const used = layerSymbolIds().map((id) => layerSymbol(id).icon).filter((i) => i.startsWith("vt-row-"));
  assert.equal(new Set(used).size, used.length);
  assert.deepEqual(Object.keys(ROW_SHAPES).filter((n) => !used.includes(n)), [UNDRAWN.icon]);
});

test("the row drawings stay out of the map's own registry, and every step of them is well formed", () => {
  const map = new Set(iconNames());
  const ARGS: Record<string, number> = { M: 2, L: 2, H: 1, V: 1, Q: 4, C: 6, Z: 0, O: 3, E: 4, R: 4 };
  for (const [name, steps] of Object.entries(ROW_SHAPES)) {
    assert.ok(name.startsWith("vt-row-") && !map.has(name), name);
    for (const step of steps) {
      const lined = step[0] === "line" || step[0] === "cutLine";
      if (lined) assert.ok(Number(step[1]) > 1, name);
      for (const d of step.slice(lined ? 2 : 1) as string[]) for (const [, cmd, rest] of d.matchAll(/([A-Zz])([^A-Zz]*)/g)) {
        const n = (rest.match(/-?\d*\.?\d+/g) || []).length, k = ARGS[cmd.toUpperCase()];
        assert.ok(k !== undefined && (k ? n > 0 && n % k === 0 : n === 0), `${name}: ${cmd}${rest}`);
      }
    }
  }
});

test("the Layers list shows every layer of an open group, and every layer that is on: nothing waits behind a button", () => {
  assert.doesNotMatch(page, /more — show all|GROUP_ROW_CAP|groupShowAll/);
  assert.match(page, /\{onNow\.map\(/);
  assert.match(page, /\{rows\.map\(renderOffRow\)\}/);
  assert.match(readFileSync(new URL("../index.css", import.meta.url), "utf8"), /\.vt-layer-row \{[^}]*content-visibility: auto; contain-intrinsic-size: auto \d+px;/, "rows out of sight cost no layout or paint");
});

test("every layer row's symbol is a shape the page can draw, in a colour both kinds of symbol accept", () => {
  const names = new Set([...iconNames(), ...Object.keys(ROW_SHAPES)]);
  assert.ok(layerSymbolIds().length >= 50);
  for (const id of layerSymbolIds()) {
    const s = layerSymbol(id);
    assert.ok(names.has(s.icon), `${id}: ${s.icon} is not in the registry`);
    assert.match(s.color, /^#[0-9a-f]{6}$/i, id);
    const planned = registry.some((l) => l.id === id && l.status === "planned");   // listed as coming soon, not wired yet
    if (!planned && !OFF_MAP.has(id)) assert.match(page, new RegExp(`\\b${id}: "`), `${id} is not a layer of the page`);
  }
});

test("a row shows the symbol its own layer draws", () => {
  const own: Record<string, readonly string[]> = {
    dams: Object.values(DAM_KIND_ICON), tide_gauges: [TIDE_ICON], air_monitors: [AIR_MONITOR_ICON], data_centers: [DC_ICON],
    cable_ships: [CABLE_SHIP_ICON], ocean_sensors: Object.values(SENSOR_KIND_ICON), comm_towers: Object.values(TOWER_CLASS_ICON),
    wind_turbines: Object.values(TURBINE_KIND_ICON), refineries: Object.values(REFINERY_KIND_ICON), offshore_platforms: Object.values(PLATFORM_KIND_ICON),
    cameras_caltrans: [CAMERA_ICON],
  };
  for (const [id, icons] of Object.entries(own)) assert.ok(icons.includes(layerSymbol(id).icon), id);
  assert.equal(layerSymbol("sst").icon, "vt-row-seatemp", "a raster has a drawing of its own");
  assert.deepEqual(layerSymbol("constructor"), UNDRAWN);
  assert.equal(layerSymbol("powergrid_eu_fr").icon, layerSymbol("powergrid").icon, "a region wears its family's symbol");
  // a class-coloured layer shows one of its own classes, not a colour the map never uses for it
  assert.ok(Object.values(DAM_HAZARD_COLOR).includes(layerSymbol("dams").color));
  assert.ok(HEIGHT_CLASS_COLOR.includes(layerSymbol("comm_towers").color));
  assert.ok(Object.values(CAP_CLASS_COLOR).includes(layerSymbol("wind_turbines").color));
  assert.ok(Object.values(READER_MAKER_COLOR).includes(layerSymbol("plate_readers").color));
  assert.ok(Object.values(MINERAL_CATEGORY_COLOR).includes(layerSymbol("critical_minerals").color));
  assert.ok(FLOW_CLASSES.some((c) => c.color === layerSymbol("rivergauges").color));
  assert.ok(RESID_BINS.some((b) => b.color === layerSymbol("tide_gauges").color));
});

test("the tapped symbol is read off the feature as maplibre drew it", () => {
  const f = (image: unknown, color: unknown, type = "symbol") => ({ layer: { type, layout: { "icon-image": image }, paint: { "icon-color": color } } });
  // maplibre's own Color: premultiplied 0..1
  assert.deepEqual(symbolOfFeature(f({ name: "vt-quake" }, { r: 1, g: 0.54902, b: 0.258824, a: 1 })), { icon: "vt-quake", color: "#ff8c42" });
  assert.deepEqual(symbolOfFeature(f({ name: "vt-quake" }, { r: 0.5, g: 0.25, b: 0, a: 0.5 })), { icon: "vt-quake", color: "#ff8000" });
  assert.deepEqual(symbolOfFeature(f("vt-dam-arch~#ef4444", { r: 0, g: 0, b: 0, a: 1 })), { icon: "vt-dam-arch", color: "#ef4444" });
  for (const none of [undefined, {}, f({ name: "vt-quake" }, undefined, "circle"), f(undefined, undefined), f({ name: "place-dot" }, undefined)]) assert.equal(symbolOfFeature(none), null);
  // two layers under one tap: the last card opened is the one shown, so the last symbol is too
  const oe: ClickStamp = {};
  stampClickedSymbol(oe, f({ name: "vt-quake" }, "#ffd23f"));
  stampClickedSymbol(oe, f({ name: "vt-volcano" }, "#ff5a6e"));
  assert.equal(oe.__vtFeatSymbol?.icon, "vt-volcano");
  stampClickedSymbol(oe, f(undefined, undefined, "line"));
  assert.equal(oe.__vtFeatSymbol, null, "a line's card never wears the symbol of what lies beside it");
});

test("the page draws both from the shared registry", () => {
  assert.match(page, /const sym = layerSymbol\(id\);/);
  assert.match(page, /data-vt-card-symbol=\{detail\.symbol\.icon\}/);
  assert.match(page, /serveIcons\(map\)/);
  assert.match(page, /if \(panelOpen && layers\.length\) warmIcons\(layers\.map\(\(l\) => layerSymbol\(l\.id\)\), 20\)/, "drawn ahead at the size the rows show");
});
