// The Layers list and the tapped card show the map's own symbols. Run:
// npx tsx --test client/src/lib/layerSymbols.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { iconNames } from "./mapIcons.ts";
import { layerSymbol, layerSymbolIds, symbolOfFeature } from "./layerSymbols.ts";
import { stampClickedSymbol, type ClickStamp } from "./mapInteractions.ts";
import { DAM_KIND_ICON } from "./dams.ts";
import { TIDE_ICON } from "./tideGauges.ts";
import { AIR_MONITOR_ICON } from "./airMonitors.ts";
import { DC_ICON } from "./dataCenters.ts";
import { CABLE_SHIP_ICON } from "./cableShips.ts";
import { CAMERA_ICON } from "./cameras.ts";
import { SENSOR_KIND_ICON } from "./oceanSensors.ts";
import { TOWER_CLASS_ICON } from "./commTowers.ts";
import { TURBINE_KIND_ICON } from "./windTurbines.ts";
import { REFINERY_KIND_ICON } from "./refineries.ts";
import { PLATFORM_KIND_ICON } from "./offshorePlatforms.ts";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");

test("every layer row's symbol is a shape the map can draw, in a colour both kinds of symbol accept", () => {
  const names = new Set(iconNames());
  assert.ok(layerSymbolIds().length >= 50);
  for (const id of layerSymbolIds()) {
    const s = layerSymbol(id)!;
    assert.ok(names.has(s.icon), `${id}: ${s.icon} is not in the registry`);
    assert.match(s.color, /^#[0-9a-f]{6}$/i, id);
    assert.match(page, new RegExp(`\\b${id}: "`), `${id} is not a layer of the page`);
  }
});

test("a row shows the symbol its own layer draws", () => {
  const own: Record<string, readonly string[]> = {
    dams: Object.values(DAM_KIND_ICON), tide_gauges: [TIDE_ICON], air_monitors: [AIR_MONITOR_ICON], data_centers: [DC_ICON],
    cable_ships: [CABLE_SHIP_ICON], ocean_sensors: Object.values(SENSOR_KIND_ICON), comm_towers: Object.values(TOWER_CLASS_ICON),
    wind_turbines: Object.values(TURBINE_KIND_ICON), refineries: Object.values(REFINERY_KIND_ICON), offshore_platforms: Object.values(PLATFORM_KIND_ICON),
    cameras_caltrans: [CAMERA_ICON],
  };
  for (const [id, icons] of Object.entries(own)) assert.ok(icons.includes(layerSymbol(id)!.icon), id);
  assert.equal(layerSymbol("sst"), null, "a raster has no symbol");
  assert.equal(layerSymbol("constructor"), null);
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
});
