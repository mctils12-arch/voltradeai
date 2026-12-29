// The tilted map's standing symbols. Run: npx tsx --test client/src/lib/standingSymbols.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import * as styleSpec from "@maplibre/maplibre-gl-style-spec";
import { readFileSync } from "node:fs";
import { iconNames } from "./mapIcons.ts";
import { CITY_NAME_LAYOUT, LAYERS_PER_LOOK, LEAD_ICON, LIE_AT, parseColor, parseStanding, STAND_AT, StandingSymbols, standingLayout, type StandMap } from "./standingSymbols.ts";
import { symbolOfFeature } from "./layerSymbols.ts";
import { damLayerDef } from "./dams.ts";
import { towerLayerDef } from "./commTowers.ts";
import { turbineLayerDef } from "./windTurbines.ts";
import { readerLayerDef } from "./plateReaders.ts";
import { dcLayerDef } from "./dataCenters.ts";
import { cameraLayerSpecs } from "./cameras.ts";
import type { FrameLoop } from "../render/frameCore.ts";

type Def = { id: string; type: string; layout?: Record<string, unknown>; paint?: Record<string, unknown> };
const get = (d: Def) => ({ layout: (p: string) => d.layout?.[p], paint: (p: string) => d.paint?.[p] });
const { createExpression } = styleSpec as unknown as {
  createExpression(e: unknown): { result: string; value: { evaluate(g: { zoom: number }, f: unknown): unknown } } };
const evaluate = (e: unknown, properties: Record<string, unknown>): string => {
  if (typeof e === "string") return e;
  const c = createExpression(e);
  assert.equal(c.result, "success", JSON.stringify(e).slice(0, 200));
  return String(c.value.evaluate({ zoom: 11 }, { type: 1, properties }));
};

test("the standing picture's name is a symbol of the registry in the layer's own colour", () => {
  const names = new Set(iconNames());
  const cases: [Def, Record<string, unknown>][] = [
    [damLayerDef() as unknown as Def, { hz: "H", k: "gravity" }], [towerLayerDef() as unknown as Def, { hc: 2 }], [turbineLayerDef() as unknown as Def, { c: "utility" }],
    [readerLayerDef() as unknown as Def, { mk: "flock", d: 90 }], [dcLayerDef() as unknown as Def, { c: "named" }],
  ];
  for (const [def, props] of cases) {
    const next = standingLayout(get(def));
    assert.ok(next, def.id);
    const id = evaluate(next["icon-image"], props), want = parseStanding(id);
    assert.ok(want, `${def.id}: ${id}`);
    assert.ok(names.has(want.icon), `${def.id}: ${want.icon}`);
    assert.deepEqual(want.color.map(Math.round), parseColor(evaluate(def.paint?.["icon-color"], props))!.map(Math.round), def.id);
    assert.equal(next["icon-anchor"], "bottom");
    assert.equal(next["icon-rotate"], 0);
  }
});

test("a symbol that points somewhere stays flat; one that only turned with the map faces the viewer", () => {
  const base = { "icon-color": "#ffffff" };
  const heading = (icon: string) => standingLayout(get({ id: "x", type: "symbol", layout: { "icon-image": icon, "icon-rotate": ["get", "h"], "icon-rotation-alignment": "map" }, paint: base }));
  for (const icon of ["vt-train", "vt-camera-arrow", "vt-wind-arrow", "vt-cable-end"]) assert.equal(heading(icon), null, icon);
  assert.equal(heading("vt-camera")!["icon-image"], "vt-camera-round^#ffffff");
  assert.equal(heading("vt-plate-reader")!["icon-image"], "vt-plate-reader-round^#ffffff");
  const planes = standingLayout(get({ id: "p", type: "symbol", layout: { "icon-image": ["get", "icon"], "icon-rotate": ["get", "heading"] }, paint: base }));
  assert.equal(planes, null);
});

test("standing symbols that may overlap are drawn near over far; a layer that hides some keeps its ranking", () => {
  const def = (overlap: unknown) => standingLayout(get({ id: "g", type: "symbol", layout: { "icon-image": "vt-gauge", "symbol-sort-key": ["get", "f"], "icon-allow-overlap": overlap }, paint: { "icon-color": "#ffffff" } }))!;
  assert.equal(def(true)["symbol-z-order"], "viewport-y");
  assert.equal("symbol-z-order" in def(false), false);
});

test("a colour that changes with zoom or on hover keeps its layer flat, so no picture is painted per frame", () => {
  const layout = { "icon-image": "vt-quake" };
  assert.equal(standingLayout(get({ id: "a", type: "symbol", layout, paint: { "icon-color": ["interpolate", ["linear"], ["zoom"], 2, "#111111", 9, "#ffffff"] } })), null);
  assert.equal(standingLayout(get({ id: "b", type: "symbol", layout, paint: { "icon-color": ["case", ["boolean", ["feature-state", "hover"], false], "#111111", "#ffffff"] } })), null);
});

test("every camera layer keeps its place: symbols stand, the direction arrow stays on the ground, words are not lost", () => {
  const defs = cameraLayerSpecs() as unknown as Def[];
  const symbols = defs.filter((d) => d.type === "symbol");
  assert.ok(symbols.length >= 4);
  for (const d of symbols) {
    const next = standingLayout(get(d)), icon = JSON.stringify(d.layout?.["icon-image"] ?? "");
    if (icon.includes("vt-camera-arrow") || !icon.includes("vt-")) assert.equal(next, null, d.id);
    else { assert.ok(next, d.id); assert.equal("text-field" in next, false); }
  }
});

test("names along a line face the viewer", () => {
  const road = standingLayout(get({ id: "r", type: "symbol", layout: { "symbol-placement": "line", "text-field": ["get", "ref"] } }));
  assert.deepEqual(road, { "text-pitch-alignment": "viewport", "text-rotation-alignment": "viewport" });
  assert.equal(standingLayout(get({ id: "s", type: "symbol", layout: { "text-field": ["get", "name"] } })), null);
});

test("colours arrive as a hex or as maplibre writes them", () => {
  assert.deepEqual(parseColor("#4d9fff"), [77, 159, 255]);
  assert.deepEqual(parseColor("#fff"), [255, 255, 255]);
  assert.deepEqual(parseColor("rgba(77,159,255,1)"), [77, 159, 255]);
  assert.equal(parseColor("steelblue"), null);
  assert.deepEqual(parseStanding("vt-dam-gravity~#ef4444^rgba(1,2,3,1)"), { icon: "vt-dam-gravity", color: [239, 68, 68] });
  assert.equal(parseStanding("vt-dam-gravity"), null);
});

test("the tapped card reads the same symbol from a standing picture", () => {
  const f = (name: string) => ({ layer: { type: "symbol", layout: { "icon-image": { name } }, paint: { "icon-color": { r: 1, g: 0, b: 0, a: 1 } } } });
  assert.deepEqual(symbolOfFeature(f("vt-quake^rgba(255,0,0,1)")), { icon: "vt-quake", color: "#ff0000" });
  assert.deepEqual(symbolOfFeature(f("vt-buoy~#22d3ee^#22d3ee")), { icon: "vt-buoy", color: "#22d3ee" });
});

/** A map and a frame loop driven by hand. */
function rig(n = 3) {
  const layers = new Map<string, Def>();
  const add = (id: string) => layers.set(id, { id, type: "symbol", layout: { "icon-image": "vt-quake", "icon-allow-overlap": true }, paint: { "icon-color": "#ff0000" } });
  for (let i = 0; i < n; i++) add(`q${i}`);
  layers.set("places-city", { id: "places-city", type: "symbol", layout: { "text-field": ["get", "name"], "text-offset": [0, 0.6] } });
  let pitch = 0, step: (dt: number) => void = () => { /* set below */ }, sets = 0, off = false;
  const map: StandMap = {
    getPitch: () => pitch, getLayersOrder: () => [...layers.keys()], getLayer: (id) => layers.get(id),
    getLayoutProperty: (id, p) => layers.get(id)?.layout?.[p], getPaintProperty: (id, p) => layers.get(id)?.paint?.[p],
    setLayoutProperty: (id, p, v) => { sets++; const l = layers.get(id)!.layout!; if (v === undefined) delete l[p]; else l[p] = v; },
    hasImage: () => false, addImage: () => undefined, on: () => undefined, off: () => { off = true; },
  };
  const loop = { register: (fn: (dt: number) => void) => { step = fn; return () => { step = () => { /* gone */ }; }; } } as unknown as FrameLoop;
  const s = new StandingSymbols({ map, loop, cityNames: ["places-city"] });
  const run = (ms: number) => { for (let t = 0; t < ms; t += 16) step(16); };
  return { layers, add, s, run, tilt: (p: number) => { pitch = p; }, image: (id: string) => layers.get(id)?.layout?.["icon-image"], sets: () => sets, detached: () => off };
}

test("symbols stand past the tilt, lie down under it, and every layer gets back exactly what it had", () => {
  const r = rig(), before = JSON.stringify([...r.layers]);
  r.run(2000);
  assert.equal(r.sets(), 0, "a map seen from above is not touched");
  r.tilt(STAND_AT + 5); r.run(1000);
  assert.equal(r.image("q0"), "vt-quake^#ff0000");
  assert.equal(r.image("places-city"), LEAD_ICON);
  assert.deepEqual(r.layers.get("places-city")!.layout!["text-offset"], CITY_NAME_LAYOUT["text-offset"]);
  const settled = r.sets(); r.run(3000);
  assert.equal(r.sets(), settled, "a settled tilt costs no more changes");
  r.tilt((STAND_AT + LIE_AT) / 2); r.run(1000);
  assert.equal(r.s.standing, true, "between the two marks nothing flips");
  r.tilt(0); r.run(1000);
  assert.equal(JSON.stringify([...r.layers]), before);
});

test("passing through the tilt changes nothing, and many layers are changed a few at a time", () => {
  const r = rig(20);
  r.tilt(60); r.run(100); r.tilt(0); r.run(1000);
  assert.equal(r.sets(), 0);
  r.tilt(60);
  let most = 0, was = 0;
  for (let i = 0; i < 100; i++) { r.run(16); const now = [...r.layers.keys()].filter((id) => String(r.image(id)).includes("^")).length; most = Math.max(most, now - was); was = now; }
  assert.equal(was, 21);
  assert.ok(most <= LAYERS_PER_LOOK, `${most} layers in one frame`);
});

test("a layer switched on, or off and on, while the map is tilted stands too; dispose lays all flat", () => {
  const r = rig();
  r.tilt(60); r.run(1000);
  r.add("late"); r.layers.delete("q1"); r.add("q1"); r.run(1000);
  assert.equal(r.image("late"), "vt-quake^#ff0000");
  assert.equal(r.image("q1"), "vt-quake^#ff0000");
  r.s.dispose();
  assert.equal(r.image("late"), "vt-quake");
  assert.equal(r.image("q0"), "vt-quake");
  assert.equal(r.detached(), true);
});

test("no map event decides anything visual here (Law I)", () => {
  const src = readFileSync(new URL("./standingSymbols.ts", import.meta.url), "utf8");
  assert.deepEqual([...src.matchAll(/map\.on\("([a-z]+)"/g)].map((m) => m[1]), ["styleimagemissing"]);
});
