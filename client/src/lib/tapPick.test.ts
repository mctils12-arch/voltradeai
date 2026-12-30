import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { candidatesAt, decide, decideAgain, decideHeld, HOVER_MS, lookPace, REST_MS, withPicked, featureLabel, inFront, layerHeights, layerNamer, lineDistance, ownPick, reach, registerOwnPicker, taken, type Candidate, type PickMap, type Pt } from "./tapPick";
import { attachLayerInteractions, registerClickTarget } from "./mapInteractions";
import type { LinePickFeature } from "./linePick";
import { LEAD_ICON } from "./standingSymbols";

// a flat map: 1 degree = 100 px, y down
type F = LinePickFeature & { half?: number; box?: [number, number, number, number] };
const point = (layer: string, x: number, y: number, name: string, half = 8): F => ({ layer: { id: layer, type: "symbol" }, geometry: { type: "Point", coordinates: [x / 100, -y / 100] }, properties: { name }, half });
const line = (layer: string, a: Pt, b: Pt, name: string): F => ({ layer: { id: layer, type: "line" }, geometry: { type: "LineString", coordinates: [[a.x / 100, -a.y / 100], [b.x / 100, -b.y / 100]] }, properties: { name } });
const area = (layer: string, name: string): F => ({ layer: { id: layer, type: "fill" }, geometry: { type: "Polygon", coordinates: [] }, properties: { name } });
/** how wide each question to the map was, px */
const asked: number[] = [];
const askedOf: (string[] | undefined)[] = [];
function fake(features: F[], hidden: string[] = [], offAtZoom: string[] = []): PickMap {
  const ids = Array.from(new Set(features.map((f) => f.layer!.id!)));
  const map: PickMap = {
    getLayersOrder: () => ids,
    getLayer: (id) => ({ type: features.find((f) => f.layer!.id === id)?.layer!.type, isHidden: () => offAtZoom.includes(id) }),
    getZoom: () => 9,
    project: ([lng, lat]) => ({ x: lng * 100, y: -lat * 100 }),
    unproject: ([x, y]) => ({ lng: x / 100, lat: -y / 100 }),
    getPaintProperty: (id) => (hidden.includes(id) ? 0 : undefined),
    getLayoutProperty: (id, prop) => (id.includes("label") && prop === "text-field" ? "{name}" : undefined),
    queryRenderedFeatures(at, options) {
      askedOf.push(options?.layers);
      // as MapLibre reads it: anything but an array (or its own Point) asks for the whole screen
      const [a, b] = !Array.isArray(at) ? [[0, 0], [1000, 1000]] : typeof at[0] === "number" ? [at, at] as number[][] : at as number[][];
      asked.push(Array.isArray(at) ? b[0] - a[0] : Infinity);
      const box = { x0: a[0], y0: a[1], x1: b[0], y1: b[1] };
      const mid = { x: (box.x0 + box.x1) / 2, y: (box.y0 + box.y1) / 2 }, r = (box.x1 - box.x0) / 2;
      return features.filter((f) => {
        if (options && !options.layers.includes(f.layer!.id!)) return false;
        if (f.layer!.type!.startsWith("fill")) return !f.box || (f.box[0] <= box.x1 && f.box[2] >= box.x0 && f.box[1] <= box.y1 && f.box[3] >= box.y0);
        if (f.layer!.type === "line") return lineDistance(map, mid, f.geometry) <= r + 1;
        const q = map.project(f.geometry!.coordinates as [number, number]), h = f.half ?? 8;
        return q.x + h >= box.x0 && q.x - h <= box.x1 && q.y + h >= box.y0 && q.y - h <= box.y1;
      });
    },
  };
  for (const f of features) registerClickTarget(map, f.layer!.id!, () => {});
  return map;
}
const at = (map: PickMap, x: number, y: number, coarse = true) => decide(candidatesAt(map, { x, y }, coarse, (id) => id), coarse);
const name = (p: ReturnType<typeof at>) => (!p ? null : p.kind === "list" ? p.items.map((i) => i.label) : p.label);

test("the nearest mark wins, whatever order the layers are in, and a near miss counts", () => {
  const a = point("plants-pt", 100, 100, "Plant"), b = point("sites-pt", 130, 100, "Site");
  for (const fs of [[a, b], [b, a]]) {
    assert.equal(name(at(fake(fs), 108, 100)), "Plant");
    assert.equal(name(at(fake(fs), 124, 100)), "Site");
    assert.equal(name(at(fake(fs), 100, 116)), "Plant", "16 px off, on nothing painted");
  }
  assert.equal(at(fake([a]), 100, 130), null, "30 px away is not a tap on it");
  assert.equal(at(fake([a]), 100, 116, false), null, "a mouse is more exact than a finger");
});

test("a solid standing in an area is picked, not the area round it; beside it the area answers", () => {
  const tank: F = { layer: { id: "cushing-tanks-shell", type: "fill-extrusion" }, geometry: { type: "Polygon", coordinates: [[[0.9, -0.9], [1.1, -0.9], [1.1, -1.1], [0.9, -1.1], [0.9, -0.9]]] }, properties: { name: "Oil tank" }, box: [90, 90, 110, 110] };
  const field = area("airport-area", "Airfield"), m = fake([field, tank]);
  assert.equal(name(at(m, 105, 95)), "Oil tank");
  assert.equal(name(at(m, 116, 100)), "Airfield", "a near miss of a solid is not a hit");
  const c = candidatesAt(m, { x: 105, y: 95 }, true, (id) => id)[0];
  assert.ok(c.at && Math.abs(c.at[0] - 1) < 1e-9 && Math.abs(c.at[1] + 1) < 1e-9, "its ring goes round its middle");
  assert.equal(layerNamer([{ id: "tank_fill", name: "Oil tank levels (Cushing)" }])("cushing-tanks-shell"), "Oil tank levels");
});

test("a mark wins over the line and the area under it; an area answers where nothing else is near", () => {
  const map = fake([area("alerts-fill", "Flood Watch"), line("cables-line", { x: 0, y: 112 }, { x: 300, y: 112 }, "Cable"), point("sites-pt", 100, 100, "Site")]);
  assert.equal(name(at(map, 100, 108)), "Site", "the line is nearer by 4 px: the mark still wins");
  assert.equal(name(at(map, 200, 114)), "Cable");
  assert.equal(name(at(map, 200, 126)), "Flood Watch", "14 px from the line, inside the area");
  assert.equal(name(at(map, 119, 112)), "Cable", "on the line, 22 px from the mark");
});

test("on the tilted map a tap on a standing symbol's sign picks it, up above its spot", () => {
  const stands = (layer: string, x: number, y: number, label: string): F => {
    const f = point(layer, x, y, label, 40);
    return { ...f, layer: { ...f.layer, layout: { "icon-image": { name: "vt-dam^#ef4444" }, "icon-size": 0.7 } } } as F;
  };
  const dam = stands("dams-pt", 100, 100, "Dam");
  for (const coarse of [true, false]) {
    assert.equal(name(at(fake([dam]), 100, 74, coarse)), "Dam", "on its sign");
    assert.equal(name(at(fake([dam]), 100, 100, coarse)), "Dam", "at its foot");
  }
  assert.equal(at(fake([point("dams-pt", 100, 100, "Dam", 40)]), 100, 74, false), null, "a flat one is not up there");
  assert.equal(name(at(fake([dam, point("sites-pt", 160, 74, "Site")]), 156, 74)), "Site", "the nearest still wins");
});

test("a city's name on its thin line is still only a name: a line on the map goes first", () => {
  const map = fake([line("cables-line", { x: 0, y: 100 }, { x: 300, y: 100 }, "Cable"), point("places-label", 100, 100, "Charlotte")]);
  const flat = map.getLayoutProperty;
  map.getLayoutProperty = (id, prop) => (id === "places-label" && prop === "icon-image" ? LEAD_ICON : flat(id, prop));
  assert.equal(name(at(map, 104, 101)), "Cable");
});

test("what is painted at the very spot is asked for the spot, not for the whole screen", () => {
  asked.length = 0;
  const edge = { ...area("alerts-fill", "Flood Watch"), box: [110, 0, 900, 900] as [number, number, number, number] };
  assert.equal(at(fake([edge]), 100, 100), null, "10 px outside the area: not in it");
  assert.equal(name(at(fake([edge]), 112, 100)), "Flood Watch");
  assert.deepEqual([...new Set(asked)].sort((a, b) => a - b), [0, 44]);
  // a line near the tap keeps its real distance: the nearer one wins, not the one drawn last
  const far = line("pipes-line", { x: 0, y: 114 }, { x: 300, y: 114 }, "Pipe"), near = line("cables-line", { x: 0, y: 105 }, { x: 300, y: 105 }, "Cable");
  for (const fs of [[far, near], [near, far]]) assert.equal(name(at(fake(fs), 100, 100)), "Cable");
  // MapLibre's own rule, which the map above follows
  assert.match(readFileSync("node_modules/maplibre-gl/src/ui/map.ts", "utf8"), /const isGeometry = geometryOrOptions instanceof Point \|\| Array\.isArray\(geometryOrOptions\);\s*const geometry = isGeometry \? geometryOrOptions : \[\[0, 0\], \[this\.transform\.width, this\.transform\.height\]\];/);
});

test("two about as near: the reader chooses, nearest first, with what lies under them after", () => {
  const map = fake([area("alerts-fill", "Flood Watch"), point("sites-pt", 100, 100, "Site"), point("plants-pt", 104, 100, "Plant")]);
  assert.deepEqual(name(at(map, 101, 100)), ["Site", "Plant", "Flood Watch"]);
  assert.deepEqual(name(at(fake([area("a-fill", "A"), area("b-fill", "B")]), 5, 5)), ["A", "B"]);
  // the same thing drawn by two layers of one card is one thing
  const twice = fake([]);
  const both = [point("x-sym", 50, 50, "One"), point("x-lo", 50, 50, "One")];
  const m = fake(both), h = () => {};
  for (const f of both) registerClickTarget(m, f.layer!.id!, h);
  assert.equal(name(at(m, 52, 50)), "One");
  assert.equal(at(twice, 1, 1), null);
});

test("what can't be seen, has no card, or is only a backdrop is not picked", () => {
  const a = point("sites-pt", 100, 100, "Site");
  assert.equal(at(fake([a], ["sites-pt"]), 100, 100), null, "faded out");
  const border = line("ne-boundaries", { x: 0, y: 100 }, { x: 300, y: 100 }, "Border");
  assert.equal(at(fake([border]), 50, 100), null, "left to the line picker");
  assert.equal(name(at(fake([area("alerts-fill", "Flood Watch"), border]), 50, 100)), "Flood Watch");
});

test("a mark's name can be tapped too; a big empty picture around it can't", () => {
  assert.equal(name(at(fake([point("town-label", 100, 100, "Town", 40)]), 135, 100)), "Town");
  assert.equal(at(fake([point("sites-pt", 100, 100, "Site", 40)]), 135, 100), null);
});

test("planes, satellites and junk drawn by their own layers are measured with the rest; moving things get 3 px", () => {
  const map = fake([point("sites-pt", 100, 100, "Site")]);
  const off = registerOwnPicker(map, "space_junk", { name: "Space junk", near: () => [{ index: 7, dist: 6, label: "DEB 7" }] });
  const p = at(map, 114, 100) as Candidate;
  assert.deepEqual([p.kind, p.label, p.index], ["own", "DEB 7", 7]);
  assert.equal(ownPick({ __vtPick: p }, "space_junk"), 7);
  assert.equal(ownPick({ __vtPick: p }, "orbital_sats"), null);
  assert.equal(ownPick({}, "space_junk"), undefined);
  assert.deepEqual(name(at(map, 103, 100)), ["Site", "DEB 7"], "3 px from the site, 6 from a moving piece: as near as each other");
  assert.ok(taken({ __vtPick: p }) && taken({ __vtAirClaim: true }) && !taken({}));
  off();
  assert.equal(name(at(map, 114, 100)), "Site");
});

test("at different heights the one in front of the eye is meant, and what flies above the eye comes last", () => {
  const plane = point("aircraft-sym", 102, 100, "UAL1"), ship = point("vessels-sym", 100, 100, "Ship"), site = point("sites-pt", 99, 100, "Site");
  plane.properties = { ...plane.properties, alt: 10_000 };
  const map = fake([ship, plane, site]);
  const off = registerOwnPicker(map, "orbital_sats", { name: "Satellites", near: () => [{ index: 3, dist: 4, label: "SAT 3", height: 550_000 }] });
  const all = candidatesAt(map, { x: 100, y: 100 }, true, (id) => id);
  const from = (eyeM: number) => name(decide(all, true, eyeM));
  assert.equal(from(9_000_000), "SAT 3", "from space");
  assert.equal(from(300_000), "UAL1", "under the satellites, above the planes");
  assert.deepEqual(from(5_000), ["Ship", "Site", "UAL1", "SAT 3"], "close in: two things on the ground, then what is overhead");
  off();
  assert.equal(name(at(fake([plane]), 102, 100)), "UAL1", "overhead and alone, it is still picked");
  plane.properties = { ...plane.properties, ground: true };
  assert.equal(name(decide(candidatesAt(fake([ship, plane]), { x: 100, y: 100 }, true, (id) => id), true, 300_000))?.length, 2, "a parked plane is on the ground");
});

test("height only settles what a finger can't well tell apart", () => {
  const map = fake([point("vessels-sym", 100, 100, "Ship")]);
  registerOwnPicker(map, "orbital_sats", { name: "Satellites", near: () => [{ index: 3, dist: 12, label: "SAT 3", height: 550_000 }] });
  assert.equal(name(decide(candidatesAt(map, { x: 101, y: 100 }, true, (id) => id), true, 9_000_000)), "Ship");
  const plane = point("aircraft-sym", 109, 100, "UAL1"); plane.properties = { ...plane.properties, alt: 10_000 };
  const over = (x: number) => name(decide(candidatesAt(fake([point("sites-pt", 100, 100, "Site"), plane]), { x, y: 100 }, true, (id) => id), true, 300_000));
  assert.deepEqual([over(97), over(102), over(105)], ["Site", "UAL1", "UAL1"], "on the site's far side it is the site");
  assert.deepEqual([550_000, 10_000, 0, undefined, -4_000].map((height) => inFront({ height }, 9e6)), [3, 2, 1, 1, 0]);
});

test("space junk over a sea cable or a border: the junk, out to where the finger is plainly on the line", () => {
  const line = (id: string, props: object) => ({ layer: { id, type: "line" }, properties: props, geometry: { type: "LineString", coordinates: [[1, 0], [1, -2]] } });
  const map = fake([line("submarine-cables-active", { id: "t:marea:1:0:0" }), line("ne-boundaries", { name: "Canada" })] as never);
  let off = 0;
  registerOwnPicker(map, "space_junk", { name: "Space junk", near: (_p, r) => (off <= r ? [{ index: 3, dist: off, label: "DEB 3", height: 800_000 }] : []) });
  const by = (px: number, coarse: boolean) => { off = px; const d = decide(candidatesAt(map, { x: 100, y: 100 }, coarse, (id) => id), coarse, 9_000_000); return d && d.kind !== "list" ? d.label : name(d); };
  assert.deepEqual([0, 6, 12, 17].map((px) => by(px, true)), ["DEB 3", "DEB 3", "DEB 3", "DEB 3"], "a finger");
  assert.deepEqual([0, 4, 8, 10].map((px) => by(px, false)), ["DEB 3", "DEB 3", "DEB 3", "DEB 3"], "a mouse");
  assert.equal(by(21, true), "Marea", "the finger is on the cable");
});

test("a name on the map comes after every mark and line near the finger, and before areas", () => {
  const bay = point("places-label", 100, 100, "Ensenada de Cazones", 40), map = fake([bay, area("alerts-fill", "Flood Watch")]);
  assert.equal(name(at(map, 100, 100)), "Ensenada de Cazones");
  const off = registerOwnPicker(map, "orbital_sats", { name: "Satellites", near: () => [{ index: 3, dist: 9, label: "SAT 3", height: 500_000 }] });
  for (const coarse of [true, false]) assert.equal(name(at(map, 100, 100, coarse)), "SAT 3", "the finger is on the name, 9 px from the satellite");
  off();
  assert.equal(name(at(fake([bay, point("sites-pt", 110, 100, "Site")]), 100, 100)), "Site");
  assert.equal(name(at(fake([bay, line("cable", { x: 0, y: 114 }, { x: 300, y: 114 }, "Marea")]), 100, 100)), "Ensenada de Cazones", "a line has to be nearer than 9 px");
});

test("while a satellite has the camera only space answers, right under the tap", () => {
  const map = fake([point("places-label", 100, 100, "Ensenada de Cazones", 40), point("vessels-sym", 101, 100, "Ship"), area("alerts-fill", "Flood Watch")]);
  let junk = 4;
  registerOwnPicker(map, "space_junk", { name: "Space junk", near: () => [{ index: 7, dist: junk, label: "DEB 7", height: 800_000 }] });
  registerOwnPicker(map, "orbital_sats", { name: "Satellites", near: () => [{ index: 3, dist: 0, label: "SAT 3", height: 500_000 }] });
  const all = () => candidatesAt(map, { x: 100, y: 100 }, false, (id) => id), held = { front: 3, coarse: false, not: (c: Candidate) => c.layerId === "orbital_sats" };
  assert.equal(name(decideHeld(all(), held)), "DEB 7");
  junk = 8;
  assert.deepEqual(decideHeld(all(), held), { kind: "list", items: [] }, "a tap beside it lets go of the satellite and opens nothing");
  assert.equal(name(decideHeld(all(), { ...held, front: 1, not: (c) => c.kind === "own" })), "Ship", "on a picked ship's large picture another ship still answers, a name does not");
});

test("a second tap on the picked thing lists what else is there", () => {
  const plane = point("aircraft-sym", 102, 100, "UAL1"), ship = point("vessels-sym", 100, 100, "Ship");
  plane.properties = { ...plane.properties, alt: 10_000 };
  const all = candidatesAt(fake([ship, plane]), { x: 100, y: 100 }, true, (id) => id), first = decide(all, true, 300_000) as Candidate;
  assert.equal(first.label, "UAL1");
  assert.deepEqual(name(decideAgain(first, all, first)), ["UAL1", "Ship"]);
  assert.equal(decideAgain(first, all, null), first);
  assert.equal(decideAgain(first, [first], first), first, "nothing else there");
  // straight after a move the map does not find the icon under its own ring
  const gone = candidatesAt(fake([ship]), { x: 100, y: 100 }, true, (id) => id), back = withPicked(gone, first, { x: 101, y: 100 }, { x: 100, y: 100 }, true);
  assert.deepEqual(name(decideAgain(decide(back, true, 300_000), back, first)), ["UAL1", "Ship"]);
  assert.equal(withPicked(gone, first, { x: 140, y: 100 }, { x: 100, y: 100 }, true), gone, "the ring is elsewhere");
});

test("a sea cable is named from its id, and a bare id names nothing", () => {
  assert.deepEqual(["t:marea:197:0:0", "t:grace-hopper:5:1", "e:shomcables:476", 12, "KJFK"].map((id) => featureLabel({ id })), ["Marea", "Grace hopper", "", "", "KJFK"]);
});

test("heights come from the registry", () => {
  const h = layerHeights(JSON.parse(readFileSync("datacore/layers.json", "utf8")).layers);
  assert.deepEqual([h("vessels-sym"), h("aircraft-sym-lo"), h("submarine-cables-active"), h("something-new-pt")], [0, 18288, -8000, undefined]);
  assert.ok(h("orbital_sats")! > 1e8);
});

test("a layer's own handler answers only when it was picked", () => {
  const heard: string[] = [], on: Record<string, (e: unknown) => void> = {};
  const map = { on: (t: string, id: string, h: (e: unknown) => void) => { on[`${t}:${id}`] = h; }, off: () => {}, getCanvas: () => ({ style: { cursor: "" } }) };
  attachLayerInteractions(map, "alerts-fill", () => heard.push("alert"));
  const pick = { kind: "point" } as Candidate;
  on["click:alerts-fill"]({ originalEvent: { __vtPick: pick } });
  assert.deepEqual(heard, []);
  on["click:alerts-fill"]({ originalEvent: { __vtPick: pick }, vtChosen: true });
  on["click:alerts-fill"]({ originalEvent: {} });
  assert.deepEqual(heard, ["alert", "alert"], "chosen, or a click nobody decided");
});

test("a finger reaches further than a mouse, and every reach is within a fingertip", () => {
  const f = reach(true), m = reach(false);
  assert.ok(f.point > m.point && f.line > m.line && f.point <= 24);
});

test("the list calls each layer by its name in the Layers list", () => {
  const registry = JSON.parse(readFileSync("datacore/layers.json", "utf8")).layers as Array<{ id: string; name: string }>;
  const n = layerNamer(registry);
  assert.equal(n("pp-points"), "US power plants");
  assert.equal(n("aircraft-sym-lo"), "Live aircraft");
  assert.equal(n("powergrid_hifld_sub-pt"), "US Substations — HIFLD");
  assert.equal(n("submarine-cables-active"), "Submarine cables");
  assert.equal(n("qh-pts"), "Earthquakes 1900–now");
  assert.equal(n("something-new-pt"), "Something new");
  // ids used in pages/datamap.tsx that name no registry layer read as shorthand ("Wv"): they belong in NAMED_FOR
  const src = readFileSync("client/src/pages/datamap.tsx", "utf8");
  const names = new Set(registry.map((l) => l.name.replace(/\s*\(.*$/, "")));
  const used = Array.from(src.matchAll(/attachLayerInteractions\(\s*map[^,]*,\s*"([^"]+)"/g), (m) => m[1]);
  assert.ok(used.length > 25);
  assert.deepEqual(used.filter((id) => !names.has(n(id)) && id !== "portdwell-labels"), []);
});

test("the look under a moving mouse waits for the mouse to rest where it takes long, and only there", () => {
  assert.deepEqual([0, 5, 16].map((ms) => lookPace(ms).atRest), [false, false, false]);
  assert.deepEqual(lookPace(5).after, HOVER_MS);
  assert.deepEqual(lookPace(250), { after: REST_MS, atRest: true });
});

test("only layers that open something are asked, and the picks are those of asking about all of them", () => {
  const seed = (n: number) => () => { n = (n * 1103515245 + 12345) & 0x7fffffff; return n / 0x7fffffff; };
  const kinds = ["plants-pt", "sites-pt", "city-label", "cables-line", "ne-borders-line", "trail-line", "vt-picked-pt", "alerts-fill", "nobody-pt"];
  let picks = 0;
  for (let run = 0; run < 60; run++) {
    const r = seed(run + 1), xy = () => [r() * 200, r() * 200];
    const fs = Array.from({ length: 14 }, (_, i) => {
      const id = kinds[Math.floor(r() * kinds.length)], [x, y] = xy(), [u, v] = xy();
      return id.endsWith("-line") ? line(id, { x, y }, { x: u, y: v }, `L${i}`) : id.endsWith("-fill") ? { ...area(id, `A${i}`), box: [x, y, x + 60, y + 60] } as F : point(id, x, y, `P${i}`);
    });
    const map = fake(fs), all = Object.assign(fake(fs), { getLayersOrder: undefined });
    for (const m of [map, all]) registerClickTarget(m, "nobody-pt", () => {})();
    for (let k = 0; k < 12; k++) {
      const [x, y] = xy(), coarse = k % 2 === 0;
      const brief = (m: PickMap) => candidatesAt(m, { x, y }, coarse, (id) => id).map((c) => [c.layerId, c.label, c.kind, c.on]);
      askedOf.length = 0;
      const got = brief(map);
      assert.ok(askedOf.every((l) => l && !l.some((id) => /^(ne-|trail-|vt-)/.test(id))));
      assert.deepEqual(got, brief(all));
      picks += got.length;
    }
  }
  assert.ok(picks > 200, `${picks} picks`);
});

test("a layer the map no longer draws at this zoom is not picked, and with nothing to ask the map is left alone", () => {
  const a = point("plants-pt", 100, 100, "Plant");
  askedOf.length = 0;
  assert.equal(at(fake([a], [], ["plants-pt"]), 100, 100), null);
  assert.equal(askedOf.length, 0);
  assert.equal(name(at(fake([a]), 100, 100)), "Plant");
});
