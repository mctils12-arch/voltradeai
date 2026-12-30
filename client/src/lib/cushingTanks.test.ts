// Oil tank levels: what is drawn and said. npx tsx --test client/src/lib/cushingTanks.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  HUB_UNTIL_ZOOM, TANKS_FROM_ZOOM, TANK_CLICK_LAYERS, TANK_HUB_LAYER, TANK_LEVELS, TANK_OIL_LAYER, TANK_SHELL_LAYER, TANK_UNREAD_COLOR,
  addTankLayers, hubDetail, levelColor, removeTankLayers, roundBbl, tankDetail, tankGeo, tankLayerDefs, tankRing, tankStatusNote, type Tank, type TankDoc,
} from "./cushingTanks.ts";
import { pickLabel } from "./pickLabels.ts";

const T = (id: string, more: Partial<Tank> = {}): Tank => ({ id, lon: -96.75, lat: 35.94, r: 40, wall: 15, k: "r", pct: 62, date: "2026-12-24", ...more });
const bare = (id: string, k: Tank["k"]): Tank => { const { pct: _p, date: _d, ...t } = T(id, { k }); return t; };
const doc: TankDoc = {
  checked: "2026-12-30T10:10:00+00:00", picture: "2026-12-24", tanks: [T("a"), T("low", { pct: 0 }), bare("shut", "f"), bare("tiny", "s"), bare("dark", "n")],
  hub: [{ date: "2026-12-19", mbbl: 27.7, pictures: 3 }, { date: "2026-12-24", mbbl: 28.3, pictures: 3 }], eia: [["2026-12-18", 25.452]],
  accuracy: { tank: { typicalPoints: 2, within10Share: 0.88, over20Share: 0.09, tanks: 105 }, hub: { averageMbbl: 2.0, readings: 129, from: "2023-01", to: "2026-10" }, combined: { averageMbbl: 0.8, countAloneMbbl: 1.0 } },
  combined: { mbbl: 25.7, date: "2026-12-24", week: "2026-12-18", count: 25.452 },
  counts: { r: 2, f: 1, s: 1, n: 1 },
};

test("a tank is drawn at its true size", () => {
  const ring = tankRing(-96.75, 35.94, 40);
  assert.deepEqual(ring[0], ring[ring.length - 1], "closed");
  const w = (Math.max(...ring.map((p) => p[0])) - Math.min(...ring.map((p) => p[0]))) * 111_320 * Math.cos((35.94 * Math.PI) / 180);
  const h = (Math.max(...ring.map((p) => p[1])) - Math.min(...ring.map((p) => p[1]))) * 110_950;
  assert.ok(Math.abs(w - 80) < 0.5 && Math.abs(h - 80) < 0.5, `${w} x ${h}`);
});

test("the oil stands as high as the reading; a tank without a level is grey and carries no number anywhere", () => {
  const g = tankGeo(doc), by = Object.fromEntries(g.shells.features.map((f) => [f.properties.id, f.properties]));
  assert.equal(by.a.oil, 9.3); assert.equal(by.a.color, levelColor(62)); assert.equal(by.a.text, "62%");
  assert.ok(Number(by.low.oil) > 0, "an empty tank's colour still shows");
  assert.equal(by.low.text, "<5%", "a reading within its own error of empty is not given as a figure");
  const low = tankDetail(doc.tanks[1], doc, "imperial");
  assert.equal(low.title, "Oil tank, under 5% full"); assert.equal(low.stats[1].value, "<24,000"); assert.match(low.peek, /^Under 5% full on Dec 24/);
  assert.ok(g.shells.features.filter((f) => f.properties.in).every((f) => f.properties.k === "r"), "only a tank with a level has oil in it");
  for (const id of ["shut", "tiny", "dark"]) {
    assert.equal(by[id].color, TANK_UNREAD_COLOR);
    for (const k of ["pct", "oil", "text"]) assert.ok(!(k in by[id]), `${id} ${k}`);
    const c = tankDetail(doc.tanks.find((t) => t.id === id)!, doc, "imperial");
    assert.doesNotMatch(JSON.stringify([c.title, c.subtitle, c.stats, c.peek, c.body]), /% full|\d%/, id);
    assert.ok(!c.facts.some((f) => /Oil/.test(f.label)), id);
    assert.equal(c.tankPanel, "");
    assert.match(c.subtitle, { shut: /closed roof/, tiny: /too small/, dark: /no clear picture/ }[id]!, "the reason stands at the top of the card");
  }
  assert.deepEqual(g.points.features.map((f) => f.properties.id), ["a", "low"]);
  assert.equal(g.hub.features[0].properties.text, "28M barrels");
});

test("one hue, light to dark, with every level in exactly one step", () => {
  const lum = (h: string) => [1, 3, 5].reduce((s, i, k) => s + [0.2126, 0.7152, 0.0722][k] * parseInt(h.slice(i, i + 2), 16), 0);
  for (let i = 1; i < TANK_LEVELS.length; i++) { assert.ok(lum(TANK_LEVELS[i].color) < lum(TANK_LEVELS[i - 1].color) - 20); assert.equal(TANK_LEVELS[i].from, TANK_LEVELS[i - 1].to); }
  assert.equal(levelColor(0), TANK_LEVELS[0].color); assert.equal(levelColor(20), TANK_LEVELS[1].color); assert.equal(levelColor(100), TANK_LEVELS[4].color);
});

test("the card says the level, the picture's date, how sure it is, and that it is no signal; in both unit systems", () => {
  const c = tankDetail(doc.tanks[0], doc, "imperial");
  assert.equal(c.title, "Oil tank, about 62% full");
  assert.match(c.subtitle, /Dec 24, 2026/);
  assert.match(c.body, /half of such tanks read within about 2 points of the true level and 88% within 10 points\. 9% were more than 20 points off/);
  assert.match(c.body, /not a trading signal/);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Oil in it"], "about 290,000 barrels"); // pi 40² 15 m³ x 0.62
  assert.equal(f["Holds up to"], "about 470,000 barrels");
  assert.match(f["Tank"], /262 ft wide, 49 ft high/);
  assert.match(tankDetail(doc.tanks[0], doc, "metric").facts.find((x) => x.label === "Tank")!.value, /80 m wide, 15 m high/);
});

test("the hub's card puts the total beside the government's count, each with its date, and says how far off it runs", () => {
  const c = hubDetail(doc), f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["From pictures alone"], "about 28 million barrels, Dec 24, 2026");
  assert.equal(f["Government's count"], "25.5 million barrels, week ending Dec 18, 2026");
  assert.equal(f["Tanks with a level"], "2 of 5");
  assert.equal(f["Count and pictures combined"], "about 26 million barrels, Dec 24, 2026");
  assert.deepEqual(c.stats.map((s) => [s.label, s.value]), [["Pictures alone", "~28M"], ["Combined", "~26M"], ["Government", "25.5M"]], "each total under its own name");
  assert.match(c.body, /From pictures alone: over 129 pictures from 2023 to 2026, the total was on average 2 million barrels off/);
  assert.match(c.body, /on average 0\.8 million barrels off, against 1\.0 for that last count alone, so it leans on the count/);
  const alone = hubDetail({ ...doc, combined: null });
  assert.doesNotMatch(JSON.stringify([alone.stats, alone.facts, alone.body]), /ombined/);
  assert.match(c.body, /not a trading signal/);
  assert.match(tankStatusNote(doc), /2 tanks read, newest clear picture Dec 24, 2026\. About 28 million barrels/);
  for (const text of [c.body, tankStatusNote(doc), tankDetail(doc.tanks[0], doc).body]) assert.doesNotMatch(text, /[—–]|undefined|NaN/);
});

test("barrels are rounded to what the reading can carry", () => {
  assert.deepEqual([293_412, 74_300, 5_120, 0].map(roundBbl), ["290,000", "74,000", "5,000", "0"]);
});

test("on, off, on again leaves nothing behind; far out the hub's symbol, close in the tanks, never neither", () => {
  const src = new Map<string, unknown>(), lay = new Map<string, unknown>();
  const map = { getSource: (i: string) => src.get(i), addSource: (i: string, s: unknown) => void src.set(i, s), removeSource: (i: string) => void src.delete(i),
    getLayer: (i: string) => lay.get(i), addLayer: (d: unknown) => void lay.set((d as { id: string }).id, d), removeLayer: (i: string) => void lay.delete(i) };
  for (let i = 0; i < 2; i++) {
    addTankLayers(map, doc, "#fbbf24"); addTankLayers(map, doc, "#fbbf24");
    assert.equal(src.size, 3); assert.equal(lay.size, 4);
    assert.ok(TANK_CLICK_LAYERS.every((l) => lay.has(l)));
    assert.ok([...lay.keys()].indexOf(TANK_OIL_LAYER) < [...lay.keys()].indexOf(TANK_SHELL_LAYER), "the oil is drawn before the clear wall round it");
    assert.equal(removeTankLayers(map), true); assert.equal(src.size + lay.size, 0);
  }
  assert.ok(TANKS_FROM_ZOOM < HUB_UNTIL_ZOOM);
  assert.equal(tankLayerDefs("#fbbf24").find((d) => d.id === TANK_HUB_LAYER)!.type, "symbol");
});

test("the list of things under a tap names them", () => {
  assert.equal(pickLabel("cushing-hub", { hub: 1 }), "Cushing oil tanks");
  assert.equal(pickLabel(TANK_SHELL_LAYER, { pct: 62 }), "Oil tank, about 62% full");
  assert.equal(pickLabel(TANK_SHELL_LAYER, { k: "f" }), "Oil tank");
});
