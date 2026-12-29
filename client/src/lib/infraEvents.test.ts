// Historic infrastructure events (client/src/lib/infraEvents.ts). Run: npx tsx --test client/src/lib/infraEvents.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  infraEventCard, infraLayerDef, infraEventFilter, infraEventSize, infraEventsVisible, addInfraLayer, applyInfraAxis,
  disposeInfraLayer, infraStatusNote, INFRA_ICON_OFFICIAL, INFRA_ICON_AREA, INFRA_LAYER_ID, INFRA_SOURCE_ID,
  INFRA_ASSET_COLOR, INFRA_RECENT_MS, type InfraDoc,
} from "./infraEvents.ts";
import { iconNames } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const committed: InfraDoc = JSON.parse(readFileSync(path.resolve(here, "../../public/infra/infra_events.json"), "utf8"));
const LIVE = { mode: "live" } as const;
const at = (d: string) => ({ mode: "historical", atMs: Date.parse(`${d}T00:00:00Z`) }) as const;

test("both burst symbols are in the shared icon registry (one source of truth for map and Legend)", () => {
  const names = new Set(iconNames());
  assert.ok(names.has(INFRA_ICON_OFFICIAL) && names.has(INFRA_ICON_AREA));
});

test("the layer is valid MapLibre style and picks the filled burst only for published positions", () => {
  for (const axis of [LIVE, at("2023-01-01")]) {
    const def = infraLayerDef(axis);
    assert.deepEqual(validateStyleMin({ version: 8, sources: { [INFRA_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [def] } as never), []);
  }
  const img = (infraLayerDef(LIVE).layout as Record<string, unknown>)["icon-image"];
  assert.deepEqual(img, ["case", ["==", ["get", "basis"], "official"], INFRA_ICON_OFFICIAL, INFRA_ICON_AREA]);
  assert.equal(infraLayerDef(LIVE).filter, undefined, "LIVE shows every event");
});

test("the Time Machine shows events up to its date, and a just-happened event draws larger", () => {
  assert.equal(infraEventFilter(LIVE), null);
  const a = at("2022-10-01");
  assert.deepEqual(infraEventFilter(a), ["<=", ["get", "t"], a.atMs]);
  assert.equal(infraEventsVisible(committed, at("2022-09-25")), 0, "before Nord Stream: nothing");
  assert.equal(infraEventsVisible(committed, a), 1, "after Nord Stream only");
  assert.equal(infraEventsVisible(committed, LIVE), committed.events.length);
  const size = infraEventSize(a) as unknown[];
  assert.equal(size[0], "interpolate");
  assert.deepEqual(size[4], ["case", [">=", ["get", "t"], a.atMs - INFRA_RECENT_MS], 0.8, 0.5]);
  assert.equal((infraEventSize(LIVE) as unknown[])[4], 0.5);
  const calls: string[] = [];
  const map = { getLayer: () => ({}), getSource: () => ({}), addSource() {}, removeSource() {}, addLayer() {}, removeLayer() {},
    setFilter: (id: string) => { calls.push(`filter:${id}`); }, setLayoutProperty: (id: string, k: string) => { calls.push(`${k}:${id}`); } };
  applyInfraAxis(map, a);
  assert.deepEqual(calls, [`filter:${INFRA_LAYER_ID}`, `icon-size:${INFRA_LAYER_ID}`]);
});

test("every asset type has a colour, and colours are distinct", () => {
  const c = Object.values(INFRA_ASSET_COLOR);
  assert.equal(new Set(c).size, c.length);
});

test("Nord Stream card: published positions cite their notice, blame is reported, every source is linked", () => {
  const card = infraEventCard("nord-stream-2022", committed, "Nord Stream 2 leak, SE of Bornholm")!;
  assert.ok(card);
  const marker = card.facts.find((f) => f.label === "This marker")!.value;
  assert.match(marker, /NAV WARN 230\/22/);
  assert.match(marker, /54-52\.6N 015-24\.6E/);
  const who = card.facts.find((f) => f.label === "Who did it")!.value;
  assert.match(who, /allege|reported/i);
  assert.match(who, /No one has been convicted/);
  assert.equal(card.sourceTag, "REPORTED");
  assert.ok(card.links.length >= 3 && card.links.every((l) => l.href.startsWith("https://")));
  assert.ok(card.facts.some((f) => /line B/.test(f.value) && /idle/.test(f.value)), "the intact string is shown, not as damaged");
  assert.ok(card.facts.some((f) => f.label === "2022-09-26"), "timeline rows are dated");
});

test("a named-area marker says it is not the damage position", () => {
  const card = infraEventCard("red-sea-2024", committed)!;
  const marker = card.facts.find((f) => f.label === "This marker")!.value;
  assert.match(marker, /damage position is not published/);
  assert.equal(card.stats.find((s) => s.label === "Position")!.value, "named area");
});

test("events sharing a point list each other; unknown ids give no card", () => {
  const card = infraEventCard("estlink2-2024-12", committed, undefined, ["Balticconnector pipeline and cable damage"])!;
  assert.match(card.facts.find((f) => f.label === "Also at this point")!.value, /Balticconnector/);
  assert.equal(infraEventCard("nope", committed), null);
});

test("add, then dispose leaves nothing behind (Law IV teardown)", () => {
  const layers = new Set<string>(); const sources = new Set<string>();
  const map = {
    getSource: (id: string) => (sources.has(id) ? {} : undefined), addSource: (id: string) => { sources.add(id); }, removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => (layers.has(id) ? {} : undefined), addLayer: (d: { id: string }) => { layers.add(d.id); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  assert.equal(addInfraLayer(map, committed, LIVE), committed.site_count);
  assert.ok(layers.has(INFRA_LAYER_ID));
  assert.equal(disposeInfraLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("status line says reported, not detected, and counts by the axis", () => {
  assert.match(infraStatusNote(committed, LIVE), /not detected by us/);
  assert.match(infraStatusNote(committed, at("2022-10-01")), /^1 of \d+ by the Time Machine date/);
  assert.equal(infraStatusNote(null, LIVE), "");
});

test("only what was hit is counted: Nord Stream's fourth line came through, a repaired cable was hit", () => {
  const ns = infraEventCard("nord-stream-2022", committed)!;
  assert.match(ns.peek, /3 assets hit/);
  assert.equal(ns.stats.find((s) => s.label === "Assets hit")!.value, "3");
  assert.deepEqual(ns.facts.filter((f) => /hit/i.test(f.label)).map((f) => f.label), ["Hit 1", "Hit 2", "Hit 3", "Not hit"]);
  assert.match(ns.facts.find((f) => f.label === "Not hit")!.value, /line B .*intact/);
  assert.equal(infraEventCard("baltic-cables-2024-11", committed)!.stats.find((s) => s.label === "Assets hit")!.value, "2");
});
