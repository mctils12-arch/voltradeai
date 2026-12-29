import { test } from "node:test";
import assert from "node:assert/strict";
import { chemicalPlantCard, coalMineCard, coalTerminalCard, ironOreMineCard, lngShipyardCard, METHANE_RADIUS_KM, methanePlumeCard, steelEquipmentWords, steelPlantCard, type GemCard } from "./gemCards.ts";
import { CHIP_VALUE_MAX } from "./cardText.ts";
import { loadGemCoalTerminals } from "../../../server/gemCoalTerminals.ts";
import { loadGemIronOreMines } from "../../../server/gemIronOreMines.ts";
import { loadGemIronSteelPlants } from "../../../server/gemIronSteelPlants.ts";
import { loadGemChemicals } from "../../../server/gemChemicals.ts";
import { loadGemLngShipyards } from "../../../server/gemLngCarriers.ts";
import { loadGemCoalMineFeatures } from "../../../server/gemCoalMineFeatures.ts";
import { MATCH_RADIUS_KM } from "../../../server/gemMethaneProximity.ts";

type Row = Record<string, unknown>;
const facts = (c: GemCard) => Object.fromEntries(c.facts.map((f) => [f.label, f.value]));
const firstList = (x: unknown): Row[] => {
  if (Array.isArray(x)) return x as Row[];
  return (Object.values((x ?? {}) as Row).find((v) => Array.isArray(v) && v.length && typeof v[0] === "object") ?? []) as Row[];
};

test("every record of every layer: at most four chips, all short, and the owner is never lost", () => {
  const layers: Array<[string, Row[], (p: Row) => GemCard, string]> = [
    ["coal terminals", firstList(loadGemCoalTerminals()), coalTerminalCard, "owner"],
    ["iron ore mines", firstList(loadGemIronOreMines()), ironOreMineCard, "owner"],
    ["steel plants", firstList(loadGemIronSteelPlants()), steelPlantCard, "owner"],
    ["chemical plants", firstList(loadGemChemicals()), chemicalPlantCard, "owner"],
    ["shipyards", firstList(loadGemLngShipyards()), lngShipyardCard, ""],
    ["coal mines", firstList(loadGemCoalMineFeatures()), coalMineCard, "owners"],
  ];
  for (const [name, rows, card, owner] of layers) {
    assert.ok(rows.length > 20, `${name}: ${rows.length} rows`);
    for (const p of rows) {
      const c = card(p), text = JSON.stringify({ ...c, title: "", sourceUrl: "" }); // a wiki address may hold "%BF"
      assert.ok(c.stats.length <= 4, `${name}: ${c.stats.length} chips`);
      for (const s of c.stats) assert.ok(s.value.length <= CHIP_VALUE_MAX, `${name}: "${s.value}"`);
      assert.doesNotMatch(text, /ttpa|\bBF\b|\bBOF\b|\bEAF\b|\[100|00:00:00|not stated|trading signal|undefined|\bnull\b|NaN/, `${name}: ${c.title}`);
      if (owner && p[owner]) assert.ok(facts(c).Owner || /owner/.test(facts(c)["Not published"] ?? ""), `${name}: ${c.title} has no owner row`);
    }
  }
});

test("a steel plant's codes, products and owner in words", () => {
  const c = steelPlantCard({ name: "Works", technology: "bf_bof", technologyRaw: "BF; BOF", categorySteelProduct: "semi-finished; finished rolled", country: "Germany", owner: "Steel AG [100.0%]", parent: "Steel AG [100.0%]",
    workforceSize: 13000, soeStatus: "Partial", units: JSON.stringify([{ furnaceType: "bof", status: "operating", capacityTtpa: 1950 }]) });
  assert.deepEqual(c.stats, [{ label: "Country", value: "Germany" }, { label: "Workers", value: "13,000" }, { label: "Furnaces", value: "1" }]);
  assert.equal(facts(c)["Main equipment"], "Blast furnace, basic oxygen furnace");
  assert.equal(facts(c).Owner, "Steel AG (100%)");
  assert.equal(facts(c)["Parent company"], undefined, "the same company is not listed twice");
  assert.equal(facts(c)["State ownership"], "Partly state-owned");
  assert.match(c.body, /1x Basic oxygen furnace \(1 operating\), 1\.95 million tonnes a year/);
  assert.equal(steelEquipmentWords("Iron other/unspecified; Steel other/unspecified"), "Other ironmaking, other steelmaking");
});

test("a shipyard names its country; a coal mine's date is a date", () => {
  const y = lngShipyardCard({ shipbuilder: "Zvezda", country: "Russia", carrierCount: 15, activeCount: 0, onOrderCount: 15, proposedCount: 0 });
  assert.equal(y.subtitle, "Shipyard in Russia · 15 LNG carriers");
  assert.doesNotMatch(JSON.stringify(y), /Other shipbuilding nation/);
  assert.equal(facts(coalMineCard({ mineName: "M", dataSourceDate: "2023-08-01 00:00:00" }))["Listed as of"], "Aug 1, 2023");
});

test("a methane plume: the nearest site is a row, its distance in the reader's units, no working notes", () => {
  assert.equal(METHANE_RADIUS_KM, MATCH_RADIUS_KM);
  const near = methanePlumeCard({ name: "P1", observedAt: "2025-03-01T10:00:00Z", provider: "Carbon Mapper", ambiguousMatch: true }, { id: "x", name: "Field A", kind: "oil_gas_extraction", distanceKm: 1.2 });
  assert.match(facts(near)["Nearest listed site"], /^Field A \(oil or gas field\), 0\.75 mi away$/);
  assert.match(near.body, /Near is not the same as from/);
  assert.equal(facts(methanePlumeCard({ name: "P2" }, null))["Nearest listed site"], "None listed within 1.2 mi");
  assert.doesNotMatch(JSON.stringify(near), /RAW|gate|research|hypothesis|2km/);
  assert.ok(near.stats.every((s) => s.value.length <= CHIP_VALUE_MAX));
});
