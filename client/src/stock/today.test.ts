// The Today page's rules. Run: npx tsx --test client/src/stock/today.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { insidersOf, sitesOf } from "./facts";
import { countWord, headline, lowReactors, myStocks, offSince, placeOf, reactorCount, runsPlant, warnedPlants, type Mine } from "./today";

const read = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8");
const FX = JSON.parse(read("../../../scripts/fixtures/stock_pages.json"));
const NOW = Date.parse("2026-12-29T18:42:00Z"), DAY = "2026-12-29";
const own = (t: string): Mine => (FX[t] ? { ticker: t, name: "", sites: sitesOf(t, FX[t].graph, FX[t].reactors.plants, FX[t].alerts.alerts), insiders: insidersOf(t, FX[t].graph, []) } : { ticker: t, name: "", sites: [], insiders: [] });
const plants = [...FX.CEG.reactors.plants, ...FX.DUK.reactors.plants];

test("your list: a reactor that is off comes first, then a reduced one, and the rest keep your order", () => {
  const rows = myStocks(["NVDA", "DUK", "NEE", "CEG"].map(own), DAY, NOW);
  assert.deepEqual(rows.map((r) => r.ticker), ["CEG", "DUK", "NVDA", "NEE"]);
  assert.match(rows[0].notes[0].text, /^Calvert Cliffs 1 is at 0% power/);
  assert.ok(rows.every((r) => r.notes.every((n) => n.source)), "every line names its source");
  assert.deepEqual(rows[2].notes, []);
});

test("the headline counts, and a missing report is never called quiet", () => {
  const rows = myStocks(["NVDA", "DUK", "NEE", "CEG"].map(own), DAY, NOW), quiet = rows.slice(2);
  assert.equal(headline(rows), "Two of your four stocks have something to know");
  assert.equal(headline(rows.slice(1)), "One of your three stocks has something to know");
  assert.equal(headline(rows.slice(0, 2)), "Both of your stocks have something to know");
  assert.equal(headline(rows.slice(0, 1)), "Something to know about CEG");
  assert.equal(headline(quiet), "Nothing new on your list today");
  assert.equal(headline(quiet.slice(0, 1)), "Nothing new for NVDA today");
  assert.match(headline(quiet, true), /loaded yet/);
  assert.equal(countWord(12), "12");
});

test("low reactors: under a third of full power, lowest first, and no reading is not a zero", () => {
  assert.deepEqual(lowReactors(plants).map((r) => [r.name, r.power]), [["Calvert Cliffs 1", 0]]);
  const p = structuredClone(plants[0]); p.units = [{ ...p.units[0], unit: "Test 1", power: null }, { ...p.units[0], unit: "Test 2", power: 33 }, { ...p.units[0], unit: "Test 3", power: 34 }];
  assert.deepEqual(lowReactors([p]).map((r) => r.nrc), ["Test 2"]);
  assert.equal(reactorCount([p]), 2);
});

test("the stock behind a plant comes from the plant's own record, and one the registry has out of date is left out", () => {
  const e = FX.CEG.graph.edges.find((x: { type: string; to: string }) => x.type === "operates" && x.to.startsWith("facility:plant:")), idx = Number(e.to.split(":")[2]);
  const g = (from: string, owner: string) => ({ nodes: [{ id: e.to, type: "facility", label: "x", attrs: { owner } }], edges: [{ ...e, from }] });
  assert.equal(runsPlant(idx, g("company:CEG", "Constellation Nuclear")), "CEG");
  assert.equal(runsPlant(idx, g("company:FE", "FirstEnergy Nuclear Operating Company")), null);
  assert.equal(runsPlant(idx, undefined), null);
  assert.equal(runsPlant(idx, { nodes: [], edges: [] }), null);
});

test("off since: only a shutdown that reaches the latest report", () => {
  const runs = [{ unit: "A 1", from: "2026-02-01", to: "2026-03-01" }, { unit: "A 1", from: "2026-12-24", to: DAY }];
  assert.equal(offSince("A 1", runs, DAY), "2026-12-24");
  assert.equal(offSince("A 1", runs.slice(0, 1), DAY), null);
  assert.equal(offSince("A 1", undefined, DAY), null);
  assert.equal(offSince("A 1", runs, null), null);
});

test("weather warnings: each plant once under each warning, the widest first", () => {
  const a = (event: string, ...names: string[]) => ({ event, ends: null, plants: names.map((name) => ({ name, operator: "" })) }) as never;
  assert.deepEqual(warnedPlants([a("Flood Warning", "B"), a("Winter Storm Warning", "A", "B"), a("Winter Storm Warning", "A"), a("Wind Advisory")]),
    [{ event: "Winter Storm Warning", plants: ["A", "B"] }, { event: "Flood Warning", plants: ["B"] }]);
});

test("the page asks for prices only for the owner, and shows no pick, score or untested signal", () => {
  const page = read("./TodayPage.tsx"), rules = read("./today.ts");
  assert.match(page, /usePrices\(shown, isOwner\)/);
  assert.match(read("./useStock.ts"), /enabled: on && tickers\.length > 0/);
  assert.doesNotMatch(page, /\/api\/(analyze|news|insights|research|market\/news)/);
  assert.doesNotMatch(page + rules, /recommendation|top_spreads|gex|gamma|squeeze|rec_key|target_mean|composite_score/);
});

test("the map: neighbours with one stock share a dot, and nothing else does", () => {
  const at = (idx: number, lat: number, lon: number) => ({ key: String(idx), name: "", nrc: "", power: 0, plant: { ...plants[0], idx, lat, lon } });
  const low = [at(1, 39.468, -75.538), at(2, 39.463, -75.536), at(3, 38.06, -77.79), at(3, 38.06, -77.79)];
  assert.deepEqual([0, 1, 2, 3].map((i) => placeOf(low, ["PEG", "PEG", "D", "D"], i)), ["p1", "p1", "p3", "p3"]);
  assert.deepEqual([0, 1].map((i) => placeOf(low, [null, null, "D", "D"], i)), ["p1", "p2"], "two unmatched plants stay apart");
});
