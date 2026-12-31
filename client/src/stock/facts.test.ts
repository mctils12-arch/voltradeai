// The stock page's rules. Run: npx tsx --test client/src/stock/facts.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  dayWords, expectedMoves, fleetOf, insidersOf, leadMove, nextReport, optionsAgainstPast, personName, missingQuarter, salesSentence, shortCompany,
  siteName, sitesOf, statementsOf, tabsFor, toneOf, whatToKnow, type GraphReply, type InsiderFiling, type KnowInput,
} from "./facts";
import { frameOf, MAP_W, placeLabels, project } from "./usMap";
import type { AnalyzeData } from "../pages/analyze";

const read = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8");
const FX = JSON.parse(read("../../../scripts/fixtures/stock_pages.json"));
const NOW = Date.parse("2026-12-29T18:42:00Z");
const ceg = FX.CEG, duk = FX.DUK;
const cegSites = sitesOf("CEG", ceg.graph, ceg.reactors.plants, ceg.alerts.alerts);
const blank: KnowInput = { nowMs: NOW, sites: [], reactorDay: null, insiders: [], report: null, avgMove: null, move: null, headlines: [] };

test("sites: reactor power joins by the plant's own row, and a warning by plant and operator", () => {
  assert.equal(cegSites.length, 12);
  const cc = cegSites.find((s) => s.name === "Calvert Cliffs")!;
  assert.deepEqual(cc.units, [{ name: "Unit 1", power: 0, nrc: "Calvert Cliffs 1" }, { name: "Unit 2", power: 100, nrc: "Calvert Cliffs 2" }]);
  assert.equal(toneOf(cc), "down");
  assert.equal(cegSites.find((s) => s.name === "Nine Mile Point")!.warning?.event, "Winter Storm Warning");
  assert.equal(cegSites.filter((s) => s.warning).length, 2);
  const f = fleetOf(cegSites);
  assert.deepEqual([f.total, f.running, f.down.length, f.low.length], [21, 20, 1, 0], "95% is full power, as on the map");
});

test("sites: a unit with no report is not counted as running or as down", () => {
  const f = fleetOf(sitesOf("DUK", duk.graph, duk.reactors.plants, []));
  assert.deepEqual([f.total, f.running, f.low.length], [10, 10, 1]);
});

test("sites: only what this company runs, and never the three plants FirstEnergy no longer has", () => {
  const g = (owner: string): GraphReply => ({
    nodes: [{ id: "facility:plant:7", type: "facility", label: "Perry", attrs: { kind: "plant", fuel: "nuclear", owner, lat: 41.8, lon: -81.1, capacity_mw: 1240 } }],
    edges: [{ type: "operates", from: "company:FE", to: "facility:plant:7", source: "", first_seen: null, last_seen: null, attrs: {} }],
  });
  assert.equal(sitesOf("FE", g("FirstEnergy Nuclear Operating Company"), [], []).length, 0);
  assert.equal(sitesOf("FE", g("Monongahela Power Co"), [], []).length, 1);
  assert.equal(sitesOf("VST", g("Monongahela Power Co"), [], []).length, 0, "someone else's edge");
});

test("names read the way people say them", () => {
  assert.equal(siteName("R E Ginna Nuclear Power Plant", true), "Ginna");
  assert.equal(siteName("James A Fitzpatrick", true), "Fitzpatrick");
  assert.equal(siteName("Byron Generating Station"), "Byron");
  assert.equal(siteName("W S Lee"), "W S Lee", "only reactors go by the surname");
  assert.equal(personName("LOVELACE ADA B"), "Ada B Lovelace");
  assert.equal(personName("KING MARTIN JR"), "Martin King Jr");
  assert.equal(personName("BERKSHIRE HATHAWAY INC"), "BERKSHIRE HATHAWAY INC", "a company is not a person");
  assert.equal(shortCompany("CONSTELLATION ENERGY CORP", "CEG"), "Constellation Energy");
  assert.equal(shortCompany("The Southern Company", "SO"), "Southern Company");
  assert.equal(shortCompany("SPY", "SPY"), "");
  assert.equal(dayWords("2027-02-17", NOW), "Feb 17");
  assert.equal(dayWords("2025-12-31", NOW), "Dec 31, 2025");
});

test("what to know: fixed order, each line with its source", () => {
  const latest: InsiderFiling[] = [{ accession: "1", filedAt: "2026-12-24T21:10:00Z", indexUrl: "https://www.sec.gov/x", issuerTradingSymbol: "CEG",
    owners: [{ name: "LOVELACE ADA B", isDirector: true, isOfficer: false, officerTitle: null, isTenPercentOwner: false }],
    transactions: [{ table: "nonDerivative", kind: "open_market_buy", shares: 2000, pricePerShare: 321.4, transactionDate: null }] }];
  const insiders = insidersOf("CEG", ceg.graph, latest);
  const notes = whatToKnow({ ...blank, sites: cegSites, reactorDay: "2026-12-29", insiders });
  assert.deepEqual(notes.map((n) => n.text), [
    "Calvert Cliffs 1 is at 0% power. The report doesn\u2019t say why. The other 20 reactors are running.",
    "A winter storm warning covers Nine Mile Point and Fitzpatrick. A warning over a site isn\u2019t an outage.",
    "Ada B Lovelace (director) bought 2,000 shares at about $321.40.",
  ]);
  assert.ok(notes.every((n) => n.source.length > 5));
  assert.equal(notes[0].source, "Nuclear Regulatory Commission, Dec 29");
  assert.deepEqual(whatToKnow(blank), [], "nothing new is an answer, not a filler line");
});

test("what to know: pay and tax are not trades, and old trades are not news", () => {
  const rows = insidersOf("CEG", ceg.graph, []).filter((r) => r.kind !== "open_market_buy");
  assert.equal(whatToKnow({ ...blank, insiders: rows }).length, 0, "the sales are over a month old; the rest is pay and tax");
});

test("options: the size of move, never a direction; the date after the report leads", () => {
  const d = ceg.analyze as AnalyzeData, moves = expectedMoves(d.vol_surface, d.spot);
  const feb = moves.find((m) => m.days === 52)!;
  assert.ok(Math.abs(feb.pct - 38 * Math.sqrt(52 / 365)) < 1e-9);
  assert.ok(Math.abs(feb.high! - 318.4 * (1 + feb.pct / 100)) < 1e-9);
  assert.equal(leadMove(moves, nextReport(d, NOW))!.days, 52);
  assert.equal(leadMove(moves, null)!.days, 52, "nearest to six weeks");
  assert.equal(expectedMoves([{ expiry: "2027-01-01", days: 3, atm_iv: 0.1, vrp: 0 }] as AnalyzeData["vol_surface"], 100).length, 0, "a broken quote is left out");
  assert.match(optionsAgainstPast(38, 31.4)!, /more movement than/);
  assert.match(optionsAgainstPast(30, 31.4)!, /about the same movement as/);
  assert.equal(optionsAgainstPast(null, 31), null);
});

test("the company's numbers: years then the newest quarter, balances at the period's end", () => {
  const s = statementsOf(ceg.company.facts);
  assert.deepEqual(s.columns.map((c) => c.label), ["2023", "2024", "2025", "Q3 2026"]);
  assert.equal(s.rows[0].label, "Sales");
  assert.equal(s.rows[0].cells[2], 25.1e9);
  assert.ok(s.rows.find((r) => r.label === "Cash")!.cells.every((c) => c !== null));
  assert.equal(salesSentence(s), "Sales rose 6% in 2025, and it kept 11 cents of each dollar.");
  assert.deepEqual(statementsOf([]), { columns: [], rows: [], filing: null });
  assert.equal(salesSentence(statementsOf([])), null);
});

test("a quarter our record lacks is named, once it had time to come out", () => {
  const at = (...p: string[]) => ({ columns: p.map((period) => ({ period, label: "" })), rows: [], filing: null });
  assert.equal(missingQuarter(at("CY2025", "CY2026Q2"), NOW), "Q3 2026");
  assert.equal(missingQuarter(at("CY2025", "CY2026Q3"), NOW), null, "a fourth quarter is reported as the year");
  assert.equal(missingQuarter(at("CY2025", "CY2026Q2"), Date.parse("2026-11-01")), null);
  assert.equal(missingQuarter(at("CY2025"), NOW), "Q1 2026");
  assert.equal(missingQuarter(at(), NOW), null);
});

test("tabs: no Sites without sites, no Options without the market data licence", () => {
  assert.deepEqual(tabsFor(false, true).map(([k]) => k), ["overview", "options", "company", "buying", "news"]);
  assert.ok(!tabsFor(true, false).some(([k]) => k === "options"));
});

test("the map: a point lands where the outline has it, and names never cover each other", () => {
  const [x, y] = project(38.4, -76.4)!;
  assert.ok(Math.abs(x - 840.717) < 0.01 && Math.abs(y - 276.445) < 0.01, "same as d3's Albers USA at this scale");
  assert.equal(project(51.5, -0.1), null);
  const dots = cegSites.map((s) => { const p = project(s.lat, s.lon)!; return { id: s.id, name: s.name, x: p[0], y: p[1], strong: true }; });
  const box = frameOf(dots.map((d) => [d.x, d.y] as const), 1.75);
  assert.ok(box.w <= MAP_W && dots.every((d) => d.x > box.x && d.x < box.x + box.w && d.y > box.y && d.y < box.y + box.h));
  const labels = placeLabels(dots, box, box.w / 667);
  assert.ok(labels.length >= 9);
  assert.equal(new Set(labels.map((l) => l.id)).size, labels.length);
});

test("the page shows no pick, no score and no untested signal", () => {
  const src = ["./facts.ts", "./StockPage.tsx", "./useStock.ts", "./PriceChart.tsx", "./chart/ChartOptions.tsx", "./chart/useChart.ts", "./chart/series.ts", "./chart/paint.ts"].map(read).join("\n").replace(/^\s*(\/\/|\*|\/\*).*$/gm, "");
  assert.doesNotMatch(src, /\.recommendation|top_spreads|gex|gamma|squeeze|rec_key|target_mean|vrp_signal|flow_signal|composite_score/);
});

test("prices, options and headlines are asked for only when the account may see them", () => {
  const hook = read("./useStock.ts"), page = read("./StockPage.tsx");
  assert.match(hook, /useAnalyze\(sym, \{ enabled: showPrices \}\)/);
  assert.match(hook, /\/api\/market\/news[^\n]*enabled: showPrices/);
  assert.match(page, /prices=\{isOwner\}/);
  assert.match(page, /\{prices \? <Suspense[^\n]*<PriceChart/);
});
