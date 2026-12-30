import test from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import { COMPANIES, find, has, headline, inOrder, largestBuys, mostly, power, type Company, type Tick } from "./find";
import type { InsiderFiling, InsiderRow, Site } from "./facts";

const NOW = Date.parse("2026-12-29T23:00:00Z");
const site = (name: string, kind: string, mw: number | null, more: Partial<Site> = {}): Site => ({ id: name, name, kind, mw, lat: 0, lon: 0, owner: "", units: [], warning: null, ...more });
const buy = (day: string, kind = "open_market_buy"): InsiderRow => ({ key: day + kind, name: "Ada Lovelace", role: "Director", kind, day, shares: 2000, price: 321.4, url: "https://www.sec.gov/x", filings: 1 });
const unit = (n: number, p: number | null) => ({ name: `Unit ${n}`, power: p });
const A: Company = { ticker: "AAA", name: "Alpha", insiders: [buy("2026-12-24")], sites: [site("Cliffs", "Nuclear", 1800, { units: [unit(1, 0), unit(2, 100)] }), site("Oak", "Coal", 500, { warning: { event: "Winter Storm Warning", ends: null } })] };
const B: Company = { ticker: "BBB", name: "Beta", insiders: [buy("2026-10-01"), buy("2026-12-28", "open_market_sale")], sites: [site("Pine", "Nuclear", 900, { units: [unit(1, 50), unit(2, null)] }), site("Lake", "Hydro", 40)] };
const C: Company = { ticker: "CCC", name: "No sites", insiders: [], sites: [] };
const on = (...t: Tick[]) => new Set<Tick>(t);
const hits = (...t: Tick[]) => find([A, B, C], on(...t), NOW).map((r) => r.ticker);

test("the companies are the ones the entity map matches to a stock", () => {
  const map = JSON.parse(fs.readFileSync(new URL("../../../datacore/entity_map.json", import.meta.url), "utf8")) as { entities: Array<{ ticker: string | null }> };
  assert.deepEqual([...COMPANIES], [...new Set(map.entities.flatMap((e) => (e.ticker ? [e.ticker] : [])))].sort());
});

test("a company is found when it matches everything ticked", () => {
  assert.deepEqual(hits(), ["AAA", "BBB"], "a company with no matched site is not listed");
  assert.deepEqual(hits("nuclear"), ["AAA", "BBB"]);
  assert.deepEqual(hits("nuclear", "coal"), ["AAA"]);
  assert.deepEqual(hits("clean"), ["BBB"]);
  assert.deepEqual(hits("coal", "clean"), []);
  assert.deepEqual(hits("many"), []);
});

test("half power is not under half power, and a reactor with no reading is not low", () => {
  assert.equal(has(A, "low", NOW), true);
  assert.equal(has(B, "low", NOW), false);
});

test("an insider's buy counts for 30 days, and a sale never does", () => {
  assert.deepEqual(hits("bought"), ["AAA"]);
  assert.equal(has({ ...A, insiders: [buy("2026-11-28")] }, "bought", NOW), false);
});

test("each match says the fact behind it", () => {
  const [r] = find([A], on("low", "storm", "bought", "nuclear"), NOW);
  assert.deepEqual(r.why.map((w) => w.text), ["Cliffs 1 at 0% power", "Winter Storm Warning over Oak", "Ada Lovelace bought 2,000 shares at $321.40, Dec 24", "Nuclear: 1 site, 1.8\u00a0GW"]);
  assert.deepEqual([r.sites, r.mw, r.mostly], [2, 2300, "Mostly nuclear"]);
});

test("what it runs, in words", () => {
  assert.equal(mostly([site("a", "Coal", 40), site("b", "Natural gas", 35), site("c", "Hydro", 25)]), "Coal and natural gas");
  assert.equal(mostly([site("a", "Steel mill", null)]), "Steel mill");
  assert.equal(mostly([]), "");
  assert.deepEqual([0, 420.4, 3672, 56396].map(power), ["", "420\u00a0MW", "3.7\u00a0GW", "56\u00a0GW"]);
});

test("orders: by power, by sites, by today's move with the unknown last, by name", () => {
  const rows = find([B, A], on(), NOW), names = (by: Parameters<typeof inOrder>[1]) => inOrder(rows, by, (t) => (t === "BBB" ? -1 : null)).map((r) => r.ticker).join();
  assert.equal(names("power"), "AAA,BBB");
  assert.equal(names("move"), "BBB,AAA");
  assert.equal(names("name"), "AAA,BBB");
});

test("the headline says what was found, and never recommends", () => {
  assert.equal(headline(24, on()), "24 companies, by the places they run");
  assert.equal(headline(1, on("low")), "One company has a reactor under half power");
  assert.equal(headline(4, on("low", "coal")), "Four companies match both");
  assert.equal(headline(2, on("low", "coal", "many")), "Two companies match all three");
  assert.equal(headline(0, on("storm")), "No company here has a weather warning over a site");
  assert.equal(headline(0, on("storm", "coal")), "No company here matches all of that");
});

test("the largest buys: open-market purchases only, by what was paid, one line a filing", () => {
  const f = (accession: string, issuerTradingSymbol: string | null, kind: string, shares: number | null, pricePerShare: number | null): InsiderFiling => ({
    accession, issuerTradingSymbol, filedAt: "2026-12-28T21:00:00Z", indexUrl: "https://www.sec.gov/" + accession, owners: [{ name: "HOPPER GRACE", isDirector: true, isOfficer: false, officerTitle: null, isTenPercentOwner: false }],
    transactions: [{ table: "nonDerivative", kind, shares, pricePerShare, transactionDate: null }],
  });
  const rows = largestBuys([f("1", "AAPL", "open_market_buy", 10, 200), f("2", "MSFT", "open_market_buy", 100, 400), f("2", "MSFT", "open_market_buy", 100, 400), f("3", "KO", "award_grant", 9e6, 60), f("4", "NONE LISTED", "open_market_buy", 9e6, 60), f("5", null, "open_market_buy", 1, 1), f("6", "PG", "open_market_buy", 100, null)]);
  assert.deepEqual(rows.map((r) => [r.ticker, r.who, r.worth]), [["MSFT", "Grace Hopper", 40000], ["AAPL", "Grace Hopper", 2000]]);
});
