import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { SECTIONS, addressStep, readTradeAddress, routeForSection, samePlace, sectionForRoute, sectionsFor } from "./tradeSections";
import { TRADE_PANEL_IDS } from "./zones";

const page = readFileSync(path.resolve(import.meta.dirname, "TradePage.tsx"), "utf8");

test("every old Trade address opens its section", () => {
  assert.equal(sectionForRoute("analyze", "options"), "options");
  assert.equal(sectionForRoute("analyze", "smart-money"), "smart");
  assert.equal(sectionForRoute("analyze", "structure"), "structure");
  assert.equal(sectionForRoute("analyze", "etf-builder"), "etf");
  assert.equal(sectionForRoute("research", "options"), "research");
  assert.equal(sectionForRoute("scanner", "options"), "screener");
  assert.equal(sectionForRoute("news", "options"), "news");
  assert.equal(sectionForRoute("watchlist", "options"), "watchlist");
  assert.equal(sectionForRoute("planner", "options"), "plan");
  assert.equal(sectionForRoute("taxes", "options"), "taxes");
});

test("every section has its own address, it opens that section again, and it carries the symbol", () => {
  for (const s of SECTIONS) {
    const at = readTradeAddress(routeForSection(s.id, "SPY"));
    assert.ok(at, s.id);
    assert.equal(sectionForRoute(at.tab, at.section ?? "options"), s.id);
    assert.equal(at.sym, "SPY", s.id);
    assert.equal(readTradeAddress(routeForSection(s.id, null))?.sym, null, s.id);
  }
  assert.equal(new Set(SECTIONS.map((s) => routeForSection(s.id, "SPY"))).size, SECTIONS.length);
  assert.equal(routeForSection("news", "AAPL"), "#/news/AAPL");
  assert.equal(routeForSection("earnings", "AAPL"), "#/analyze/earnings/AAPL");
  assert.equal(routeForSection("smart", "BRK.B"), "#/analyze/smart-money/BRK.B");
  assert.equal(routeForSection("options", null), "#/analyze/options");
});

test("without a symbol only what stands alone is offered, the screener first", () => {
  assert.deepEqual(sectionsFor(null).map((s) => s.id), ["screener", "watchlist", "news", "plan", "taxes"]);
  assert.equal(sectionsFor("SPY").length, SECTIONS.length);
});

test("nothing the panel view shows is missing from the page", () => {
  const ids = new Set(SECTIONS.map((s) => s.id as string));
  for (const id of TRADE_PANEL_IDS) {
    if (id === "kpi") continue; // the price, the read and the figures under them
    if (id === "stock") { for (const part of ["research", "fundamentals", "earnings"]) assert.ok(ids.has(part), part); continue; }
    assert.ok(ids.has(id), `${id} has no section`);
  }
  assert.match(page, /onPanels=\{grid \? \(\) => \{ window\.location\.hash = routeForSection\("options", sym\); setView\("panels"\); \} : undefined\}/, "the panel view stays one press away, and opens on all of them");
  assert.match(page, /onClick=\{\(\) => setView\("page"\)\}/, "and so does the way back");
});

test("the addresses people already have keep working, and other pages' are left alone", () => {
  assert.deepEqual(readTradeAddress("#/analyze/smart-money/BRK.B"), { tab: "analyze", section: "smart-money", sym: "BRK.B" });
  assert.deepEqual(readTradeAddress("#/analyze"), { tab: "analyze", section: null, sym: null });
  assert.deepEqual(readTradeAddress("#/analyze/scan/spy"), { tab: "analyze", section: null, sym: "SPY" });
  assert.deepEqual(readTradeAddress("#/analyze/AAPL"), { tab: "analyze", section: null, sym: "AAPL" }, "a stock with no section is still that stock");
  assert.deepEqual(readTradeAddress("#/scanner"), { tab: "scanner", section: null, sym: null });
  assert.deepEqual(readTradeAddress("#/news/not a symbol"), { tab: "news", section: null, sym: null });
  for (const h of ["", "#/", "#/data/filings", "#/bot/pane/x", "#/dossier/RKLB"]) assert.equal(readTradeAddress(h), null, h);
});

test("Back is never dead: only a step the visitor took is a new history entry", () => {
  // the page opens and completes its own address
  assert.deepEqual(addressStep("", "analyze", "options", null, "opened"), { to: "#/analyze/options", how: "replace" });
  assert.deepEqual(addressStep("#/analyze/options", "analyze", "options", "SPY", "opened"), { to: "#/analyze/options/SPY", how: "replace" });
  // an old link without the symbol, followed while SPY is open
  assert.deepEqual(addressStep("#/news", "news", "options", "SPY", "moved"), { to: "#/news/SPY", how: "replace" });
  // a menu choice, and a look-up
  assert.deepEqual(addressStep("#/analyze/options/SPY", "news", "options", "SPY", "moved"), { to: "#/news/SPY", how: "push" });
  assert.deepEqual(addressStep("#/news", "news", "options", "SPY", "symbol"), { to: "#/news/SPY", how: "push" });
  assert.deepEqual(addressStep("#/data", "analyze", "structure", null, "moved"), { to: "#/analyze/structure", how: "push" });
  // nothing to write
  assert.equal(addressStep("#/taxes/SPY", "taxes", "options", "SPY", "moved"), null);
});

test("an address is the open section's whatever its symbol", () => {
  assert.equal(samePlace(readTradeAddress("#/news"), "news", "structure"), true);
  assert.equal(samePlace(readTradeAddress("#/analyze"), "analyze", "structure"), true);
  assert.equal(samePlace(readTradeAddress("#/analyze/options"), "analyze", "structure"), false);
  assert.equal(samePlace(readTradeAddress("#/news"), "analyze", "options"), false);
  assert.equal(samePlace(null, "data", "options"), false);
});
