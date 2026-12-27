import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { SECTIONS, routeForSection, sectionForRoute, sectionsFor } from "./tradeSections";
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

test("a section's address opens that section again; fundamentals and earnings share the look-up's", () => {
  for (const s of SECTIONS) {
    const [root, sub] = routeForSection(s.id, "SPY").replace("#/", "").split("/");
    const back = sectionForRoute(root as never, (sub ?? "options") as never);
    assert.equal(back, s.id === "fundamentals" || s.id === "earnings" ? "options" : s.id);
  }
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
