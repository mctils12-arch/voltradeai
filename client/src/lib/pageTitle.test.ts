import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { pageName, pageTitle } from "./pageTitle";

test("each kind of page names itself", () => {
  assert.equal(pageTitle("/credits", ""), "Credits | VolTradeAI");
  assert.equal(pageName("/app", "#/analyze/options/AAPL", "AAPL"), "AAPL · Trade");
  assert.equal(pageName("/app", ""), "Trade");
  assert.equal(pageName("/app", "#/data"), "Live map");
  assert.equal(pageName("/app", "#/data/eu-power"), "Power in Europe");
  assert.equal(pageName("/app", "#/data/crop-conditions"), "Crop conditions (USDA)");
});

test("the front page and popped-out panels keep their own title", () => {
  assert.equal(pageTitle("/", ""), null);
  assert.equal(pageTitle("/app", "#/bot/pane/risk"), null);
  assert.equal(pageTitle("/newsletter/first-issue", ""), null);
});

test("App mounts it once", () => {
  const app = fs.readFileSync(new URL("../App.tsx", import.meta.url), "utf8");
  assert.equal(app.match(/usePageTitle\(\)/g)?.length, 1);
});
