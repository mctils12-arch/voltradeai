import { test } from "node:test";
import assert from "node:assert/strict";
import { contractChip, fmtAgeH, type LayerContractLite } from "./layerContractView";

const c = (status: LayerContractLite["status"], age_h: number | null, alarm = false): LayerContractLite =>
  ({ source: "row", row: "dataset:x", status, alarm, age_h, newest: null, note: "why" });

test("ages read at a glance", () => {
  assert.equal(fmtAgeH(0.2), "12 m");
  assert.equal(fmtAgeH(5.24), "5.2 h");
  assert.equal(fmtAgeH(2231.3), "93 d");
  assert.equal(fmtAgeH(null), "");
});

test("a stale layer says stale with its age, loudly", () => {
  assert.deepEqual(contractChip(c("stale", 2231.3, true)), { text: "stale · 93 d old", tone: "alarm", title: "why" });
  assert.equal(contractChip(c("dead", null, true))?.text, "no data");
  assert.equal(contractChip(c("late", 7, true))?.tone, "warn");
});

// 2026-12-16: the second (streams-inventory) chip is gone, so the contract chip
// is the row's only freshness reading; the intent of the old "unless the stream
// chip already does" case (never two age chips on one row) now holds by
// construction, and a calm verdict must therefore always show its age.
test("fresh, event and session show their own age: the contract chip is the row's only freshness chip", () => {
  assert.equal(contractChip(c("fresh", 0.5))?.text, "30 m old");
  assert.equal(contractChip(c("fresh", 0.5))?.tone, "ok");
  assert.equal(contractChip(c("event", 30))?.text, "last event 30.0 h ago");
  assert.equal(contractChip(c("session", 240))?.text, "built 10 d ago");
});

test("an unjudged or not-yet-loaded layer shows no verdict — never 'fresh'", () => {
  assert.equal(contractChip({ ...c("unjudged", null), source: "client" }), null);
  assert.equal(contractChip(c("idle", null)), null);
  assert.equal(contractChip(null), null);
});

import { fedBy, layerHealthSummary, shownLayerRows, type LayerHealthEntry } from "./layerContractView";
const e = (id: string, status: LayerHealthEntry["status"], alarm: boolean, source = "row"): LayerHealthEntry =>
  ({ id, name: id, source, row: null, status, alarm, age_h: null, newest: null, note: "" });

test("the layer summary counts flagged, judged and unjudged honestly", () => {
  const s = layerHealthSummary([e("a", "stale", true), e("b", "dead", true), e("c", "fresh", false), e("d", "unjudged", false, "client")]);
  assert.equal(s, "4 layers: 2 flagged (1 stale, 1 no data) · 1 judged current or quiet by design · 1 the server cannot judge (1 fetched by the browser)");
});

test("the default view always includes every flagged layer", () => {
  const list = [...Array.from({ length: 10 }, (_, i) => e(`f${i}`, "stale", true)), e("ok", "fresh", false)];
  assert.equal(shownLayerRows(list, false, 8).length, 10);
  assert.equal(shownLayerRows(list, true).length, 11);
});

test("a live source without dated records says it answers; the base map says it has no live feed", () => {
  assert.equal(contractChip({ ...c("fresh", null), row: "feed:surfacewater" })?.text, "source answers");
  assert.equal(contractChip({ ...c("fresh", 2), row: "feed:airport_wx" })?.text, "2.0 h old");
  assert.deepEqual(contractChip({ ...c("base", null), source: "base", row: null }), { text: "no live feed", tone: "quiet", title: "why" });
  assert.equal(contractChip({ ...c("planned", null), source: "planned", row: null }), null, "its row says coming soon");
});

test("the summary keeps what has no feed apart from what the server cannot judge", () => {
  const s = layerHealthSummary([e("a", "stale", true), e("b", "fresh", false), e("c", "base", false, "base"), e("d", "planned", false, "planned")]);
  assert.equal(s, "4 layers: 1 flagged (1 stale) · 1 judged current or quiet by design · 2 with no feed (1 base map or worked out in the page, 1 not on the map yet)");
  assert.equal(fedBy({ row: "feed:weather", source: "row" }), "read live from its source");
  assert.equal(fedBy({ row: "archive:trains", source: "row" }), "archive:trains");
  assert.equal(fedBy({ row: null, source: "base" }), "base map or worked out in the page");
});
