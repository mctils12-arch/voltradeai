import { test } from "node:test";
import assert from "node:assert/strict";
import { entsoeMs, hoursShare, loadMayBePartial, shownPrice } from "./euPower";

const at = (iso: string) => Date.parse(iso);
const base = { latest_ts: "2026-12-28T22:45", latest_price: 91.2, resolution: "PT15M" };

test("the price in force now is shown, not tomorrow night's", () => {
  const s = { ...base, current_ts: "2026-12-27T14:15", current_price: 40.5, current_resolution: "PT15M" };
  assert.deepEqual(shownPrice(s, at("2026-12-27T14:20:00Z")), { price: 40.5, startMs: at("2026-12-27T14:15:00Z"), span: "15 minutes", when: "now" });
});

test("an answer read from a cache after its period ended is not called now", () => {
  const s = { ...base, current_ts: "2026-12-27T14:15", current_price: 40.5, current_resolution: "PT15M" };
  const r = shownPrice(s, at("2026-12-27T14:30:00Z"));
  assert.equal(r.when, "ahead");
  assert.equal(r.price, 91.2);
  assert.equal(r.startMs, at("2026-12-28T22:45:00Z"));
});

test("with no current price the last published one is named by its own hour", () => {
  assert.equal(shownPrice({ ...base, current_ts: null, current_price: null }, at("2026-12-27T14:20:00Z")).when, "ahead");
  assert.equal(shownPrice(base, at("2026-12-29T09:00:00Z")).when, "past");
  assert.equal(shownPrice(base, at("2026-12-28T22:50:00Z")).when, "now");
  assert.equal(shownPrice({ ...base, latest_ts: "" }, 0).when, "unknown");
});

test("a negative or zero price is a price", () => {
  const s = { ...base, current_ts: "2026-12-27T14:00", current_price: 0, current_resolution: "PT60M" };
  assert.equal(shownPrice(s, at("2026-12-27T14:20:00Z")).price, 0);
});

test("ENTSO-E times are UTC", () => {
  assert.equal(entsoeMs("2026-08-16T13:00"), at("2026-08-16T13:00:00Z"));
  assert.ok(Number.isNaN(entsoeMs("yesterday")));
});

test("only a load under half the two-day average is flagged as possibly unfinished", () => {
  assert.equal(loadMayBePartial(2400, 8200), true);
  assert.equal(loadMayBePartial(5100, 8200), false);
  assert.equal(loadMayBePartial(null, 8200), false);
  assert.equal(loadMayBePartial(2400, null), false);
});

test("an average over fewer hours than the zone's other sources says so", () => {
  assert.equal(hoursShare(14, [48, 48, 14]), ", in 29% of hours"); // Belgium's pumped storage, 2026-12-28
  assert.equal(hoursShare(46, [48, 48, 46]), "");
  assert.equal(hoursShare(0, []), "");
});
