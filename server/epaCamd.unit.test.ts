// The daily gross load the EPA serves is energy (megawatt-hours), not average
// power. The plant output page and its column name rest on this, and the page
// said "MW-days" before 2026-12-27.
import { test } from "node:test";
import assert from "node:assert/strict";
import { aggregateByFacility, parseDailyEmissions } from "./epaCamd";

// Real rows of 2026-06-01, read 2026-07-18 (the same ones epaCamd.test.ts uses).
const DAILY = [
  { facilityName: "Copper Station", facilityId: 9, unitId: "CTG-1", date: "2026-06-01", countOpTime: 19, sumOpTime: 17.46, grossLoad: 809.08, heatInput: 12421.736 },
  { facilityName: "Limestone", facilityId: 298, unitId: "LIM1", date: "2026-06-01", countOpTime: 24, sumOpTime: 24, grossLoad: 1096, heatInput: 13240.3 },
];

test("a day's gross load is megawatt-hours: the fuel burned per unit of it is that of a real plant", () => {
  for (const r of DAILY) {
    // heat input is in million Btu; a steam plant or gas turbine burns about 7 to 18 per MWh, and never under 3.4
    const perMwh = r.heatInput / r.grossLoad;
    assert.ok(perMwh > 7 && perMwh < 18, `${r.facilityName}: ${perMwh.toFixed(1)} million Btu per MWh`);
    const ifAveragePower = r.heatInput / (r.grossLoad * r.sumOpTime);
    assert.ok(ifAveragePower < 3.412, `${r.facilityName}: read as average MW it would make more power than its fuel holds`);
  }
});

test("a plant's figure is the sum of its days, so it stays in megawatt-hours", () => {
  const rows = parseDailyEmissions([DAILY[1], { ...DAILY[1], date: "2026-06-02" }], "2026-07-18", new Map());
  assert.equal(aggregateByFacility(rows)[0].sumGrossLoad, 2 * 1096);
});
