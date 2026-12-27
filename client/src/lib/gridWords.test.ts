import { test } from "node:test";
import assert from "node:assert/strict";
import { fuelName, fuelPart, hourLabel, newestHoursLine, strainPct, strainWithheld, usableForecast, FUEL_NAMES, STRAIN_WITHHELD_WORDS } from "./gridWords";
import { fmtDateTime } from "./timeDisplay";
import { STRAIN_WITHHELD_REASON } from "../../../server/gridStress";

test("EIA fuel codes read as names, and an unknown code stays the code", () => {
  assert.equal(fuelName("SNB"), "solar with battery storage");
  assert.equal(fuelName("WNB"), "wind with battery storage");
  assert.equal(fuelName("PS"), "pumped storage");
  assert.equal(fuelName("ZZZ"), "ZZZ");
  for (const c of ["BAT", "COL", "GEO", "NG", "NUC", "OES", "OIL", "OTH", "PS", "SNB", "SUN", "UES", "UNK", "WAT", "WNB", "WND"]) {
    assert.ok(FUEL_NAMES[c], `${c} has no name`);
  }
});

test("a fuel's share, and storage that is charging has none", () => {
  assert.equal(fuelPart("WND", 21400.5, 58400.2), "wind 21,401 MWh (37%)");
  assert.equal(fuelPart("BAT", -1200.4, 412300.9), "battery storage -1,200 MWh (charging)");
  assert.equal(fuelPart("GEO", 100, 412300.9), "geothermal 100 MWh (under 1%)");
  assert.equal(fuelPart("NG", 100, null), "natural gas 100 MWh");
  assert.equal(fuelPart("NG", null, 5), "natural gas, no figure");
});

test("forecast strain: withheld by the same server rule as the grid stress page", () => {
  assert.equal(strainWithheld(STRAIN_WITHHELD_REASON), true);
  assert.equal(strainWithheld(undefined), true, "an older server that sends no reason is not a green light");
  assert.equal(strainPct(68210, 71500, STRAIN_WITHHELD_REASON), null);
  assert.equal(strainWithheld(null), false);
  assert.equal(strainPct(68210, 71500, null)!.toFixed(1), "-4.6");
});

test("a forecast that only repeats the demand figure is not a 0.0% strain", () => {
  assert.equal(strainPct(75000, 75000, null), null);
  assert.equal(usableForecast(75000, 75000), null);
  assert.equal(usableForecast(75000, 74000), 74000);
  assert.equal(usableForecast(null, null), null);
});

test("the reason a visitor reads names no file and no code word", () => {
  assert.doesNotMatch(STRAIN_WITHHELD_WORDS, /archive|gate|\.ts|_/i);
});

test("the hour is readable", () => {
  assert.equal(hourLabel("2026-08-19T14"), "2026-08-19 14:00");
  assert.equal(hourLabel("odd"), "odd");
});

test("the header gives the newest data hour, and says when a region is behind it", () => {
  const at = (h: number) => fmtDateTime(Date.UTC(2026, 11, 27, h));
  assert.equal(newestHoursLine(["2026-12-27T06", "2026-12-27T06"]), `The newest hour is ${at(6)}.`);
  assert.equal(newestHoursLine(["2026-12-27T03", "2026-12-27T06", ""]),
    `The newest hour is ${at(6)}, but some regions stop earlier. The one furthest behind stops at ${at(3)}.`);
  assert.equal(newestHoursLine([]), "");
});
