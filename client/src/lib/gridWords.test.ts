import { test } from "node:test";
import assert from "node:assert/strict";
import { fuelName, fuelPart, hourLabel, newestHoursLine, noWeatherLine, refreshFailedLine, strainPct, strainWithheld, unreadLine, reportedDemand, FUEL_NAMES, STRAIN_WITHHELD_WORDS } from "./gridWords";
import { fmtDateTime } from "./timeDisplay";
import type { PollState } from "../../../server/eia930CatchUp";
import { STRAIN_WITHHELD_REASON } from "../../../server/gridStress";
import { dayWords } from "./dayWords";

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
  // the EIA fills a missing demand with the forecast: it is the demand that is not there
  assert.equal(reportedDemand(75000, 75000), null);
  assert.equal(reportedDemand(75000, 74000), 75000);
  assert.equal(reportedDemand(75000, null), 75000);
  assert.equal(reportedDemand(null, 74000), null);
});

test("the reason a visitor reads names no file and no code word", () => {
  assert.doesNotMatch(STRAIN_WITHHELD_WORDS, /archive|gate|\.ts|_/i);
});

test("the hour is readable", () => {
  assert.equal(hourLabel("2026-08-19T14"), `${dayWords("2026-08-19")} 14:00`);
  assert.equal(hourLabel("odd"), "odd");
});

test("the header gives the newest data hour, and says when a region is behind it", () => {
  const at = (h: number) => dayWords(fmtDateTime(Date.UTC(2026, 11, 27, h)));
  assert.equal(newestHoursLine(["2026-12-27T06", "2026-12-27T06"]), `The newest hour is ${at(6)}.`);
  assert.equal(newestHoursLine(["2026-12-27T03", "2026-12-27T06", ""]),
    `The newest hour is ${at(6)}, but some regions stop earlier. The one furthest behind stops at ${at(3)}.`);
  assert.equal(newestHoursLine([]), "");
});

test("a day without a weather figure says that it isn't out, not that history is short", () => {
  assert.equal(noWeatherLine("2026-12-27"), `The weather figure for ${dayWords("2026-12-27")} isn't out yet.`);
});

test("a failed refresh over shown figures says so, and nothing else does", () => {
  const data = { reading: null };
  assert.match(refreshFailedLine({ data, error: true, loading: false }), /refresh didn't load/);
  assert.equal(refreshFailedLine({ data, error: true, loading: true }), "", "a new try is running");
  assert.equal(refreshFailedLine({ data, error: false, loading: false }), "");
  assert.equal(refreshFailedLine({ data: null, error: true, loading: false }), "", "the page's own error line covers this");
});

test("rows that the last read could not get are counted and named", () => {
  const name = (c: string) => ({ CISO: "California ISO", NYIS: "New York ISO" })[c] ?? c;
  const failed: PollState["first_failed"] = ["CISO", "NYIS"]; // the shape the route sends
  assert.equal(unreadLine(failed, ["ERCO"], name), "2 rows could not be read last time and are missing here: California ISO and New York ISO.");
  assert.equal(unreadLine(["CISO"], ["ERCO"], name), "1 row could not be read last time and is missing here: California ISO.");
  assert.equal(unreadLine(["CISO", "NYIS", "PJM"], ["CISO", "NYIS", "PJM"], name),
    "3 rows could not be read last time, so the figures are from an earlier read: California ISO, New York ISO and PJM.");
  assert.equal(unreadLine([], ["ERCO"], name), "");
  assert.equal(unreadLine(undefined, ["ERCO"], name), "");
});
