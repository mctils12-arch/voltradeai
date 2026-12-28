import { test } from "node:test";
import assert from "node:assert/strict";
import { cardTime, chipsAndRows, CHIP_VALUE_MAX, notPublishedRow, plainDate, shareWords, titleCaseName } from "./cardText.ts";
import { kilotonnesWords } from "./units.ts";

test("names in capitals read as names; company forms, countries, initials and states keep theirs", () => {
  for (const [a, b] of [
    ["ALON USA ENERGY INC", "Alon USA Energy Inc"], ["BP PRODUCTS NORTH AMERICA INC", "BP Products North America Inc"], ["MONROE ENERGY LLC", "Monroe Energy LLC"],
    ["EXXONMOBIL REFINING & SUPPLY CO", "ExxonMobil Refining & Supply Co"], ["CHS MCPHERSON REFINERY INC", "CHS McPherson Refinery Inc"],
    ["CITY OF PLANO", "City of Plano"], ["HARRIS COUNTY MUD 165", "Harris County MUD 165"], ["HENRY COUNTY WATER AUTHORITY, GA", "Henry County Water Authority, GA"],
    ["NAS OCEANA", "NAS Oceana"], ["CHINCHILLA:II", "Chinchilla:II"], ["COEUR D'ALENE", "Coeur D'Alene"], ["ST CHARLES PARISH", "St Charles Parish"], ["AQUA PA BENSALEM", "Aqua PA Bensalem"],
    ["ATTU - 175 NM South of Attu, AK", "Attu - 175 NM South of Attu, AK"], ["SOUTHEAST TOKYO - 700NM ESE of Tokyo, JP", "Southeast Tokyo - 700NM ESE of Tokyo, JP"],
    ["Big Lake", "Big Lake"], ["Shell Offshore Inc.", "Shell Offshore Inc."], ["McDonald Tank Farm", "McDonald Tank Farm"],
  ]) assert.equal(titleCaseName(a), b);
  assert.equal(titleCaseName(null), "");
  assert.equal(titleCaseName(titleCaseName("ALON USA ENERGY INC")), "Alon USA Energy Inc", "twice is the same");
});

test("dates are written out, times follow the Local / Zulu setting, junk is left alone", () => {
  assert.equal(plainDate("2023-08-01 00:00:00"), "Aug 1, 2023");
  assert.equal(plainDate("2023-08"), "Aug 2023");
  assert.equal(plainDate("1962"), "1962");
  assert.equal(plainDate("2023-13-01"), "2023-13-01");
  const t = Date.UTC(2026, 11, 6, 20, 12);
  for (const x of [t, String(t), "2026-12-06T20:12:00Z", "2026-12-06 20:12:00", "2026-12-06T15:12:00-05:00"]) assert.equal(cardTime(x, { mode: "zulu" }), "2026-12-06 20:12Z", String(x));
  assert.equal(cardTime(t, { mode: "local", localZone: "America/New_York" }), "2026-12-06 3:12 PM EST");
  for (const x of [null, undefined, "", "null", "soon"]) assert.equal(cardTime(x), null);
});

test("what no source states is one row; chips hold at most four short values and nothing is lost", () => {
  assert.equal(notPublishedRow([]), null);
  assert.deepEqual(notPublishedRow(["owner", "operator"]), { label: "Not published", value: "owner, operator (in the sources we use)" });
  const items = [{ label: "A", value: "1" }, { label: "Long", value: "x".repeat(CHIP_VALUE_MAX + 1) }, { label: "None", value: null }, { label: "B", value: "2" }, { label: "C", value: "3" }, { label: "D", value: "4" }, { label: "E", value: "5" }];
  const { stats, facts } = chipsAndRows(items);
  assert.deepEqual(stats.map((s) => s.label), ["A", "B", "C", "D"]);
  assert.deepEqual(facts.map((s) => s.label), ["Long", "E"], "the fifth and the long one are rows");
});

test("tonnes and shares in words", () => {
  assert.equal(kilotonnesWords(1950), "1.95 million tonnes a year");
  assert.equal(kilotonnesWords(588), "588 thousand tonnes a year");
  assert.equal(kilotonnesWords(13867, false), "13.87 million tonnes");
  assert.equal(shareWords("Steel Co [100.0%]; Fund [12.50%]"), "Steel Co (100%); Fund (12.5%)");
});
