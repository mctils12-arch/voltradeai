import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { applyFeedCredit, feedCredit } from "./feedCredit";
import { CREDIT_SOURCES } from "../credits";

test("FlyItalyADSB is credited on the map, with both links, only while one of its aircraft is drawn", () => {
  const line = feedCredit([{ provider: "adsbfi" }, { provider: "flyitalyadsb" }, { provider: "flyitalyadsb" }])!;
  assert.match(line, /^Flight data: /);
  assert.match(line, /<a href="https:\/\/flyitalyadsb\.com"[^>]*>FlyItalyADSB<\/a>/);
  assert.match(line, /<a href="https:\/\/creativecommons\.org\/licenses\/by-sa\/4\.0\/"[^>]*>CC BY-SA 4\.0<\/a>/);
  for (const none of [[{ provider: "adsblol" }, { provider: null }, null, {}], [], null, undefined]) assert.equal(feedCredit(none), undefined);
  const src: { attribution?: string } = {};
  applyFeedCredit(src, [{ provider: "flyitalyadsb" }]);
  assert.equal(src.attribution, line);
  applyFeedCredit(src, [{ provider: "adsbfi" }]);
  assert.equal(src.attribution, undefined, "gone with its last aircraft");
});

test("the registry row carries the licence's wording for the Credits page", () => {
  const row = CREDIT_SOURCES.find((s) => s.id === "flyitalyadsb")!;
  assert.equal(row.credit, "Flight data: FlyItalyADSB (flyitalyadsb.com), CC BY-SA 4.0");
  assert.equal(row.on_screen, "required");
  assert.equal(row.commercial_ok, true);
});

test("wiring: every write of the live aircraft source updates its credit in the same turn", () => {
  const src = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "..", "pages", "datamap.tsx"), "utf8");
  assert.match(src, /src\.setData\(fc\);\s+drawnMark = mark;[^\n]*\n\s+if \(id === "aircraft"\) applyFeedCredit\(src, dd\.aircraft\);/);
  assert.match(src, /applyFeedCredit\(map\.getSource\(srcId\) as [^,]+, dd\.aircraft\)/);
  assert.match(src, /hsrc\.setData\([^\n]*\n\s+drawnMark = heldMark;[^\n]*\n\s+if \(id === "aircraft"\) applyFeedCredit\(hsrc, lastPayload\.aircraft\);/);
});

test("the US en-route reports say what they are not for, only while one is drawn, and are not named after a government body", () => {
  const line = feedCredit([{ provider: "adsbfi" }, { provider: "usreports" }])!;
  assert.equal(line, "US en-route position reports: not for navigation or flight safety");
  assert.doesNotMatch(CREDIT_SOURCES.find((s) => s.id === "us-en-route-reports")!.name, /FAA/);
});
