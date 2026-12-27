import { test } from "node:test";
import assert from "node:assert/strict";
import { breakLine, hoursSince } from "./fleetCoverage";

test("a break is named with its week and size, and says what compares", () => {
  const l = breakLine({ weeks: ["2026-08-10"], panel_n: 132, breaks: [{ first_week_after: "2026-11-16", ratio: 2.797 }], comparable_from: "2026-11-16" });
  assert.equal(l.kind, "break");
  assert.match(l.text, /week of 2026-11-16 \(2\.8×\)/);
  assert.match(l.text, /panel of 132 owners/);
  assert.match(l.text, /before and after 2026-11-16 do not compare/);
  assert.match(l.text, /"since 2026-11-16" column compares/);
});

test("a drop reads as lower, two breaks are both named, the latest decides", () => {
  const l = breakLine({ panel_n: 20, breaks: [{ first_week_after: "2026-09-07", ratio: 0.5 }, { first_week_after: "2026-11-16", ratio: 3 }] });
  assert.match(l.text, /2026-09-07 \(2\.0× lower\) and the week of 2026-11-16 \(3\.0×\)/);
  assert.match(l.text, /before and after 2026-11-16/);
});

test("no break, unavailable, or an old build: never silent", () => {
  assert.equal(breakLine({ weeks: ["2026-08-10"], panel_n: 40, breaks: [] }).kind, "none");
  assert.match(breakLine({ weeks: ["2026-08-10"], panel_n: 40, breaks: [] }).text, /weeks compare/);
  const u = breakLine({ unavailable: "only 3 complete weeks since 2026-08-10; 8 needed" });
  assert.equal(u.kind, "unknown");
  assert.match(u.text, /only 3 complete weeks/);
  assert.equal(breakLine(undefined).kind, "unknown");
});

test("hoursSince sums only weeks on or after the break; null without one", () => {
  const w = { "2026-11-09": { h: 4 }, "2026-11-16": { h: 10.3 }, "2026-11-23": { h: 2.1 } };
  assert.equal(hoursSince(w, "2026-11-16"), 12.4);
  assert.equal(hoursSince(w, null), null);
  assert.equal(hoursSince({}, "2026-11-16"), 0);
});
