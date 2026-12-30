import { test } from "node:test";
import assert from "node:assert/strict";
import { breakLine, hoursSince } from "./fleetCoverage";
import { dayWords } from "./dayWords";

test("a break is named with its date and direction, and says what compares", () => {
  const l = breakLine({ weeks: ["2026-08-10"], panel_n: 132, breaks: [{ first_week_after: "2026-11-16", ratio: 2.797 }], comparable_from: "2026-11-16" });
  assert.equal(l.kind, "break");
  assert.equal(l.text, `We see more flights since ${dayWords("2026-11-16")}, so hours before and after don't compare. To compare companies over time, use "Hours since ${dayWords("2026-11-16")}".`);
  assert.match(breakLine({ breaks: [{ first_week_after: "2026-11-16", ratio: 0.5 }] }).text, new RegExp(`^We see fewer flights since ${dayWords("2026-11-16")},`));
});

test("a drop reads as fewer, two breaks are both named, the latest decides", () => {
  const l = breakLine({ panel_n: 20, breaks: [{ first_week_after: "2026-09-07", ratio: 0.5 }, { first_week_after: "2026-11-16", ratio: 3 }] });
  assert.match(l.text, new RegExp(`^How many flights we see changed on ${dayWords("2026-09-07")} and ${dayWords("2026-11-16")}, so hours before and after those dates don't compare\\.`));
  assert.match(l.text, new RegExp(`use "Hours since ${dayWords("2026-11-16")}"\\.$`));
});

test("no break, unavailable, or an old build: never silent", () => {
  assert.equal(breakLine({ weeks: ["2026-08-10"], panel_n: 40, breaks: [] }).kind, "none");
  assert.match(breakLine({ weeks: ["2026-08-10"], panel_n: 40, breaks: [] }).text, new RegExp(`^We see about as many flights every week since ${dayWords("2026-08-10")}, so weeks compare with each other\\.$`));
  const u = breakLine({ unavailable: "only 3 complete weeks since 2026-08-10; 8 needed" });
  assert.equal(u.kind, "unknown");
  assert.equal(u.text, "We can't tell yet whether we see as many flights now as in earlier weeks, so weeks may not compare.");
  assert.equal(breakLine(undefined).kind, "unknown");
  assert.equal(breakLine(undefined).text, u.text);
});

test("hoursSince sums only weeks on or after the break; null without one", () => {
  const w = { "2026-11-09": { h: 4 }, "2026-11-16": { h: 10.3 }, "2026-11-23": { h: 2.1 } };
  assert.equal(hoursSince(w, "2026-11-16"), 12.4);
  assert.equal(hoursSince(w, null), null);
  assert.equal(hoursSince({}, "2026-11-16"), 0);
});
