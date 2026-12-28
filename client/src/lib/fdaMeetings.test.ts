import { test } from "node:test";
import assert from "node:assert/strict";
import { fdaToday, splitMeetings } from "./fdaMeetings";

const m = (date: string | null, pub = "2026-09-01") => ({ t: "adcom", date, pub });

test("upcoming meetings come soonest first, past ones newest first, and today is still upcoming", () => {
  const events = [m("2026-03-02"), m("2027-02-10"), m("2026-12-27"), m("2026-11-05"), m("2027-01-08")];
  const s = splitMeetings(events, "2026-12-27");
  assert.deepEqual(s.upcoming.map((e) => e.date), ["2026-12-27", "2027-01-08", "2027-02-10"]);
  assert.deepEqual(s.past.map((e) => e.date), ["2026-11-05", "2026-03-02"]);
  assert.deepEqual(events.map((e) => e.date)[0], "2026-03-02", "the feed's own list is not reordered");
});

test("a notice with no readable date is neither upcoming nor past, newest notice first", () => {
  const s = splitMeetings([m(null, "2026-08-01"), m(null, "2026-12-01"), m("2026-01-01")], "2026-12-27");
  assert.deepEqual(s.undated.map((e) => e.pub), ["2026-12-01", "2026-08-01"]);
  assert.equal(s.upcoming.length, 0);
  assert.equal(s.past.length, 1);
});

test("approvals never land among the meetings", () => {
  const s = splitMeetings([{ t: "approval", date: "2027-01-01", pub: null }], "2026-12-27");
  assert.deepEqual([s.upcoming.length, s.undated.length, s.past.length], [0, 0, 0]);
});

test("today is Washington's date, not UTC's", () => {
  assert.equal(fdaToday(Date.parse("2026-12-28T03:00:00Z")), "2026-12-27");
  assert.equal(fdaToday(Date.parse("2026-12-28T06:00:00Z")), "2026-12-28");
});
