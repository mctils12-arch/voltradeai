import { test } from "node:test";
import assert from "node:assert/strict";
import { keepGood, staleLine } from "./refreshWords";

test("a failed refresh keeps the last good answer, for the same symbol only", () => {
  const good: { spot?: number; error?: string } = { spot: 230 };
  const first = keepGood(null, "AAPL", good, 1000);
  assert.deepEqual(first, { key: "AAPL", data: good, at: 1000 });
  assert.equal(keepGood(first, "AAPL", good, 1000), first, "nothing new: the same object");
  assert.equal(keepGood(first, "AAPL", undefined, 2000), first);
  assert.equal(keepGood(first, "AAPL", { error: "rate limited" }, 2000), first, "an error inside a normal answer does not replace the figures");
  assert.equal(keepGood(first, "MSFT", undefined, 2000), null, "another symbol never shows these");
  assert.equal(keepGood(first, null, undefined, 2000), null);
  assert.equal(keepGood(first, "AAPL", { spot: 231 }, 3000)?.data.spot, 231);
});

test("the line says when the figures are from", () => {
  const now = new Date(2026, 11, 28, 16, 5).getTime();
  assert.equal(staleLine(new Date(2026, 11, 28, 15, 58).getTime(), now), "These figures are from 3:58 PM. The refresh failed.");
  assert.equal(staleLine(new Date(2026, 11, 27, 9, 30).getTime(), now), "These figures are from Dec 27, 9:30 AM. The refresh failed.");
  assert.equal(staleLine(new Date(2025, 11, 31, 9, 30).getTime(), now), "These figures are from Dec 31, 2025, 9:30 AM. The refresh failed.");
});
