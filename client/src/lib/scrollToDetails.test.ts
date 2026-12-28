import { test } from "node:test";
import assert from "node:assert/strict";
import { detailScrollOptions, scrollToDetails } from "./scrollToDetails";

test("a reader who asked for less motion gets a jump, not a glide", () => {
  assert.deepEqual(detailScrollOptions(true), { behavior: "instant", block: "start" });
  assert.deepEqual(detailScrollOptions(false, "nearest"), { behavior: "smooth", block: "nearest" });
});

test("the element is scrolled once, and a missing one is no error", () => {
  const calls: unknown[] = [];
  scrollToDetails({ scrollIntoView: (o: unknown) => { calls.push(o); } } as unknown as Element, "nearest");
  scrollToDetails(null);
  assert.deepEqual(calls, [{ behavior: "smooth", block: "nearest" }]);
});
