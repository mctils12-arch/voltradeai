import { test } from "node:test";
import assert from "node:assert/strict";
import { tabAfterKey } from "./tabKeys";

test("the arrows walk the row and wrap; Home and End go to its ends", () => {
  assert.equal(tabAfterKey("ArrowRight", 0, 12), 1);
  assert.equal(tabAfterKey("ArrowRight", 11, 12), 0);
  assert.equal(tabAfterKey("ArrowLeft", 0, 12), 11);
  assert.equal(tabAfterKey("Home", 5, 12), 0);
  assert.equal(tabAfterKey("End", 5, 12), 11);
});

test("every other key, and a focus outside the row, is left alone", () => {
  for (const k of ["Enter", " ", "Tab", "ArrowDown", "a"]) assert.equal(tabAfterKey(k, 3, 12), null, k);
  assert.equal(tabAfterKey("ArrowRight", -1, 12), null);
});
