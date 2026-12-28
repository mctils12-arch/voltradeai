import { test } from "node:test";
import assert from "node:assert/strict";
import { menuAfterPress } from "./navMenu";

test("a press keeps the menu that the hover just opened; the next press closes it", () => {
  assert.equal(menuAfterPress("trade", "trade", null), "trade");
  assert.equal(menuAfterPress("trade", "trade", "trade"), null);
});

test("a press opens a closed menu, and another menu's press takes over", () => {
  assert.equal(menuAfterPress("data", null, null), "data");
  assert.equal(menuAfterPress("data", null, "data"), "data", "closed by Escape or by leaving: a press opens it");
  assert.equal(menuAfterPress("data", "trade", "trade"), "data");
});
