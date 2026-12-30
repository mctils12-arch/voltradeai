// Run: npx tsx --test client/src/lib/rowStay.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { RowStay } from "./rowStay.ts";

const all = ["a", "b", "c"].map((id) => ({ id }));
const ids = (l: Array<{ id: string }>) => l.map((x) => x.id).join("");

test("a row switched on stays in its group, and is listed under On now as well; closed, it goes where it belongs", () => {
  const s = new RowStay(() => true), on = new Set(["a"]), isOn = (l: { id: string }) => on.has(l.id);
  assert.deepEqual([ids(s.nowRows(all, isOn)), ids(s.groupRows(all, isOn))], ["a", "bc"]);
  on.add("b");
  assert.deepEqual([ids(s.nowRows(all, isOn)), ids(s.groupRows(all, isOn))], ["ab", "bc"]);
  on.delete("a"); // switched off in On now: the row keeps its place there
  assert.deepEqual([ids(s.nowRows(all, isOn)), ids(s.groupRows(all, isOn))], ["ab", "abc"]);
  s.tidy();
  assert.deepEqual([ids(s.nowRows(all, isOn)), ids(s.groupRows(all, isOn))], ["b", "ac"]);
});

test("on a computer every row moves at once, as before", () => {
  const s = new RowStay(() => false), on = new Set<string>(), isOn = (l: { id: string }) => on.has(l.id);
  assert.equal(ids(s.groupRows(all, isOn)), "abc");
  on.add("b");
  assert.deepEqual([ids(s.nowRows(all, isOn)), ids(s.groupRows(all, isOn))], ["b", "ac"]);
});
