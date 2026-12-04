import { test } from "node:test";
import assert from "node:assert/strict";
import { nNumberToIcao, normalizeNNumber } from "./nNumber.ts";

test("block ends: N1 is A00001, N99999 is ADF7C7", () => {
  assert.equal(nNumberToIcao("N1"), "a00001");
  assert.equal(nNumberToIcao("N99999"), "adf7c7");
});

test("order: prefix, letter suffixes, then digit children", () => {
  assert.equal(nNumberToIcao("N1A"), "a00002");
  assert.equal(nNumberToIcao("N1AA"), "a00003");
  assert.equal(nNumberToIcao("N1AZ"), "a0001a");   // 1 + 24 letters after N1A
  assert.equal(nNumberToIcao("N1B"), "a0001b");
  assert.equal(nNumberToIcao("N10"), (0xa00001 + 601).toString(16));
  assert.equal(nNumberToIcao("N2"), (0xa00001 + 101711).toString(16));
  assert.equal(nNumberToIcao("N1000Z"), (0xa00001 + 601 + 601 + 601 + 24).toString(16));
  assert.equal(nNumberToIcao("N10000"), (0xa00001 + 601 + 601 + 601 + 25).toString(16));
});

test("input forms and rejects", () => {
  assert.equal(normalizeNNumber(" n843s "), "N843S");
  assert.equal(nNumberToIcao("843s"), nNumberToIcao("N843S"));
  for (const bad of ["N0", "N012", "N1I", "N1O", "N123456", "N1ABC", "N1A1", "G-ABCD", "", null]) {
    assert.equal(nNumberToIcao(bad as string), null, String(bad));
  }
});
