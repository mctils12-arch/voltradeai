import { test } from "node:test";
import assert from "node:assert/strict";
import { asLookup, asSymbols, readKept, writeKept } from "./keptInSession";

const store = new Map<string, string>();
Object.defineProperty(globalThis, "sessionStorage", { configurable: true, value: {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => { store.set(k, v); },
  removeItem: (k: string) => { store.delete(k); },
} });

test("a look-up is there after a refresh, and gone once it is forgotten", () => {
  assert.equal(readKept("a", asLookup), null);
  writeKept("a", "GME");
  assert.equal(readKept("a", asLookup), "GME");
  writeKept("a", null);
  assert.equal(readKept("a", asLookup), null);
});

test("the list of a visitor who is not signed in stays for the session", () => {
  writeKept("w", ["AAPL", "BRK.B"]);
  assert.deepEqual(readKept("w", asSymbols), ["AAPL", "BRK.B"]);
});

test("anything the page does not know is ignored", () => {
  store.set("bad", "{not json");
  assert.equal(readKept("bad", asLookup), null);
  store.set("bad", '["AAPL", 5, "<b>", "aapl"]');
  assert.deepEqual(readKept("bad", asSymbols), ["AAPL"]);
  assert.equal(readKept("bad", asLookup), null);
  store.set("bad", JSON.stringify("x".repeat(81)));
  assert.equal(readKept("bad", asLookup), null);
});
