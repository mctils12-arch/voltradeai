// Run: npx tsx --test client/src/lib/account.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { applyMapSettings, initials, isOwnPage, NAME_MAX, newPasswordProblem, PASSWORD_MIN, readMapSettings, safeNext, signInHref } from "./account";
import * as server from "../../../server/accountProfile";

test("sign-in comes back to the page that was asked for, its map view included", () => {
  assert.equal(signInHref(), "/login");
  assert.equal(signInHref("/app#/data"), "/login?next=%2Fapp%23%2Fdata");
  assert.equal(signInHref("/app", true), "/login?new=1&next=%2Fapp");
  assert.equal(safeNext(signInHref("/app?x=1#/data").slice("/login".length)), "/app?x=1#/data");
});
test("it never sends anyone to another site", () => {
  for (const bad of ["//evil.example", "https://evil.example", "/\\evil.example", "javascript:alert(1)", ""]) {
    assert.equal(safeNext(`?next=${encodeURIComponent(bad)}`), "/app", bad);
  }
});
test("the Moon page and the plane app are opened as pages of their own", () => {
  for (const p of ["/planeapp", "/planeapp/", "/planeapp/?hex=a1b2c3"]) assert.equal(isOwnPage(p), true, p);
  assert.equal(isOwnPage("/planeapps"), false);
  assert.equal(isOwnPage("/moon.html"), true);
  assert.equal(isOwnPage("/moon.html?x=1"), true);
  assert.equal(isOwnPage("/app#/data"), false);
});
test("the limits the pages show are the ones the server enforces", () => {
  assert.equal(server.passwordProblem("x".repeat(PASSWORD_MIN)), null);
  assert.equal(server.cleanName("x".repeat(NAME_MAX + 1)), null);
  assert.match(newPasswordProblem("short", "short") ?? "", /8/);
  assert.match(newPasswordProblem("long enough", "different") ?? "", /match/);
  assert.equal(newPasswordProblem("long enough", "long enough"), null);
});
test("badge letters", () => {
  assert.equal(initials("Ada Lovelace", "x@y.z"), "AL");
  assert.equal(initials("Ada", "x@y.z"), "A");
  assert.equal(initials(null, "x@y.z"), "X");
});
test("map settings travel, and nothing else on the device is read or changed", () => {
  const m = new Map([["vt-units", "metric"], ["vt-map-globe", "1"], ["private", "p"]]);
  const store = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), removeItem: (k: string) => void m.delete(k) };
  assert.deepEqual(readMapSettings(store), { "vt-units": "metric", "vt-map-globe": "1" });
  applyMapSettings(store, { "vt-units": "imperial", private: "changed" });
  assert.deepEqual([...m], [["vt-units", "imperial"], ["private", "p"]]);
});
