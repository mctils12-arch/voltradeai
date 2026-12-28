// Small things every page needs: a word for a wrong address, and a sign-in
// form that a password manager and a screen reader can read.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const read = (p: string) => fs.readFileSync(path.join(import.meta.dirname, p), "utf8");

test("an address with no page says so, instead of showing the front page", () => {
  const app = read("../App.tsx");
  assert.match(app, /<Route component=\{NotFoundPage\} \/>\s*<\/Switch>/);
  assert.equal((app.match(/component=\{LandingPage\}/g) ?? []).length, 1, "the front page answers only its own address");
  const page = read("not-found.tsx");
  assert.match(page, /There is no page at this address/);
  assert.match(page, /href="\/app"/);
});

test("every box on the sign-in page has a name, and says what a password manager should put in it", () => {
  const inputs = read("login.tsx").match(/type="(?:email|password)"[^\n]*/g) ?? [];
  assert.ok(inputs.length >= 8, `found ${inputs.length}`);
  for (const i of inputs) { assert.match(i, /aria-label="/); assert.match(i, /autoComplete="(?:username|email|current-password|new-password)"/); }
});
