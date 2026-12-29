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
  const page = read("login.tsx"), inputs = page.match(/<Field [^\n]*type="(?:email|password)"[^\n]*/g) ?? [];
  assert.ok(inputs.length >= 4, `found ${inputs.length}`);
  assert.equal((page.match(/<input\b/g) ?? []).length, 2, "every box is a Field, apart from the tick for staying signed in");
  assert.match(page, /<label htmlFor=\{`signin-\$\{input\.name\}`\}>\{label\}<\/label>[\s\S]*<input id=\{`signin-\$\{input\.name\}`\}/);
  for (const i of inputs) { assert.match(i, /label="/); assert.match(i, /autoComplete="(?:username|email|current-password|new-password)"/); }
});

test("a Source link opens a page people can read, not the address our server reads from", () => {
  // each of these answered an error page or a bare file when opened (2026-12-27)
  const dead = ["https://api.finra.org", "https://cdn.finra.org", "https://comtradeapi.un.org", "https://wikimedia.org/api/", "https://marketdata.theocc.com",
    "https://www.sec.gov/data/foiadocsmidasdata", "https://www.epa.gov/airmarkets/", "https://www.census.gov/foreign-trade/reference/products/"];
  for (const f of fs.readdirSync(import.meta.dirname).filter((x) => x.endsWith(".tsx"))) {
    for (const m of read(f).matchAll(/href="(https:[^"]+)"/g)) assert.ok(!dead.some((d) => m[1].startsWith(d)), `${f}: ${m[1]}`);
  }
});
