// Run: npx tsx --test client/src/lib/noteFold.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { FOLD_MEDIA, FOLD_NOTES, foldTap } from "./noteFold.ts";

const note = (tall: boolean) => {
  const at = new Set<string>();
  const n = { scrollHeight: tall ? 120 : 63, clientHeight: 63, hasAttribute: (k: string) => at.has(k), setAttribute: (k: string) => void at.add(k), removeAttribute: (k: string) => void at.delete(k) };
  const from = (link = false) => ({ closest: (q: string) => (q === FOLD_NOTES ? n : link ? {} : null) }) as unknown as Element;
  return { at, from };
};

test("a tap opens a note that is cut and closes it again; a note that fits, a link in it and picked text are left alone", () => {
  const n = note(true);
  assert.equal(foldTap(n.from(), ""), true);
  assert.ok(n.at.has("data-open"));
  assert.equal(foldTap(n.from(), ""), true);
  assert.ok(!n.at.has("data-open"));
  assert.equal(foldTap(n.from(true), ""), false);
  assert.equal(foldTap(n.from(), "picked"), false);
  assert.equal(foldTap(note(false).from(), ""), false);
  assert.equal(foldTap(null, ""), false);
});

test("the sheet cuts what this opens, on a phone only, and nothing in it reaches a wider screen", () => {
  const css = readFileSync(new URL("../dataPhone.css", import.meta.url), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").trim();
  assert.ok(css.startsWith(`@media ${FOLD_MEDIA} {`));
  let depth = 0, tops = 0;
  for (const c of css) { if (c === "{" && depth++ === 0) tops++; if (c === "}") depth--; }
  assert.equal(tops, 1, "one phone query holds it all");
  assert.ok(css.includes(`${FOLD_NOTES}:not([data-open]) {`));
  for (const rule of css.split("}").map((r) => r.split("{").at(-2)?.trim() ?? "").filter((r) => r && !r.startsWith("@"))) assert.ok(rule.startsWith(".vt-filings-page"), rule);
});
