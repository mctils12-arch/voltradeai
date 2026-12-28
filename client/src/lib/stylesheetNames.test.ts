// One class name, one meaning. Run: npx tsx --test client/src/lib/stylesheetNames.test.ts
//
// 2026-12-28: the clear sheet over the map that shows what a tap will pick was called "vt-pick" (mapClear.css), the
// name the bot page's trade cards had had for ten days (index.css). Every stylesheet is loaded on every page, so the
// sheet took the cards' half-dark background and the whole map stood at half its brightness, and the cards took the
// sheet's place: laid over each other, deaf to a press.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

const SRC = new URL("..", import.meta.url).pathname;
const read = (f: string) => readFileSync(join(SRC, f), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
/** the classes a stylesheet styles by themselves: ".x { ... }", alone or in a list */
function own(css: string): Set<string> {
  const out = new Set<string>();
  for (const m of css.matchAll(/([^{}]+)\{/g)) for (const s of m[1].split(",")) if (/^\s*\.[\w-]+\s*$/.test(s)) out.add(s.trim().slice(1));
  return out;
}
const base = own(read("index.css"));

// the same element, tuned again on purpose (phoneLayout.css is all of that kind: index.css's own elements on a phone)
const SAME_ELEMENT = new Set(["mobile-top-bar", "vt-layer-namebtn", "vt-map-page"]);

test("a stylesheet beside index.css brings its own names", () => {
  const files = ["mapClear.css", ...readdirSync(join(SRC, "components")).filter((f) => f.endsWith(".css")).map((f) => `components/${f}`)];
  assert.ok(files.length > 3 && base.has("vt-pick") && base.size > 500, "the stylesheets are read");
  for (const f of files) {
    const twice = [...own(read(f))].filter((c) => base.has(c) && !SAME_ELEMENT.has(c));
    assert.deepEqual(twice, [], `${f} styles a class index.css already uses for something else`);
  }
});

test("the sheets that lie over the whole map have no look of their own", () => {
  const sheet = readFileSync(join(SRC, "hooks/useTapPick.tsx"), "utf8").match(/<div className="([\w-]+)" data-vt-pick-layer/)?.[1];
  assert.equal(sheet, "vt-tap-pick");
  assert.ok(!base.has("vt-tap-pick"));
  const rule = read("mapClear.css").match(/\.vt-tap-pick \{([^}]*)\}/)?.[1] ?? "";
  assert.match(rule, /pointer-events: none/);
  assert.doesNotMatch(rule, /background|opacity|filter|box-shadow/);
});
