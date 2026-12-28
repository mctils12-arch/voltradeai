// Run: npx tsx --test client/src/lib/freshVersion.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RELOAD_GAP_MS, entryOf, shouldReload } from "./freshVersion.ts";

test("entryOf reads the version's entry file from the page and from a script's address", () => {
  assert.equal(entryOf('<script type="module" crossorigin src="/assets/index-DgtW7jBp.js"></script>'), "/assets/index-DgtW7jBp.js");
  assert.equal(entryOf("https://voltradeai.com/assets/index-BauKTdc_.js"), "/assets/index-BauKTdc_.js");
  assert.equal(entryOf("<html>Bad gateway</html>"), null);
});

test("shouldReload: only for another version, and never twice in a row", () => {
  const now = 1_000_000_000;
  assert.equal(shouldReload("/a", "/b", 0, now), true);
  assert.equal(shouldReload("/a", "/a", 0, now), false);
  assert.equal(shouldReload("/a", null, 0, now), false, "an error page is no version");
  assert.equal(shouldReload(null, "/b", 0, now), false, "a development build has no entry file");
  assert.equal(shouldReload("/a", "/b", now - RELOAD_GAP_MS + 1, now), false, "it just did, and the server still answers otherwise");
  assert.equal(shouldReload("/a", "/b", now - RELOAD_GAP_MS, now), true);
});

test("the map takes a new version for the space view, and goes on into space after it", () => {
  const src = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(src, /import\("@\/lib\/celestial\/spaceFrame"\)\.catch\(async \(e\) => \{\s*await reloadIfOutdated\("space"\)/);
  assert.match(src, /takeResume\(\) === "space"\) void enterSpace/);
});
