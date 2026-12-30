// An answer that says "still loading" must never be kept by the browser as if
// it were the real one. Eight map layers set a one-day cache before they knew
// which they had, so whoever opened one in the first minutes after a restart
// kept an empty layer for a day (found 2026-12-28).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const src = fs.readFileSync(path.join(import.meta.dirname, "routes.ts"), "utf8");

test("no route promises a long cache before its still-loading answer", () => {
  const bad: string[] = [];
  let seen = 0;
  for (const m of src.matchAll(/app\.get\("([^"]+)"/g)) {
    const body = src.slice(m.index, m.index + 2500).split(/\n {2}\}\);/)[0];
    const warming = body.search(/warming_up: true/);
    if (warming < 0) continue;
    seen += 1;
    for (const c of body.slice(0, warming).matchAll(/res\.set\("Cache-Control", ([^\n]*)\);/g)) {
      const age = Number(/max-age=(\d+)/.exec(c[1])?.[1] ?? 0);
      if (age > 600 && !/\? "public, max-age=\d+" : "no-cache"$/.test(c[1])) bad.push(`${m[1]} (${age} s)`);
    }
  }
  assert.ok(seen >= 8, `only ${seen} routes with a still-loading answer found`);
  assert.deepEqual(bad, []);
});
