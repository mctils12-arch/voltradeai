// The map's cards and layer rows (card audit 2026-12-28): four chips are drawn, so none may carry a fifth; no working
// notes, no typed glyphs, and every "Source" link goes to a page made for people.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";

const src = readFileSync("client/src/pages/datamap.tsx", "utf8");

/** the literal or call that opens at `i` with "[" or "(" */
function literal(s: string, i: number): string {
  const [open, close] = s[i] === "[" ? ["[", "]"] : ["(", ")"];
  let depth = 0;
  for (let j = i; j < s.length; j++) { if (s[j] === open) depth++; else if (s[j] === close && --depth === 0) return s.slice(i, j + 1); }
  return "";
}

test("no card on the page lists more than four chips", () => {
  const all = Array.from(src.matchAll(/\bstats: \[/g), (m) => literal(src, m.index! + 7));
  assert.ok(all.length >= 8, `${all.length} found: the scan has drifted`);
  for (const s of all) assert.ok((s.match(/\{ label:/g) ?? []).length <= 4, s.slice(0, 300));
});

test("no card or layer row shows the working notes behind the data", () => {
  const files = execFileSync("git", ["ls-files", "client/src/lib/*.ts", "client/src/lib/**/*.ts"], { encoding: "utf8" }).split("\n").filter((f) => f && !f.includes(".test."));
  const NOTES = /gate-?\s?\d\(|gate-2|gate-locked|validation-gated|ladder-gated|ladder validation|DEMO_KEY|research\/\S+\.md|tripwire|inference roots|RAW (ground-truth|satellite|proximity|display|statistics)|^RAW:|p90 /;
  // the page: what its cards and its layers' status lines say
  const page = Array.from(src.matchAll(/\bset(Detail|Status)\(/g), (m) => literal(src, m.index! + m[0].length - 1));
  assert.ok(page.length > 200, `${page.length} found: the scan has drifted`);
  for (const p of page) assert.doesNotMatch(p.replace(/(^|\s)\/\/.*$/gm, ""), NOTES);
  for (const f of files) {
    if (f.endsWith("layerText.ts") || f.endsWith("streamWords.ts")) continue; // the words they remove
    const code = readFileSync(f, "utf8").replace(/\/\*[\s\S]*?\*\//g, "").split("\n").map((l) => l.replace(/(^|\s)\/\/.*$/, "")).join("\n");
    for (const m of Array.from(code.matchAll(/"([^"\n]{12,})"|`([^`]{12,}?)`/g))) assert.doesNotMatch(m[1] ?? m[2], NOTES, f);
  }
  assert.doesNotMatch(src, /title: `(⚠|≈|▲)/);
  assert.match(src, /layerDescription\(l\.id, l\.description\)/);
});

test("source links open the publisher's own page, not a developer page or our code", async () => {
  for (const f of ["snotel", "tideGauges", "lightning", "assetEvents"]) {
    const s = readFileSync(`client/src/lib/${f}.ts`, "utf8");
    assert.doesNotMatch(s, /swagger-ui|tidesandcurrents\.noaa\.gov\/api|registry\.opendata\.aws|github\.com/, f);
  }
});
