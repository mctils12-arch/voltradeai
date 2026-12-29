import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { heldGl, holdGl, releaseGl } from "./glContexts.ts";

const fake = () => { const g = { lost: 0, getExtension: () => ({ loseContext: () => { g.lost++; } }) }; return g; };

test("a surface that is done is given back at once and no longer counted", () => {
  const a = fake(), b = fake();
  holdGl(a as never, "sky"); holdGl(b as never, "Moon");
  assert.deepEqual(heldGl(), ["sky", "Moon"]);
  releaseGl(a as never);
  assert.equal(a.lost, 1);
  assert.deepEqual(heldGl(), ["Moon"]);
  releaseGl(b as never); releaseGl(null);
  assert.deepEqual(heldGl(), []);
});

test("every file that opens a 3D surface of its own also gives it back", () => {
  const src = fileURLToPath(new URL("..", import.meta.url)), files: string[] = [];
  const walk = (d: string) => { for (const f of readdirSync(d)) { const p = join(d, f); if (statSync(p).isDirectory()) walk(p); else if (/\.tsx?$/.test(f) && !/\.test\./.test(f)) files.push(p); } };
  walk(src);
  const opens = files.filter((p) => /getContext\(\s*["'`]webgl|new WebGLRenderer\(\{(?![^}]*context: gl)/.test(readFileSync(p, "utf8")));
  assert.ok(opens.length >= 4, "the search still finds them");
  for (const p of opens) assert.match(readFileSync(p, "utf8"), /releaseGl\(|loseContext\(|forceContextLoss\(/, p.slice(src.length));
});
