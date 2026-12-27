// The landing map's moving streaks must lie ON their cable (owner 2026-12-27:
// "the cables that have the data flow there straight lines on a curved line").
// Runs the shipped functions out of the raw landing script.
//   npx tsx --test client/src/pages/landingArcs.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

type P = [number, number];
const here = path.dirname(fileURLToPath(import.meta.url));
const script = fs.readFileSync(path.join(here, "_landing_script.js.txt"), "utf8");

function shipped(name: string): string {
  const m = new RegExp(`\\n  function ${name}\\([\\s\\S]*?\\n  }\\n`).exec(script);
  assert.ok(m, `${name} is in the landing script`);
  return m![0];
}
const { pointOnQuadratic, subQuadratic } = new Function(
  `${shipped("pointOnQuadratic")}${shipped("subQuadratic")} return { pointOnQuadratic, subQuadratic };`,
)() as {
  pointOnQuadratic: (a: P, b: P, c: P, t: number) => P;
  subQuadratic: (a: P, b: P, c: P, t0: number, t1: number) => [P, P, P];
};

// New York to London on a 1270 px page: a real cable of the landing map
const cable: [P, P, P] = [[376, 215], [504, 100], [632, 184]];

test("a streak lies exactly on its cable, at every point along it", () => {
  for (const [t0, t1] of [[0, 0.05], [0, 0.2], [0.3, 0.52], [0.78, 1]]) {
    const [a, b, c] = subQuadratic(...cable, t0, t1);
    for (let i = 0; i <= 20; i++) {
      const u = i / 20;
      const on = pointOnQuadratic(a, b, c, u);
      const want = pointOnQuadratic(...cable, t0 + (t1 - t0) * u);
      assert.ok(Math.hypot(on[0] - want[0], on[1] - want[1]) < 1e-9, `t ${t0}-${t1} at ${u}`);
    }
  }
});

test("the old streak (cable midpoint as control point) did not", () => {
  const [t0, t1] = [0.3, 0.52];
  const at = (t: number) => pointOnQuadratic(...cable, t);
  const mid = pointOnQuadratic(at(t0), at((t0 + t1) / 2), at(t1), 0.5);
  const want = at((t0 + t1) / 2);
  assert.ok(Math.hypot(mid[0] - want[0], mid[1] - want[1]) > 0.5, "the fault this test guards is measurable");
});

test("the drawn trail uses the exact stretch", () => {
  assert.match(script, /subQuadratic\(p\.stream\.from, p\.stream\.ctl, p\.stream\.to, Math\.max\(0, p\.t - p\.trailLength\), p\.t\)/);
  assert.match(script, /`M \$\{tail\[0\]\} \$\{tail\[1\]\} Q \$\{ctl\[0\]\} \$\{ctl\[1\]\} \$\{pos\[0\]\} \$\{pos\[1\]\}`/);
});
