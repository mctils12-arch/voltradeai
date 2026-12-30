// Seen from low down and while dragging: nothing repeats, no part ends in a line, hills and cloud keep together.
// Run: npx tsx --test client/src/lib/clouds3d/*.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { AIR, CLOUD_FRAG, JOIN, SMOOTH } from "./shader";

test("nothing repeats and nothing ends in a line: the billows are read from a place that changes, the close-up fades over its outer half", () => {
  const s = CLOUD_FRAG(false);
  assert.match(s, /never\(q1 \* 0\.043/); assert.match(s, /smoothstep\(0\.50, 0\.97/); assert.ok(!/q \* vec3\(0\.10, 0\.10, 0\.42\)/.test(s), "no streaks along one fixed axis");
  assert.match(s, /0\.02 \* span\.y/, "clear sky has a distance too, so it slides along with the cloud beside it"); assert.match(SMOOTH, /s\.a \+ 0\.004/);
});
test("cloud as low as the hills goes up with them, and nothing is moved 8 km above them or where there are none", () => {
  // the shader's own words, worked out here
  const body = /float real\(float h, float peaks\) \{([\s\S]*?)\n\}/.exec(CLOUD_FRAG(false))![1], js = body.replace(/float k = /, "const k = ").replace(/, g = k \* peaks/, ", g = k * peaks").replace(/min\(/g, "Math.min(").replace(/max\(/g, "Math.max(");
  const real = (h: number, peaks: number, taller: number): number => new Function("h", "peaks", "u_taller", js)(h, peaks, taller) as number, near = (a: number, b: number): void => assert.ok(Math.abs(a - b) < 1e-6, `${a} ${b}`);
  near(real(5.2, 4, 0.3), 4); near(real(12.5, 4, 0.3), 12.5); near(real(2, 0, 0.3), 2); near(real(3, 3, 0), 3);
  for (const t of [0.3, 1, 2]) { let last = -1; for (let h = 0; h < 16; h += 0.1) { const v = real(h, 4.5, t); assert.ok(v > last && v <= h + 1e-9, `${t} ${h}`); last = v; } }
});
test("from low down a sea of cloud is one, what is near stays see-through, and by day the sky above is blue", () => {
  assert.match(JOIN(false), /mix\(0\.62, 0\.95, smoothstep\(5\.0, 16\.0, km\)\)/);
  assert.match(AIR(false), /deep = \(1\.0 - smoothstep\(9\.0, 40\.0, u_height\)\) \* day/);
});
