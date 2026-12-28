// Run: npx tsx --test client/src/lib/twoFinger.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { TwoFingerGesture, type TwoFingerDelta } from "./twoFinger.ts";

const run = (steps: Array<[number, number, number]>, a = [100, 200], b = [200, 200]): TwoFingerDelta => {
  const g = new TwoFingerGesture();
  g.down(1, a[0], a[1]);
  g.down(2, b[0], b[1]);
  const sum = { zoom: 0, bearing: 0, pitch: 0 };
  for (const [id, x, y] of steps) {
    const d = g.move(id, x, y);
    if (d) { sum.zoom += d.zoom; sum.bearing += d.bearing; sum.pitch += d.pitch; }
  }
  return sum;
};

test("pinch: twice the spread is one zoom level in, half is one out, with no turn or tilt", () => {
  const near = (v: number, w: number) => assert.ok(Math.abs(v - w) < 0.1, `${v} vs ${w}`);
  const inn = run(Array.from({ length: 100 }, (_, i) => [2, 201 + i, 200] as [number, number, number]));
  near(inn.zoom, 1);
  assert.deepEqual([inn.bearing, inn.pitch], [0, 0]);
  near(run(Array.from({ length: 50 }, (_, i) => [2, 199 - i, 200] as [number, number, number])).zoom, -1);
});

test("twist: below the threshold nothing turns; clockwise fingers lower the bearing", () => {
  const arc = (deg: number) => Array.from({ length: deg }, (_, i) => {
    const r = ((i + 1) * Math.PI) / 180;
    return [2, 100 + 100 * Math.cos(r), 200 + 100 * Math.sin(r)] as [number, number, number];
  });
  assert.equal(Math.abs(run(arc(8)).bearing), 0);
  const t = run(arc(40));
  assert.ok(t.bearing < -25 && t.bearing > -41, String(t.bearing));
  assert.ok(Math.abs(t.zoom) < 0.01);
});

test("two fingers up together tilt toward the horizon and do not zoom", () => {
  const s: Array<[number, number, number]> = [];
  for (let i = 1; i <= 40; i++) { s.push([1, 100, 200 - i]); s.push([2, 200, 200 - i]); }
  const t = run(s);
  assert.ok(t.pitch > 12 && t.pitch <= 20, String(t.pitch));
  assert.deepEqual([t.zoom, t.bearing], [0, 0]);
});

test("one finger, a third finger, or a lifted finger gives nothing", () => {
  const g = new TwoFingerGesture();
  g.down(1, 0, 0);
  assert.equal(g.move(1, 50, 50), null);
  g.down(2, 100, 0);
  assert.equal(g.active, true);
  g.down(3, 100, 100);
  assert.equal(g.move(2, 300, 0), null);
  g.up(3);
  g.up(2);
  assert.equal(g.move(1, 90, 0), null);
  assert.equal(g.move(9, 1, 1), null, "a finger that never landed here");
});
