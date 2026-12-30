// Run: npx tsx --test client/src/lib/twoFinger.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { TwoFingerGesture, whichGesture, type TwoFingerDelta } from "./twoFinger.ts";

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

// 2026-12-29 (owner, on his phone): "it's sort of hard to move like up and down, as in like your tilt"
const drag = (a: [number, number], b: [number, number], da: [number, number], db: [number, number], n = 20) => {
  const g = new TwoFingerGesture();
  g.down(1, ...a); g.down(2, ...b);
  const sum = { zoom: 0, bearing: 0, pitch: 0 };
  for (let i = 1; i <= n; i++) {
    const at = (p: [number, number], d: [number, number], id: number) => ({ id, x: p[0] + (d[0] * i) / n, y: p[1] + (d[1] * i) / n });
    const d = g.moveAll([at(a, da, 1), at(b, db, 2)]);
    if (d) { sum.zoom += d.zoom; sum.bearing += d.bearing; sum.pitch += d.pitch; }
  }
  return { ...sum, doing: g.doing };
};

test("a tilt is a tilt however the fingers lie: beside each other, at a slant, or one above the other", () => {
  for (const b of [[200, 200], [180, 120], [110, 90], [100, 80], [150, 320]] as Array<[number, number]>) {
    const t = drag([100, 200], b, [0, -80], [0, -80]);
    assert.equal(t.doing, "tilt", String(b));
    assert.ok(t.pitch > 34 && t.pitch <= 40, `${b}: ${t.pitch}`);
    assert.deepEqual([t.zoom, t.bearing], [0, 0]);
  }
});

test("a hand is not a ruler: a lazier thumb, a drift sideways, a little pinch or twist on the way is still a tilt", () => {
  assert.equal(drag([100, 300], [180, 180], [6, -45], [14, -80]).doing, "tilt");
  assert.equal(drag([100, 300], [180, 180], [-8, -70], [12, -78]).doing, "tilt");
  assert.equal(drag([100, 200], [200, 230], [30, 60], [28, 70]).doing, "tilt");
  assert.ok(drag([100, 200], [200, 230], [0, 60], [0, 70]).pitch < -25, "down is flatter");
});

test("a pinch or a twist stays one at any slant, also with the thumb planted", () => {
  assert.equal(drag([100, 300], [180, 180], [0, 0], [30, -60]).doing, "zoom");
  assert.equal(drag([100, 300], [100, 180], [0, 40], [0, -40]).doing, "zoom");
  assert.equal(drag([100, 200], [200, 200], [0, 40], [0, -40]).doing, "zoom");
  assert.equal(drag([100, 200], [200, 200], [60, 0], [60, 4]).doing, "zoom", "both sideways is the map's own pan");
  // and with a hand that drifts up or down as it pinches: 60 px of finger, the thumb slipping the same way
  for (const slip of [-18, -10, 10, 18]) {
    const t = drag([100, 300], [170, 190], [-4, slip], [22, Math.sign(slip) * 60]);
    assert.deepEqual([t.doing, t.pitch], ["zoom", 0], `thumb slips ${slip}`);
  }
});

test("nothing is decided before the fingers have gone somewhere", () => {
  const p = (x: number, y: number) => ({ x, y });
  assert.equal(whichGesture(p(0, 0), p(100, 0), p(3, -5), p(98, -4)), null);
});
