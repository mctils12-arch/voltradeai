import { test } from "node:test";
import assert from "node:assert/strict";
import { shootEase, shootMs, shootPath, shootPoint } from "./shootPath.ts";

const AU = 1.495978707e11;
/** [name, gap, height at the start, height at the end] */
const TRIPS: [string, number, number, number][] = [
  ["Io to Europa", 5e8, 4e6, 4e6], ["Earth to the Moon", 3.8e8, 1.2e7, 4e6], ["the Moon to a rover on Mars", 1.2 * AU, 3000, 900],
  ["Earth to Neptune", 29 * AU, 1e7, 6e7], ["Neptune to Mercury", 30.4 * AU, 6e7, 5e6], ["Earth to a star", 4.1e16, 1e7, 2e9],
  ["to the galaxy's middle", 2.5e20, 1e7, 1e13], ["to Andromeda", 2.4e22, 1e7, 1e21], ["back from Andromeda", 2.4e22, 1e21, 1e7],
];

test("every trip starts and lands exactly where it should, and never goes back on itself", () => {
  for (const [name, gap, a, b] of TRIPS) {
    const p = shootPath(gap, a, b), s = p.at(0), e = p.at(1);
    assert.deepEqual([s.height, s.gone, s.left], [a, 0, 1], name);
    assert.deepEqual([e.height, e.gone, e.left], [b, 1, 0], name);
    let last = p.at(0), up = true;
    for (let i = 1; i <= 2000; i++) {
      const q = p.at(i / 2000);
      assert.ok(Number.isFinite(q.height) && q.height > 0, `${name} at ${i}`);
      assert.ok(q.gone >= last.gone - 1e-9 && q.left <= last.left + 1e-9, `${name}: the way only grows (${i})`);
      if (up && q.height < last.height) up = false;
      if (!up) assert.ok(q.height <= last.height * (1 + 1e-9), `${name}: up once, down once (${i})`);
      last = q;
    }
  }
});

test("the picture never slides faster than the eye can follow", () => {
  // the way covered in one step, against the height it is seen from: a screen is about two thirds of that high
  for (const [name, gap, a, b] of TRIPS) {
    const p = shootPath(gap, a, b), N = Math.round(p.durMs / 16.7);
    let worst = 0, zoom = 0, last = p.at(0);
    for (let i = 1; i <= N; i++) {
      const q = p.at(shootEase(i / N));
      const moved = q.gone < 0.5 ? q.gone - last.gone : last.left - q.left;
      worst = Math.max(worst, (moved * gap) / Math.min(q.height, last.height));
      zoom = Math.max(zoom, Math.abs(Math.log(q.height / last.height)));
      last = q;
    }
    // (1e7 m to another galaxy in 7 s: no curve does that slowly)
    const far = gap > 1e15;
    assert.ok(worst < (far ? 0.45 : 0.16), `${name}: ${worst.toFixed(3)} heights in one picture`);
    assert.ok(zoom < (far ? 0.6 : 0.2), `${name}: zoom ${zoom.toFixed(3)} in one picture`);
  }
});

test("both ends are whole in the picture at the top of the curve", () => {
  const p = shootPath(29 * AU, 1e7, 6e7);
  let top = 0;
  for (let i = 0; i <= 1000; i++) top = Math.max(top, p.at(i / 1000).height);
  assert.ok(top > 29 * AU * 0.8 && top < 29 * AU * 2, `${(top / AU).toFixed(1)} AU high for a 29 AU way`);
});

test("nothing jumps at the middle, where the count changes from one end to the other, nor on arrival", () => {
  for (const [name, gap, a, b] of TRIPS) {
    const p = shootPath(gap, a, b), from = { x: 1.2e11, y: -3e10, z: 5e9 }, to = { x: 1.2e11 + gap * 0.6, y: -3e10 + gap * 0.8, z: 5e9 };
    const at = (e: number) => { const q = p.at(e), v = shootPoint(from, to, q), c = v.end === "from" ? from : to; return { p: { x: c.x + v.v.x, y: c.y + v.v.y }, h: q.height, v: v.v }; };
    const l = at(0.5 - 1e-9), r = at(0.5 + 1e-9);
    assert.ok(Math.hypot(l.p.x - r.p.x, l.p.y - r.p.y) < 1e-5 * l.h, name);
    assert.ok(Math.abs(l.h / r.h - 1) < 1e-6, name);
    // the last thousandth: what is left is far smaller than the height, to the end
    const z = at(1 - 1e-12);
    assert.ok(Math.hypot(z.v.x, z.v.y) < 1e-6 * z.h, `${name}: ${Math.hypot(z.v.x, z.v.y)} m left at ${z.h} m`);
  }
});

test("a trip with no way to go is a plain zoom", () => {
  const p = shootPath(0, 1e6, 1e8);
  assert.ok(Math.abs(p.at(0.5).height / 1e7 - 1) < 1e-9);
  assert.deepEqual(p.at(1), { height: 1e8, gone: 1, left: 0 });
});

test("how long it takes", () => {
  const ms = (gap: number, a: number, b: number) => shootPath(gap, a, b).durMs;
  assert.ok(ms(3.8e8, 1.2e7, 4e6) < 3200);
  assert.ok(ms(29 * AU, 1e7, 6e7) > 3500 && ms(29 * AU, 1e7, 6e7) < 5500);
  assert.equal(ms(2.4e22, 1e7, 1e7), 7000);
  assert.equal(shootMs(0), 1300);
});
