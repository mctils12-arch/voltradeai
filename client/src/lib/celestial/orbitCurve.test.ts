// orbitCurve: the line is the real path at any zoom, goes through the body, and costs nothing when nothing moves.
import test from "node:test";
import assert from "node:assert/strict";
import { CURVE_TOL_PX, OrbitCurve, type CurvePath, type CurveView } from "./orbitCurve.ts";
import { defaultBodyRegistry } from "./spaceFrame.ts";
import { AU_M, compressDistance } from "./scaleModel.ts";
import { ORBIT_SAMPLES_MOON, ORBIT_SAMPLES_PLANET } from "./orbitPath.ts";

const NOW = Date.UTC(2026, 11, 29, 16, 15);
const DAY = 86_400_000;
const reg = defaultBodyRegistry();
const def = (id: string) => reg.find((d) => d.id === id)!;
type V = { x: number; y: number; z: number };
const rel = (id: string) => (t: number): V => {
  const p = def(id).ephemeris(t), par = def(id).parentId ? def(def(id).parentId!).ephemeris(t) : { x: 0, y: 0, z: 0 };
  return { x: p.x - par.x, y: p.y - par.y, z: p.z - par.z };
};
const squeeze = (v: V, c: number): V => { const r = Math.hypot(v.x, v.y, v.z), f = compressDistance(r, c) / r; return { x: v.x * f, y: v.y * f, z: v.z * f }; };
const curve = (id: string, c?: () => number): OrbitCurve => {
  const at = rel(id);
  return new OrbitCurve((t, o, i) => { const p = at(t); o[i] = p.x; o[i + 1] = p.y; o[i + 2] = p.z; }, def(id).orbitPeriodDays! * DAY,
    def(id).parentId ? ORBIT_SAMPLES_MOON : ORBIT_SAMPLES_PLANET,
    c && ((p, o) => { const q = squeeze({ x: p[o], y: p[o + 1], z: p[o + 2] }, c()); p[o] = q.x; p[o + 1] = q.y; p[o + 2] = q.z; }));
};
const norm = (v: V): V => { const l = Math.hypot(v.x, v.y, v.z); return { x: v.x / l, y: v.y / l, z: v.z / l }; };
const cross = (a: V, b: V): V => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
/** a camera `up` metres above the orbit plane over point p, looking down at it. */
const over = (p: V, up: number, dx = 0): CurveView => {
  const f = norm({ x: 0.2, y: 0.1, z: -1 }), r = norm(cross(f, { x: 0, y: 1, z: 0 })), u = cross(r, f);
  return { x: p.x - f.x * up + dx, y: p.y - f.y * up, z: p.z - f.z * up, r, u, f, k: 1100, cx: 720, cy: 450, w: 1440, h: 900 };
};
const project = (v: CurveView, p: V): { x: number; y: number; z: number } => {
  const a = { x: p.x - v.x, y: p.y - v.y, z: p.z - v.z }, d = (q: V) => a.x * q.x + a.y * q.y + a.z * q.z, z = d(v.f);
  return { x: v.cx + (v.k * d(v.r)) / z, y: v.cy - (v.k * d(v.u)) / z, z };
};
type Seg = [number, number, number, number];
const record = (): CurvePath & { segs: Seg[] } => {
  let x = 0, y = 0; const segs: Seg[] = [];
  return { segs, moveTo(a, b) { x = a; y = b; }, lineTo(a, b) { segs.push([x, y, a, b]); x = a; y = b; } };
};
const off = (s: Seg, x: number, y: number): number => {
  const dx = s[2] - s[0], dy = s[3] - s[1], t = Math.max(0, Math.min(1, ((x - s[0]) * dx + (y - s[1]) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(s[0] + dx * t - x, s[1] + dy * t - y);
};
const worst = (id: string, v: CurveView, segs: Seg[], span: number, map = (p: V): V => p): { px: number; seen: number } => {
  let px = 0, seen = 0;
  for (let i = -4000; i <= 4000; i++) {
    const q = project(v, map(rel(id)(NOW + (i / 4000) * span)));
    if (q.z <= 0 || q.x < 0 || q.y < 0 || q.x > v.w || q.y > v.h) continue;
    seen++;
    px = Math.max(px, Math.min(...segs.map((s) => off(s, q.x, q.y))));
  }
  return { px, seen };
};

test("OWNER 2026-12-29: the Moon's path is drawn on the real path at every zoom, not in straight pieces", () => {
  const c = curve("moon"), here = rel("moon")(NOW);
  c.ready(NOW);
  for (const up of [2e9, 4e8, 4e7, 4e6, 3e5]) {
    const v = over(here, up), rec = record();
    c.draw(rec, v, 0, 0, 0, NOW, here);
    const { px, seen } = worst("moon", v, rec.segs, Math.min(13 * DAY, (up / 1000) * 2000));
    assert.ok(seen > 200, `${up}: only ${seen} of the path's points on screen`);
    assert.ok(px <= CURVE_TOL_PX, `${up} m up: the line leaves the path by ${px.toFixed(2)} px`);
    assert.ok(rec.segs.length < 700, `${up}: ${rec.segs.length} pieces`);
  }
});

test("the 96 points alone left the path by tens of pixels there", () => {
  const n = 96, P = def("moon").orbitPeriodDays! * DAY, i = Math.floor(NOW / (P / n)), at = rel("moon");
  const t0 = i * (P / n), v = over(at(t0 + P / n / 2), 4e6), a = project(v, at(t0)), b = project(v, at(t0 + P / n));
  assert.ok(off([a.x, a.y, b.x, b.y], 720, 450) > 40);
});

test("the line goes exactly through the body, and the trail ends on it from behind", () => {
  for (const id of ["moon", "phobos", "titan"]) {
    const c = curve(id), here = rel(id)(NOW), v = over(here, 1e7), rec = record(), trail = record();
    c.ready(NOW);
    c.draw(rec, v, 0, 0, 0, NOW, here);
    assert.ok(Math.min(...rec.segs.map((s) => off(s, 720, 450))) < 1e-6, id);
    c.draw(trail, v, 0, 0, 0, NOW, here, NOW - c.periodMs / 6, NOW);
    const last = trail.segs[trail.segs.length - 1];
    assert.ok(Math.hypot(last[2] - 720, last[3] - 450) < 1e-6, `${id}: the trail stops at ${last[2]}, ${last[3]}`);
    const past = project(v, rel(id)(NOW - 60_000)), next = project(v, rel(id)(NOW + 60_000));
    assert.ok(Math.min(...trail.segs.map((s) => off(s, past.x, past.y))) < CURVE_TOL_PX, `${id}: behind`);
    assert.ok(Math.min(...trail.segs.map((s) => off(s, next.x, next.y))) > 0.5 * Math.hypot(next.x - 720, next.y - 450), `${id}: nothing ahead`);
  }
});

test("a planet's path under the distance slider: on the compressed real path, and moving the slider asks for no new position", () => {
  let s = 1;
  const c = curve("mars", () => s), at = rel("mars");
  c.ready(NOW);
  const before = c.evals;
  s = 0.6; c.replace();
  assert.equal(c.evals, before);
  const here = squeeze(at(NOW), s), v = over(here, 0.02 * AU_M), rec = record();
  c.draw(rec, v, 0, 0, 0, NOW, here);
  const { px, seen } = worst("mars", v, rec.segs, 30 * DAY, (p) => squeeze(p, s));
  assert.ok(seen > 200 && px <= CURVE_TOL_PX, `${seen} seen, ${px.toFixed(2)} px off`);
});

test("a still view works nothing out twice; the clock moves the points along instead of starting over", () => {
  const c = curve("moon"), here = rel("moon")(NOW), v = over(here, 4e6);
  c.ready(NOW); c.draw(record(), v, 0, 0, 0, NOW, here);
  const n = c.evals;
  assert.ok(n < 96 + 80, `${n} positions for a close view`);
  c.ready(NOW); c.draw(record(), v, 0, 0, 0, NOW, here);
  assert.equal(c.evals, n);
  c.ready(NOW + DAY);
  assert.ok(c.evals - n <= 5, `a day later: ${c.evals - n} new`);
});

test("a short budget draws what is there, nearest the body first, and is done a few frames later", () => {
  const c = curve("jupiter"), here = rel("jupiter")(NOW), rec = record();
  assert.equal(c.ready(NOW, 20), false);
  c.draw(rec, over(here, 3e10), 0, 0, 0, NOW, here);
  assert.ok(rec.segs.length > 0);
  let k = 1; while (!c.ready(NOW, 20)) k++;
  assert.ok(k <= 10, `${k}`);
});

test("standing on the line, looking along it: no gap, nothing outside the picture", () => {
  const c = curve("moon"), at = rel("moon"), a = at(NOW - 600_000), b = at(NOW + 600_000), f = norm({ x: b.x - a.x, y: b.y - a.y, z: b.z - a.z });
  const r = norm(cross(f, { x: 0, y: 0, z: 1 })), u = cross(r, f), v: CurveView = { x: a.x + u.x * 2000, y: a.y + u.y * 2000, z: a.z + u.z * 2000, r, u, f, k: 1100, cx: 720, cy: 450, w: 1440, h: 900 };
  const rec = record();
  c.ready(NOW); c.draw(rec, v, 0, 0, 0, NOW, at(NOW));
  assert.ok(rec.segs.every((s) => s.every((q) => Number.isFinite(q) && q > -60 && q < 1500)));
  assert.ok(rec.segs.some((s) => Math.max(s[1], s[3]) > 900), "it comes in from under the eye");
});
