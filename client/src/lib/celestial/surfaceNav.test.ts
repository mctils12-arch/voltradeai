import { test } from "node:test";
import assert from "node:assert/strict";
import {
  surfaceCamera, groundUnder, holdGround, holdPoint, dragDegPerPx, dragOverGround, goOver, keepTurn, keepTurnShare,
  leanCeilingDeg, moveTo, tiltWeight, FAR_DRAG_DEG_PER_PX, MAX_TILT_DEG,
  type SurfacePose, type Vec3,
} from "./surfaceNav.ts";
import { camBasis } from "./spaceFrame.ts";

const R = 1_737_400;
const UP: Vec3 = { x: 0, y: 0, z: 1 };
const K = 1200;
const unit = (v: Vec3): Vec3 => { const l = Math.hypot(v.x, v.y, v.z); return { x: v.x / l, y: v.y / l, z: v.z / l }; };
const pose = (o: Partial<SurfacePose> = {}): SurfacePose => ({ n: unit({ x: 0.7, y: -0.5, z: 0.2 }), dist: R + 600_000, tiltDeg: 0, headingDeg: 0, ...o });
const close = (a: Vec3, b: Vec3, e: number, m: string): void => assert.ok(Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) < e, `${m}: ${JSON.stringify([a, b])}`);
const altitude = (p: SurfacePose): number => { const o = surfaceCamera(p, R, UP).off; return Math.hypot(o.x, o.y, o.z) - R; };
/** screen px (from the centre, y up) of a ground point */
const project = (p: SurfacePose, g: Vec3): { x: number; y: number } => {
  const { off, basis: b } = surfaceCamera(p, R, UP);
  const v = { x: g.x * R - off.x, y: g.y * R - off.y, z: g.z * R - off.z };
  const z = v.x * b.f.x + v.y * b.f.y + v.z * b.f.z;
  return { x: (K * (v.x * b.r.x + v.y * b.r.y + v.z * b.r.z)) / z, y: (K * (v.x * b.u.x + v.y * b.u.y + v.z * b.u.z)) / z };
};

test("with no tilt or heading the camera is the space frame's own centred orbit camera", () => {
  const p = pose();
  const { off, basis } = surfaceCamera(p, R, UP);
  const c = camBasis(p.n, UP);
  close(off, { x: p.n.x * p.dist, y: p.n.y * p.dist, z: p.n.z * p.dist }, 1e-3, "position");
  close(basis.f, c.f, 1e-12, "f"); close(basis.r, c.r, 1e-12, "r"); close(basis.u, c.u, 1e-12, "u");
});

test("REGRESSION: zooming in toward an off-centre crater goes down, and the crater stays under the cursor", () => {
  let p = pose({ dist: R + 608_000 });
  const g = groundUnder(p, R, UP, K, 260, -66)!;
  let last = altitude(p);
  for (let i = 0; i < 18; i++) {
    p = holdGround({ ...p, dist: R + (p.dist - R) / 1.18 }, R, UP, K, 260, -66, g);
    assert.ok(altitude(p) < last, `notch ${i} went up`);
    last = altitude(p);
    const s = project(p, g);
    assert.ok(Math.hypot(s.x - 260, s.y + 66) < 0.5, `notch ${i}: the crater slid to ${s.x.toFixed(1)}, ${s.y.toFixed(1)}`);
  }
  assert.ok(last < 35_000, `ended ${Math.round(last)} m up`);
});

test("holding ground works with the camera tilted and turned", () => {
  let p = pose({ dist: R + 90_000, tiltDeg: 60, headingDeg: 130 });
  const g = groundUnder(p, R, UP, K, -200, -120)!;
  for (let i = 0; i < 6; i++) p = holdGround({ ...p, dist: R + (p.dist - R) / 1.18 }, R, UP, K, -200, -120, g);
  const s = project(p, g);
  assert.ok(Math.hypot(s.x + 200, s.y + 120) < 1, `${s.x}, ${s.y}`);
});

test("a drag moves the ground with the finger at every height, whatever the heading", () => {
  for (const altKm of [3, 30, 300]) for (const headingDeg of [0, 70, 200]) for (const z of [0.2, 0.995, -0.9999]) {
    const s0 = Math.sqrt(1 - z * z), p = pose({ n: { x: 0.8 * s0, y: -0.6 * s0, z }, dist: R + altKm * 1000, headingDeg });
    const g = groundUnder(p, R, UP, K, 0, 0)!;
    const t = dragOverGround(40, -25, p, R, K);          // 40 px right, 25 px up (screen y grows downward)
    const s = project(goOver(p, t.right, t.ahead, UP), g);
    assert.ok(Math.hypot(s.x - 40, s.y - 25) < 3, `alt ${altKm} heading ${headingDeg}: finger moved 40, 25 and the ground ${s.x.toFixed(1)}, ${s.y.toFixed(1)}`);
  }
});

test("far out the drag keeps the fixed rate, and the tilt is gone", () => {
  assert.equal(dragDegPerPx(R * 40, R, K), FAR_DRAG_DEG_PER_PX);
  assert.equal(tiltWeight(R * 3, R), 0);
  assert.equal(tiltWeight(R * 1.1, R), 1);
});

test("a cursor off the body leaves the pose alone", () => {
  const p = pose({ dist: R * 6 });
  assert.equal(groundUnder(p, R, UP, K, 900, 0), null);
  assert.equal(holdGround(p, R, UP, K, 900, 0, p.n), p);
});

/** how far the ground at `g` turns on the screen between two poses, degrees. */
const spin = (a: SurfacePose, b: SurfacePose, g: Vec3): number => {
  const e = unit({ x: g.y + 1e-3, y: -g.x, z: 0 }), h = unit({ x: g.x + e.x * 1e-4, y: g.y + e.y * 1e-4, z: g.z + e.z * 1e-4 });
  const way = (p: SurfacePose): number => { const p0 = project(p, g), p1 = project(p, h); return Math.atan2(p1.y - p0.y, p1.x - p0.x); };
  return Math.abs(((((way(b) - way(a)) * 180) / Math.PI + 540) % 360) - 180);
};
const at = (lat: number, lon: number): Vec3 => { const a = (lat * Math.PI) / 180, o = (lon * Math.PI) / 180; return { x: Math.cos(a) * Math.cos(o), y: Math.cos(a) * Math.sin(o), z: Math.sin(a) }; };

test("OWNER 2026-12-29 (the weird turny thing): zooming in across a pole does not spin the ground", () => {
  for (const pole of [1, -1]) for (const [dx, dy] of [[60, 200], [-150, 180], [40, -210]]) {
    let p = pose({ n: at(86 * pole, 40), dist: R * 2.2 });
    const g = groundUnder(p, R, UP, K, dx, dy)!;
    const start = p;
    for (let i = 0; i < 90; i++) {
      const next = holdGround({ ...p, dist: R + (p.dist - R) * 0.955 }, R, UP, K, dx, dy, g);
      assert.ok(spin(p, next, g) < 1.5, `one frame turned the ground ${spin(p, next, g).toFixed(1)} degrees`);
      p = next;
    }
    assert.ok(spin(start, p, g) < 12, `the whole zoom turned it ${spin(start, p, g).toFixed(1)}`);
  }
});

test("away from the poles north stays up, and a drag straight over a pole does not flip the view", () => {
  const p = pose({ n: at(10, 0) });
  assert.equal(moveTo(p, at(25, 20), UP).headingDeg, 0);
  assert.equal(keepTurnShare(at(80, 5), UP), 1);
  assert.equal(keepTurn(at(10, 0), at(25, 20), 30, UP, 0), 30);
  let q = pose({ n: at(88, 0), dist: R + 50_000 }), last = q;
  for (let i = 0; i < 8; i++) { last = q; q = goOver(q, 0, 0.5, UP); assert.ok(spin(last, q, q.n) < 0.5); }
  assert.ok(Math.asin(q.n.z) < (88.5 * Math.PI) / 180 && q.n.x < 0, "it went over and down the other side");
  assert.ok(Math.abs(Math.abs(q.headingDeg) - 180) < 1, `${q.headingDeg}`);
});

test("the lean's ceiling comes down with height and never gives back what it took", () => {
  assert.equal(leanCeilingDeg(R * 1.1, R), MAX_TILT_DEG);
  assert.equal(leanCeilingDeg(R * 3, R), 0);
  for (let d = 1.05, was = 90; d < 3; d += 0.05) { const c = leanCeilingDeg(R * d, R); assert.ok(c <= was); was = c; }
});

test("a cursor at the edge of the disc is pulled in: the globe rolls less than 9 degrees a notch", () => {
  let p = pose({ dist: R * 4.5 });
  const disc = K / Math.sqrt(4.5 ** 2 - 1);
  const h = holdPoint(p.dist, R, K, disc * 0.97, 0);
  assert.ok(Math.abs(h.dx - disc * 0.75) < 1e-6);
  assert.deepEqual(holdPoint(p.dist, R, K, 30, -20), { dx: 30, dy: -20 });
  const g = groundUnder(p, R, UP, K, h.dx, h.dy)!, n0 = p.n;
  p = holdGround({ ...p, dist: R + (p.dist - R) / 1.18 }, R, UP, K, h.dx, h.dy, g);
  assert.ok((Math.acos(p.n.x * n0.x + p.n.y * n0.y + p.n.z * n0.z) * 180) / Math.PI < 9);
});
