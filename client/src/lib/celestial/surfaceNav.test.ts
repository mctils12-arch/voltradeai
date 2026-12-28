import { test } from "node:test";
import assert from "node:assert/strict";
import {
  surfaceCamera, groundUnder, holdGround, dragDegPerPx, dragToTurn, tiltWeight, FAR_DRAG_DEG_PER_PX,
  type SurfacePose, type Vec3,
} from "./surfaceNav.ts";
import { camBasis, rotateAbout } from "./spaceFrame.ts";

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
  for (const altKm of [3, 30, 300]) for (const headingDeg of [0, 70, 200]) {
    const p = pose({ dist: R + altKm * 1000, headingDeg });
    const g = groundUnder(p, R, UP, K, 0, 0)!;
    const t = dragToTurn(40, -25, p, R, K, UP);          // 40 px right, 25 px up (screen y grows downward)
    const right = camBasis(p.n, UP).r;                   // applyOrbit's own order and signs
    const n = rotateAbout(rotateAbout(p.n, UP, t.yaw), right, t.pitch);
    const s = project({ ...p, n }, g);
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
