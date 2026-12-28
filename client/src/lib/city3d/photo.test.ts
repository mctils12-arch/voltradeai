import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { buildMesh } from "./meshTile.ts";
import { COL_M, NOT_MAX, photoCams, photoVectors, PLAN_FRAG, PLAN_W, PHOTO_GLSL, LAY_FRAG, ROW_M, SEEN_FRAG, type PhotoCam } from "./photo.ts";
import { CITY_PHOTO_SETS } from "@shared/cityPhotoSets";

const cam = (o: Partial<PhotoCam>): PhotoCam => ({ url: "", width: 4000, height: 3000, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, f: 3000, k: 0, cx: 0, cy: 0, ...o });
const near = (a: { x: number; y: number; z: number }, b: number[]) => assert.ok(Math.hypot(a.x - b[0], a.y - b[1], a.z - b[2]) < 1e-9, `${a.x},${a.y},${a.z} is not ${b}`);

test("photo camera: north is ahead at yaw 0, east at 90, and up stays up", () => {
  const n = photoVectors(cam({})), e = photoVectors(cam({ yaw: 90 })), d = photoVectors(cam({ pitch: -90 + 1e-9 })), r = photoVectors(cam({ roll: 90 }));
  near(n.f, [0, 1, 0]); near(n.r, [1, 0, 0]); near(n.u, [0, 0, 1]);
  near(e.f, [1, 0, 0]); near(e.r, [0, -1, 0]);
  assert.ok(d.f.z < -0.999999);
  near(r.r, [0, 0, 1]); // turned a quarter counter-clockwise, the picture's right side looks up
  assert.deepEqual([n.lens.x, n.lens.y], [1.5, 2]);
});

test("plans: every wall of a real tile has its own place in the picture, as many columns and rows as it needs", () => {
  const dir = new URL("../../../public/city3d/", import.meta.url), index = JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as { tiles: Record<string, { o?: [string] }> };
  const files = Object.values(index.tiles).flatMap((t) => (t.o ? [t.o[0]] : [])).slice(400, 403); assert.ok(files.length === 3 && readdirSync(dir).length > 0);
  for (const f of files) {
    const b = gunzipSync(readFileSync(new URL(f, dir))), m = buildMesh(new Uint8Array(b).buffer, "ny"), used = new Uint8Array(PLAN_W * m.planRows!); let walls = 0;
    for (let i = 0; i < m.high.length; i++) {
      const [x, y, cols, rows] = m.rect!.slice(i * 4, i * 4 + 4); if (!cols || m.plan![i * 2] !== x || m.plan![i * 2 + 1] !== y) continue;
      // the first match is a wall's upper start corner; the corner before it is its upper end, two before the lower start
      walls++; assert.ok(x + cols <= PLAN_W && y + rows <= m.planRows!);
      for (let r = y; r < y + rows; r++) for (let c = x; c < x + cols; c++) { assert.equal(used[r * PLAN_W + c], 0, "two walls share a place"); used[r * PLAN_W + c] = 1; }
      const a = i, e = i - 1, w = Math.hypot(m.position[a * 3] - m.position[e * 3], m.position[a * 3 + 1] - m.position[e * 3 + 1]), h = m.position[a * 3 + 2] - m.position[(i - 3) * 3 + 2];
      assert.equal(rows, Math.ceil(h / ROW_M - 1e-6)); assert.ok(Math.abs(m.mate![i * 4 + 3] * cols - w) < 0.01); assert.ok(m.mate![i * 4 + 3] < COL_M * 1.6);
    }
    assert.ok(walls > 100, `${walls} walls`);
  }
});

test("photo shaders: a photo is only believed where its camera had plain sight", () => {
  for (const s of [PLAN_FRAG, PHOTO_GLSL, LAY_FRAG]) assert.ok(s.includes("uSeen") && s.includes("inSight"));
  assert.ok(SEEN_FRAG.includes("discard"), "what is newer than a photo does not hide what the photo shows");
  assert.ok(/bool whole\([^)]*\) \{ if \(sky\(i, q\)\) return false;/.test(PLAN_FRAG), "open sky above a real roof is never a wall");
  assert.ok(PHOTO_GLSL.includes("textureLod(uLayMap"), "roofs and streets look their photo up instead of trying every one");
  assert.ok(!/dFd[xy]\(|[^a-zA-Z]texture\(/.test(PHOTO_GLSL), "nothing in here needs neighbouring pixels: inside a branch that makes a driver run both sides");
});

test("lettering is told to the shaders by its heights, and never covers for a missing photo", () => {
  const set = CITY_PHOTO_SETS[0], { not } = photoCams(set, 2048), signs = not.filter((g) => g.sign);
  assert.ok(signs.length > 0 && signs.length === set.gaps.filter((g) => g.sign).length && not.length <= NOT_MAX);
  for (const g of signs) assert.ok(g.photos.length === 0 && g.sign![1] - g.sign![0] > ROW_M);
  assert.ok(PLAN_FRAG.includes("down = under(p)"));
});
