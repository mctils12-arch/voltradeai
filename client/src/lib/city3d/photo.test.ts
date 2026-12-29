import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { FRAG } from "./buildingShader.ts";
import { buildMesh } from "./meshTile.ts";
import { COL_M, NOT_MAX, photoCams, photoVectors, PLAN_FRAG, waterMesh, PLAN_W, PHOTO_GLSL, LAY_FRAG, ROW_M, SEEN_FRAG, type PhotoCam } from "./photo.ts";
import { PHOTO_WATER } from "./photoWater.ts";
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
  assert.ok(/!low\(i\) \|\| !\(behind\(.*sky\(i, q \+ b\)\)/.test(PLAN_FRAG), "from across the water a wall piece keeps clear of the sky and of roofs in front");
  assert.match(PLAN_FRAG, /bool low\(int i\) \{ return uCamAt\[i\]\.z < WATER \+ uShare\.z; \}[\s\S]*if \(low\(i\) && p\.z < SHORE \+ uShare\.z\) return 0\.0;/, "nor does a photo from the water reach where boats, piers and trees stand"); assert.match(PLAN_FRAG, /c\.x > uMid\[i\]\.w/);
  assert.ok(PHOTO_GLSL.includes("textureLod(uLayMap"), "roofs and streets look their photo up instead of trying every one");
  assert.ok(!/dFd[xy]\(|[^a-zA-Z]texture\(/.test(PHOTO_GLSL), "nothing in here needs neighbouring pixels: inside a branch that makes a driver run both sides");
});

test("lettering is told to the shaders by its heights, and never covers for a missing photo", () => {
  const set = CITY_PHOTO_SETS[0], { not } = photoCams(set, 2048), signs = not.filter((g) => g.sign);
  assert.ok(signs.length > 0 && signs.length === set.gaps.filter((g) => g.sign).length && not.length <= NOT_MAX);
  for (const g of signs) assert.ok(g.photos.length === 0 && g.sign![1] - g.sign![0] > ROW_M);
  assert.ok(PLAN_FRAG.includes("down = under(p)"));
});

test("photos stop at open water: every place beside a river has its outlines, and they turn into triangles of the same area", () => {
  const ring = (r: readonly number[]) => { let a = 0; for (let i = 0; i < r.length; i += 2) { const j = (i + 2) % r.length; a += r[i] * r[j + 1] - r[j] * r[i + 1]; } return Math.abs(a / 2); };
  for (const set of CITY_PHOTO_SETS) {
    const { more } = photoCams(set, 2048); assert.equal(more.water, undefined, "the outlines come in a file of their own, with the photos only"); if (set.id === "midtown") { assert.equal(PHOTO_WATER[set.id], undefined); assert.equal(more.sharp, undefined, "Midtown stays as it was"); continue; }
    if (set.id === "uptown") { assert.equal(PHOTO_WATER[set.id], undefined, "no river or harbor in Uptown Charlotte"); continue; }
    const { at, index } = waterMesh(PHOTO_WATER[set.id]); let tri = 0; for (let i = 0; i < index.length; i += 3) { const [a, b, c] = [0, 1, 2].map((k) => index[i + k] * 3); tri += Math.abs((at[b] - at[a]) * (at[c + 1] - at[a + 1]) - (at[c] - at[a]) * (at[b + 1] - at[a + 1])) / 2; }
    const want = PHOTO_WATER[set.id].reduce((n, [out, ...holes]) => n + ring(out) - holes.reduce((m, h) => m + ring(h), 0), 0);
    assert.ok(want > 5e5 && Math.abs(tri - want) < want * 0.01, `${set.id}: ${Math.round(tri)} of ${Math.round(want)} square metres`);
  }
  const wet = (id: string, x: number, y: number) => { const { at, index } = waterMesh(PHOTO_WATER[id]); for (let i = 0; i < index.length; i += 3) { const s = [0, 1, 2].map((k) => { const a = index[i + k] * 3, b = index[i + ((k + 1) % 3)] * 3; return Math.sign((at[b] - at[a]) * (y - at[a + 1]) - (at[b + 1] - at[a + 1]) * (x - at[a])); }); if (s[0] === s[1] && s[1] === s[2]) return true; } return false; };
  assert.ok(wet("downtown", 0, -1500) && !wet("downtown", 0, 0) && wet("canary", -800, 0) && !wet("canary", 0, 100) && wet("london", 0, -500) && !wet("london", 0, 100), "the harbor, the Thames twice, and the streets beside them");
});

test("a lens never folds back into its own picture, and slanted faces pick their photo pixel by pixel", () => {
  for (const set of CITY_PHOTO_SETS) for (const p of set.photos) { const k = p.cam[7], r2 = (Math.hypot(p.width / 2 + Math.abs(p.cam[8]), p.height / 2 + Math.abs(p.cam[9])) / p.cam[6]) ** 2; assert.ok(k * r2 > -0.2, `${p.id}: its own corner is well short of the fold`); }
  assert.match(LAY_FRAG, /if \(uLens\[i\]\.z \* dot\(q, q\) < FOLD\) return 0\.0;/); assert.match(PHOTO_GLSL, /vec4 photoShape\(/);
  assert.match(FRAG, /else if \(n\.z > 0\.5\) ph = photoAt\(vTrue, px_, py_\); else ph = photoShape\(vTrue, n, px_, py_\);/);
});

test("a wall wears a photo as a whole or not at all: every piece asks the same columns before it looks for its own place", () => {
  const at = (t: string) => { const i = PLAN_FRAG.indexOf(t); assert.ok(i > 0, t); return i; };
  assert.ok(at("floor((float(g) + 0.5) / 9.0 * cols)") < at("if (most <= 0.0 || most < least) continue;") && at("if (most <= 0.0 || most < least) continue;") < at("pick = vec4("), "the wall's answer comes before any piece of it is filled");
  assert.equal(PLAN_FRAG.split("pick = vec4(").length - 1, 2 + 1, "two ways to fill a piece, both after that answer (and the empty start)");
  // a wall of more than 26 rows is looked at only so far down: the part that has to be seen counts from there, or no tower of 200 m would ever pass
  assert.match(PLAN_FRAG, /min\(rows, 26\.0\) \* \(face > 0 \? uShare\.y : uShare\.x\)/);
  for (const set of CITY_PHOTO_SETS) { const { more } = photoCams(set, 2048); assert.ok((more.own ?? 0) <= 0.3 && (more.across ?? 0) <= 0.3, `${set.id}: a wall seen by a third is never refused`); }
});
