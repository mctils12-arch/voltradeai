import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { MODEL_M, MOON_CRAFT, craftFloorM, craftNote, craftSizeM, groundOffsetM, liftM, nearestCraft, siteCraft } from "./moonCraft.ts";
import { standOn } from "./moonLanders.ts";
import { LUNAR_SITES } from "./lunarMissions.ts";
import { MOON_RADIUS_M, lonLatToBody, type Vec3 } from "./moonGlobeMath.ts";

const dir = new URL("../../../public/models/", import.meta.url);
const list = JSON.parse(readFileSync(new URL("MODELS.json", dir), "utf8"));
const rows: { id: string; kind?: string; sizeM: number[]; bytes: number; source: string; licence: string }[] = Array.isArray(list) ? list : list.models;
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;

test("every craft on the Moon has its model file, at the size the file says", () => {
  for (const [id, [size, height]] of Object.entries(MODEL_M)) {
    const row = rows.find((r) => r.id === id);
    assert.ok(row, id);
    assert.equal(row.kind, "lander");
    assert.ok(Math.abs(Math.max(...row.sizeM) - size) < 0.02, `${id} ${row.sizeM} vs ${size}`);
    assert.ok(Math.abs(row.sizeM[2] - height) < 0.02, `${id} height`);
    assert.ok(existsSync(new URL(`${id}.vtm`, dir)));
    assert.ok(row.bytes < 300_000, `${id} is ${row.bytes} bytes`);
    assert.ok(/public domain|own work/.test(row.licence));
  }
  for (const c of MOON_CRAFT) assert.ok(MODEL_M[c.model], c.model);
  // and no file is shipped that nothing stands for
  for (const f of readdirSync(dir)) if (f.startsWith("moon_")) assert.ok(MOON_CRAFT.some((c) => `${c.model}.vtm` === f), f);
});

test("each stands at its site's own surveyed place, and nothing that crashed is drawn whole", () => {
  for (const c of MOON_CRAFT) {
    const s = LUNAR_SITES.find((x) => x.id === c.site)!;
    assert.ok(s, c.site);
    assert.ok(!["crash", "failure", "impact"].includes(String(s.outcome)) && s.kind !== "impact", c.site);
    const places = [{ lat: s.lat, lon: s.lon }, ...(s.hardware ?? [])];
    const off = Math.min(...places.map((p) => { const o = groundOffsetM(p.lon, p.lat, c.lon, c.lat); return Math.hypot(o.e, o.n); }));
    assert.ok(off < 5, `${c.site} ${c.model} is ${off.toFixed(1)} m from its published place`);
  }
  for (const id of ["apollo11", "apollo12", "apollo14", "apollo15", "apollo16", "apollo17"]) assert.equal(siteCraft(id)!.model, "nasa_lm");
  assert.equal(MOON_CRAFT.filter((c) => c.model === "moon_lrv").length, 3);
});

test("the camera comes down to a lander only beside one", () => {
  const c = siteCraft("apollo11")!, usual = 700;
  assert.ok(craftFloorM(c.lon, c.lat, usual) < craftSizeM(c) * 1.3);
  assert.equal(craftFloorM(c.lon + 1, c.lat, usual), usual);
  let last = 0;
  for (let i = 0; i <= 40; i++) { const f = craftFloorM(c.lon + i * 0.001, c.lat, usual); assert.ok(f >= last && f - last < 60, "no step on the way out"); last = f; }
  assert.ok(liftM(c.lon, c.lat) > 2 && liftM(c.lon + 0.01, c.lat) === 0);
  assert.equal(nearestCraft(-179.9999, -45.457, 100), null);
});

test("a craft stands upright on level ground, faces where it says, and leans with a slope", () => {
  const c = siteCraft("apollo11")!, up = lonLatToBody(c.lon, c.lat), eye = { x: up.x * 1.001, y: up.y * 1.001, z: up.z * 1.001 };
  const flat = standOn(c, eye, () => -1900);
  assert.ok(dot(flat.up, up) > 1 - 1e-9);
  const west = { x: Math.sin((c.lon * Math.PI) / 180), y: -Math.cos((c.lon * Math.PI) / 180), z: 0 };
  assert.ok(dot(flat.fwd, west) > 0.9999, "the ladder is to the west");
  // right, front, up in that order turn the same way as the model's own axes, or it would be drawn mirrored
  const x = { x: flat.right.y * flat.fwd.z - flat.right.z * flat.fwd.y, y: flat.right.z * flat.fwd.x - flat.right.x * flat.fwd.z, z: flat.right.x * flat.fwd.y - flat.right.y * flat.fwd.x };
  assert.ok(dot(x, flat.up) > 0.9999);
  assert.ok(Math.abs(flat.distM - (0.001 * MOON_RADIUS_M + 1900)) < 0.5);
  const slope = standOn(c, eye, (lon) => ((lon - c.lon) * Math.PI) / 180 * MOON_RADIUS_M * Math.cos((c.lat * Math.PI) / 180) * 0.2);
  assert.ok(Math.abs(Math.acos(dot(slope.up, up)) - Math.atan(0.2)) < 1e-3);
});

test("the card says what is known of the model and what is not", () => {
  assert.match(craftNote("apollo11", false)!, /NASA's own model.*upper half took off/s);
  assert.match(craftNote("change5", false)!, /estimate/);
  assert.match(craftNote("luna9", true)!, /exact spot was never found.*Which way it faces is not known/s);
  for (const s of LUNAR_SITES) assert.equal(craftNote(s.id, false) !== null, !!siteCraft(s.id));
  for (const s of LUNAR_SITES) assert.ok(!/[\u2013\u2014]/.test(craftNote(s.id, true) ?? ""));
});
