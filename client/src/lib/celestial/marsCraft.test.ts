// npx tsx --test client/src/lib/celestial/marsCraft.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { craftFloorM, craftSizeM, groundOffsetM, liftM, siteCraft } from "./moonCraft.ts";
import { MARS_SET, marsCraftNote } from "./marsCraft.ts";
import { MARS_SITES } from "./marsMissions.ts";
import { MARS_RADIUS_M } from "./marsTiles.ts";
import { selectTiles, type MoonView, type Vec3 } from "./moonGlobeMath.ts";
import { marsSiteCard } from "./spaceCards.ts";

const dir = new URL("../../../public/models/", import.meta.url);
const list = JSON.parse(readFileSync(new URL("MODELS.json", dir), "utf8"));
const rows: { id: string; kind?: string; sizeM: number[]; bytes: number; licence: string }[] = Array.isArray(list) ? list : list.models;

test("every craft on Mars has its model file, at the size the file says", () => {
  for (const [id, [size, height]] of Object.entries(MARS_SET.sizes)) {
    const row = rows.find((r) => r.id === id);
    assert.ok(row, id);
    assert.equal(row.kind, "lander");
    assert.ok(Math.abs(Math.max(...row.sizeM) - size) < 0.02, `${id} ${row.sizeM} vs ${size}`);
    assert.ok(Math.abs(row.sizeM[2] - height) < 0.02, `${id} height`);
    assert.ok(existsSync(new URL(`${id}.vtm`, dir)));
    assert.ok(row.bytes < 550_000, `${id} is ${row.bytes} bytes`);
    assert.ok(/public domain|own work/.test(row.licence));
  }
  for (const c of MARS_SET.spots) assert.ok(MARS_SET.sizes[c.model], c.model);
  for (const f of readdirSync(dir)) if (f.startsWith("mars_")) assert.ok(MARS_SET.spots.some((c) => `${c.model}.vtm` === f), `${f} is shipped and stands nowhere`);
});

test("each stands at its site's own published place; what crashed or was never found is not drawn", () => {
  for (const c of MARS_SET.spots) {
    const s = MARS_SITES.find((x) => x.id === c.site)!, o = groundOffsetM(s.lon, s.lat, c.lon, c.lat, MARS_RADIUS_M);
    assert.ok(Math.hypot(o.e, o.n) < 0.01, c.site);
    assert.ok(s.outcome !== "crashed" && s.coord_confidence !== "estimated", c.site);
  }
  for (const id of ["schiaparelli", "mpl", "mars2", "mars3", "mars6"]) assert.equal(siteCraft(id, MARS_SET), undefined);
});

test("the card says whose model it is, what is not known, and what is drawn", () => {
  for (const s of MARS_SITES) {
    const c = siteCraft(s.id, MARS_SET), note = marsCraftNote(s.id);
    assert.equal(note !== null, !!c, s.id);
    if (!c || !note) continue;
    assert.ok(marsSiteCard(s.id)!.body!.includes(note));
    assert.match(note, c.model.startsWith("nasa_") ? /NASA's own/ : /drawn by us/);
    assert.equal(/Which way it faces is not known/.test(note), !c.faceKnown, s.id);
    assert.match(note, /sand and stones are drawn, not photographed/);
    assert.ok(!/[\u2013\u2014]|undefined/.test(note));
  }
  assert.match(marsCraftNote("zhurong")!, /where it landed, because its exact last place is not published/);
  assert.match(marsCraftNote("pathfinder")!, /Sojourner is shown on the lander/);
});

test("the camera comes down to a rover only beside one, with Mars's own distances", () => {
  const c = siteCraft("curiosity", MARS_SET)!, usual = 700, deg = (m: number): number => (m / MARS_RADIUS_M) * (180 / Math.PI);
  assert.ok(craftFloorM(c.lon, c.lat, usual, MARS_SET) < craftSizeM(c, MARS_SET) * 1.3);
  assert.equal(craftFloorM(c.lon, c.lat + deg(usual + 5), usual, MARS_SET), usual);
  assert.ok(craftFloorM(c.lon, c.lat + deg(usual - 20), usual, MARS_SET) < usual);
  assert.equal(craftFloorM(c.lon, c.lat, usual), usual, "the Moon's list knows nothing of it");
  assert.ok(liftM(c.lon, c.lat, MARS_SET) > 0.9);
});

test("the ground under a craft is cut to its finest pieces even when the budget is a phone's", () => {
  // it was cut last, so on a small budget not at all: Spirit stood a metre deep in its slope
  const lon = 175.5 * (Math.PI / 180), lat = -14.6 * (Math.PI / 180), a = 74 * (Math.PI / 180);
  const up = { x: Math.cos(lat) * Math.cos(lon), y: Math.cos(lat) * Math.sin(lon), z: Math.sin(lat) }, n = { x: -Math.sin(lat) * Math.cos(lon), y: -Math.sin(lat) * Math.sin(lon), z: Math.cos(lat) };
  const mix = (p: Vec3, s: number, q: Vec3, t: number): Vec3 => ({ x: p.x * s + q.x * t, y: p.y * s + q.y * t, z: p.z * s + q.z * t });
  for (const [w, h, dpr, maxTiles] of [[390, 844, 3, 210], [1440, 900, 2, 320], [800, 560, 1, 100]]) {
    const v: MoonView = { eye: mix(up, 1 + 3 / MARS_RADIUS_M, up, 0), f: mix(up, -Math.cos(a), n, Math.sin(a)), u: mix(up, Math.sin(a), n, Math.cos(a)), r: { x: -Math.sin(lon), y: Math.cos(lon), z: 0 }, sun: up, k: h * 0.9, cx: w / 2, cy: h / 2, w, h, dpr };
    const tiles = selectTiles(v, { groundTo: 17, groundCut: 2, maxTiles, splitPx: 1.7, body: { radiusM: MARS_RADIUS_M, maxM: 21_300, canSplit: (t) => t.level < 13 }, range: () => [-1200, 1200] });
    const near = tiles.sort((p, q) => p.dist - q.dist)[0];
    assert.equal(near.id.level, 17, `${w} x ${h}`);
    assert.ok(tiles.length < maxTiles * 1.5, `${tiles.length} pieces`);
  }
});
