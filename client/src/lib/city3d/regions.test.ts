import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { originAt } from "./camera.ts";
import { handheld, memoryFor, vramBudget } from "./cityLayer.ts";
import { cityAt, PLACES, placeAbout, REGIONS, RegionTiles, regionAt, type Region } from "./regions.ts";
import { buildAnyMesh } from "./solidTile.ts";
import type { GridIndex } from "./worldGrid.ts";

const tile = (lng: number, lat: number): [number, number] => { const o = originAt(lng, lat); return [Math.floor(o.x * 2 ** 15), Math.floor(o.y * 2 ** 15)]; };
const R: Region = { id: "zz", base: "/z/", box: [0, 0, 6400, 640], about: "a" };
const json = (o: unknown, status = 200): Response => new Response(JSON.stringify(o), { status });
/** a country of cells in a row, one tile each */
function country(): { asked: string[]; get: typeof fetch } {
  const asked: string[] = [];
  const get = (async (u: string) => {
    asked.push(u);
    if (u.endsWith("index_parts.json")) return json({ z: 9, parts: Object.fromEntries([...Array(40).keys()].map((a) => [`${a}_0`, [`index_${a}_0-x.json`, 1, 1]])) });
    const a = Number(/index_(\d+)_/.exec(u)![1]);
    return json({ tiles: { [`${a * 64}/1`]: { b: [`${a}.bin`, 3, 9] } } });
  }) as unknown as typeof fetch;
  return { asked, get };
}

test("the Netherlands' corners are in its box, Charlotte is not", () => {
  for (const [lng, lat] of [[3.36, 51.37], [7.22, 53.18], [5.92, 50.76], [4.9, 52.37], [5.2, 53.45]]) assert.equal(regionAt(...tile(lng, lat))?.id, "nl", `${lng} ${lat}`);
  assert.equal(regionAt(...tile(-80.84, 35.22)), null);
  assert.ok(REGIONS.every((r) => r.base.startsWith("/") && r.base.endsWith("/")));
});

test("only the pieces around the camera are asked for, and their files carry the country's address", async () => {
  const into: GridIndex["tiles"] = { "9013/1": { b: ["own.bin", 1, 1] } }, c = country(), t = new RegionTiles(into, [R], c.get);
  await t.step(9013, 1, 5, 1); assert.deepEqual(c.asked, [], "outside the box nothing is asked for");
  for (let i = 1; i < 6; i++) await t.step(640 + 2, 1, 5, i); // 5 tiles around 642: cells 9 and 10
  assert.deepEqual(c.asked, ["/z/index_parts.json", "/z/index_9_0-x.json", "/z/index_10_0-x.json"]);
  assert.deepEqual(into["640/1"], { b: ["/z/10.bin", 3, 9] });
  assert.equal(t.here(642, 1), R); assert.equal(t.here(9013, 1), null);
});

test("far pieces are let go of; this site's own tiles never are", async () => {
  const into: GridIndex["tiles"] = { "9013/1": { b: ["own.bin", 1, 1] } }, t = new RegionTiles(into, [R], country().get);
  for (let a = 0; a < 30; a++) for (let i = 0; i < 3; i++) await t.step(a * 64 + 32, 1, 5, a * 10 + i);
  assert.equal(Object.keys(into).length, 9 + 1); assert.ok(into["9013/1"] && into[`${29 * 64}/1`] && !into["0/1"]);
});

test("a country that is not built is quiet and rarely asked about; a real failure is told and tried again", async () => {
  let n = 0, status = 404; const t = new RegionTiles({}, [R], (async () => { n++; return json({}, status); }) as unknown as typeof fetch);
  for (const now of [1, 40_000, 500_000]) await t.step(1, 1, 1, now);
  assert.equal(n, 1); assert.equal(t.here(1, 1), null);
  status = 502; await assert.rejects(t.step(1, 1, 1, 700_000), /502/); await t.step(1, 1, 1, 700_100); assert.equal(n, 2);
  await assert.rejects(t.step(1, 1, 1, 731_000)); assert.equal(n, 3);
  t.dispose(); await t.step(1, 1, 1, 9e9); assert.equal(n, 3);
});

test("the city's graphics memory: a phone gets less than the phone budget of the Rendering Law, a computer the declared one", () => {
  assert.ok(memoryFor(true) <= 256e6 && memoryFor(false) === vramBudget * 1e6 && vramBudget <= 768);
  assert.equal(memoryFor(true, 250e6), memoryFor(true, 0), "photos never raise a phone's share");
  assert.equal(memoryFor(false, 236e6) - memoryFor(false, 0), 236e6, "on a computer the photos leave the buildings their whole share");
});

test("a phone is a phone however wide it says its page is, and a touch laptop is a computer", () => {
  assert.ok(handheld(412, 915, true) && handheld(980, 2100, true) && handheld(412, 915, false));
  assert.ok(!handheld(2560, 1305, false) && !handheld(1280, 720, false));
});

test("a computer stays a computer in a short or narrow window: the map asks for the screen's size, not the window's", () => {
  assert.ok(!handheld(1280, 720, false), "a 1920 x 1080 laptop at 150%, whose window is 551 high");
  assert.ok(!handheld(911, 512, false), "a 1366 x 768 laptop at 150%");
  assert.ok(handheld(360, 780, false) && handheld(480, 1040, false), "phones, whatever their pointer says");
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8"), call = page.match(/phone: handheld\(([^)]*\)?[^)]*)/)![1];
  assert.match(call, /window\.screen\.width, window\.screen\.height/); assert.doesNotMatch(call, /inner(Width|Height)/);
});

test("New York and London: every tile with only open outlines says so in the settings row, and no other tile does", () => {
  const { tiles } = JSON.parse(readFileSync(new URL("../../../public/city3d/index.json", import.meta.url), "utf8")) as GridIndex;
  let open = 0;
  for (const [key, t] of Object.entries(tiles)) {
    const [x, y] = key.split("/").map(Number), only = !!t.o && !t.b && x !== 9013 && !(x > 9013 && x < 9040);
    if (only) { open++; assert.match(placeAbout(x, y), /OpenStreetMap/, key); } else assert.equal(placeAbout(x, y), "", key);
  }
  assert.ok(open > 600, `${open}`);
  assert.match(placeAbout(...tile(-73.9857, 40.7484)), /^New York/); assert.match(placeAbout(...tile(-0.1246, 51.5007)), /^London/); assert.equal(placeAbout(...tile(-80.8431, 35.2271)), "");
  assert.equal(PLACES.length, 2);
});

test("every building tile that ships can be built, with what its own city puts on the roofs", () => {
  const dir = new URL("../../../public/city3d/", import.meta.url), tiles = (JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as { tiles: GridIndex["tiles"] }).tiles, failed: string[] = []; let n = 0;
  for (const [key, t] of Object.entries(tiles)) for (const f of [t.b, t.o, t.s]) {
    if (!f) continue; const [x, y] = key.split("/").map(Number); n++;
    try { buildAnyMesh(new Uint8Array(gunzipSync(readFileSync(new URL(f[0], dir)))).buffer, cityAt(x, y)); } catch (e) { failed.push(`${f[0]}: ${e instanceof Error ? e.message : String(e)}`); }
  }
  assert.ok(n > 900); assert.deepEqual(failed, []);
});
