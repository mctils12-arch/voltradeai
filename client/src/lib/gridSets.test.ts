// The power grid's region files in a few sets (client/src/lib/gridSets.ts). Run:
//   npx tsx --test client/src/lib/gridSets.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { VectorTile } from "@mapbox/vector-tile";
import Pbf from "pbf";
import { asText, gridFiles } from "../../../scripts/grid_files.mjs";
import { filesAt, gridProtocol, gridSetIds, gridSets, joinTiles, tileBox } from "./gridSets";
import { regionFamily } from "./gridHandoff";
import { isGridArea } from "./gridAreas";
import { lineSpecFor, POWER_LINE_STYLE } from "./lineHierarchy";

const page = readFileSync("client/src/pages/datamap.tsx", "utf8");
const filesOf = (name: string): string[] => {
  const m = new RegExp(`const ${name}\\b[^=]*=\\s*\\[(.*?)\\n\\]`, "s").exec(page);
  assert.ok(m, name);
  return Array.from(m[1].matchAll(/file:\s*"(power_[a-z0-9_]+\.pmtiles)"/g), (x) => x[1]);
};
const FAMILIES = { us: filesOf("POWER_STATES"), ca: filesOf("CANADA_PROVINCES"), sa: filesOf("SA_COUNTRIES"), eu: filesOf("EU_COUNTRIES"), as: filesOf("AS_COUNTRIES") } as const;

// a tile as tippecanoe writes it
type F = { id?: number; type: 1 | 2 | 3; at: [number, number][]; tags: Record<string, string | number | boolean> };
function tile(name: string, features: F[], extent = 4096): Uint8Array {
  const keys: string[] = [], vals: (string | number | boolean)[] = [];
  const idx = <T,>(l: T[], v: T) => { const i = l.indexOf(v); return i >= 0 ? i : l.push(v) - 1; };
  const out = new Pbf();
  out.writeMessage(3, (_: unknown, p: Pbf) => {
    p.writeVarintField(15, 2); p.writeStringField(1, name);
    for (const f of features) p.writeMessage(2, (_f: unknown, q: Pbf) => {
      if (f.id !== undefined) q.writeVarintField(1, f.id);
      q.writePackedVarint(2, Object.entries(f.tags).flatMap(([k, v]) => [idx(keys, k), idx(vals, v)]));
      q.writeVarintField(3, f.type);
      const g: number[] = []; let x = 0, y = 0;
      f.at.forEach(([a, b], i) => { if (i === 0) g.push(9); else if (i === 1) g.push(((f.at.length - 1) << 3) | 2); const z = (n: number) => (n << 1) ^ (n >> 31); g.push(z(a - x), z(b - y)); x = a; y = b; });
      q.writePackedVarint(4, g);
    }, null);
    for (const k of keys) p.writeStringField(3, k);
    for (const v of vals) p.writeMessage(4, (_v: unknown, q: Pbf) => { if (typeof v === "string") q.writeStringField(1, v); else if (typeof v === "boolean") q.writeBooleanField(7, v); else if (Number.isInteger(v) && v >= 0) q.writeVarintField(5, v); else q.writeDoubleField(3, v); }, null);
    p.writeVarintField(5, extent);
  }, null);
  return out.finish();
}
const read = (t: Uint8Array) => {
  const v = new VectorTile(new Pbf(t));
  return Object.fromEntries(Object.entries(v.layers).map(([k, l]) => [k, Array.from({ length: l.length }, (_, i) => { const f = l.feature(i); return { id: f.id, type: f.type, tags: { ...f.properties }, at: f.loadGeometry().map((r) => r.map((p) => [p.x, p.y])) }; })]));
};

test("the table of files is the one the data was published with", () => {
  assert.equal(readFileSync("client/src/lib/gridFiles.json", "utf8"), asText(gridFiles(JSON.parse(readFileSync("datacore/dataset_manifests.json", "utf8")))),
    "run: node scripts/grid_files.mjs");
});

test("every region file is in exactly one set, with its own last zoom and inside the set's box", () => {
  const t = JSON.parse(readFileSync("client/src/lib/gridFiles.json", "utf8")) as Record<string, number[]>;
  let sources = 0, files = 0;
  for (const [fam, list] of Object.entries(FAMILIES) as [keyof typeof FAMILIES, string[]][]) {
    const { sets, alone } = gridSets(fam, list);
    assert.deepEqual(alone, [], `${fam}: files the table does not know`);
    assert.deepEqual(sets.flatMap((s) => s.files).sort(), [...list].sort());
    for (const s of sets) {
      assert.ok(gridSetIds(fam).includes(s.id));
      for (const f of s.files) {
        const [mz, w, so, e, n] = t[f.slice(6, -8)];
        assert.equal(mz, s.maxzoom, f);
        assert.ok(w >= s.bounds[0] && so >= s.bounds[1] && e <= s.bounds[2] && n <= s.bounds[3], f);
      }
    }
    sources += sets.length; files += list.length;
  }
  assert.ok(files >= 160, `${files} files`);
  assert.ok(sources <= 20, `${files} files still make ${sources} sources`);
});

test("one region switched off: the address changes, the box does not; a file the table does not know is read on its own", () => {
  const all = gridSets("us", FAMILIES.us).sets, less = gridSets("us", FAMILIES.us.filter((f) => f !== "power_nc.pmtiles")).sets;
  assert.notEqual(all[0].tiles, less[0].tiles);
  assert.deepEqual(all[0].bounds, less[0].bounds);
  assert.deepEqual(all[1], less[1]);
  assert.deepEqual(gridSets("us", ["power_zz.pmtiles"]), { sets: [], alone: ["power_zz.pmtiles"] });
});

test("a set's layers are known as power grid by taps, cards and line rules, and it is no region's toggle", () => {
  for (const id of ["powergrid_us_z9", "powergrid_eu_z18"]) {
    assert.ok(isGridArea(`${id}-substation`));
    assert.equal(lineSpecFor(`${id}-hv`), POWER_LINE_STYLE);
    assert.equal(regionFamily(id), null);
  }
});

test("the files asked for a tile are those that reach it", () => {
  const at = (z: number, lng: number, lat: number): [number, number, number] => { const n = 2 ** z, r = (lat * Math.PI) / 180; return [z, Math.floor(((lng + 180) / 360) * n), Math.floor(((1 - Math.asinh(Math.tan(r)) / Math.PI) / 2) * n)]; };
  const us = FAMILIES.us.map((f) => f.slice(6, -8));
  const kansas = filesAt(us, ...at(9, -98.4, 38.5));
  assert.ok(kansas.includes("ks") && kansas.length <= 2, kansas.join()); // the middle of Kansas (Texas reaches far north)
  const charlotte = filesAt(us, ...at(9, -80.94, 35.12));
  assert.ok(charlotte.includes("nc") && charlotte.includes("sc"), charlotte.join());
  assert.ok(charlotte.length <= 5, charlotte.join());
  const [w, s, e, n] = tileBox(...at(9, -80.94, 35.12));
  assert.ok(w < -80.94 && e > -80.94 && s < 35.12 && n > 35.12);
});

const nc = tile("power", [
  { id: 7, type: 2, at: [[10, 20], [300, 40], [310, 4000]], tags: { power: "line", voltage: "230000", operator: "Duke Energy" } },
  { type: 3, at: [[5, 5], [9, 5], [9, 9]], tags: { power: "substation", name: "Älvsjö", "voltage": "100000" } },
]);
const sc = tile("power", [
  { type: 2, at: [[4000, 1], [4090, 77]], tags: { voltage: "230000", power: "line", cables: 3, osm_ok: true, load: -1.5 } },
  { id: 9e12, type: 1, at: [[1, 1]], tags: { power: "tower" } },
]);

test("two tiles in one: every feature with its place, number and words as in its own file, in order", () => {
  const a = read(nc).power, b = read(sc).power, j = read(joinTiles([nc, sc]));
  assert.deepEqual(Object.keys(j), ["power"]);
  assert.deepEqual(j.power, [...a, ...b]);
  assert.equal(j.power[1].tags.name, "Älvsjö");
  assert.equal(j.power[2].tags.load, -1.5);
  assert.deepEqual(read(joinTiles([sc, nc, sc])).power, [...b, ...a, ...b]);
});

test("one tile is handed on as it is, none is an empty one, other layers stay beside", () => {
  assert.equal(joinTiles([nc]), nc);
  assert.equal(joinTiles([]).length, 0);
  assert.deepEqual(Object.keys(read(joinTiles([nc, tile("other", [{ type: 1, at: [[3, 3]], tags: { a: "b" } }])]))).sort(), ["other", "power"]);
  assert.throws(() => joinTiles([nc, tile("power", [{ type: 1, at: [[3, 3]], tags: {} }], 8192)]), /different tile grids/);
});

test("a thousand random tiles", () => {
  let seed = 1; const rnd = (n: number) => { seed = (seed * 16807) % 2147483647; return seed % n; };
  for (let k = 0; k < 1000; k++) {
    const parts = Array.from({ length: 2 + rnd(3) }, () => tile("power", Array.from({ length: rnd(6) }, () => ({
      type: 2 as const, at: Array.from({ length: 2 + rnd(5) }, () => [rnd(9000) - 2000, rnd(9000) - 2000] as [number, number]),
      tags: Object.fromEntries(Array.from({ length: rnd(5) }, () => [`k${rnd(300)}`, rnd(2) ? `v${rnd(300)}` : rnd(1e9)])),
    }))));
    assert.deepEqual(read(joinTiles(parts)).power ?? [], parts.flatMap((p) => read(p).power ?? []));
  }
});

test("the address book asks only the files that reach the tile, and hands on their stop signal", async () => {
  const asked: string[] = [], signal = new AbortController();
  const answer = gridProtocol(async (f, z, x, y, s) => { asked.push(`${f} ${z}/${x}/${y} ${s === signal.signal}`); return f === "power_nc.pmtiles" ? nc : f === "power_sc.pmtiles" ? sc : null; });
  const r = await answer({ url: "vtgrid://powergrid_us_z9/9/140/202?nc.sc.ks.tx" }, signal);
  assert.deepEqual(asked, ["power_nc.pmtiles 9/140/202 true", "power_sc.pmtiles 9/140/202 true"]);
  assert.equal(read(r.data).power.length, 4);
  assert.equal((await answer({ url: "vtgrid://powergrid_us_z9/9/0/0?nc.sc" })).data.length, 0);
  await assert.rejects(answer({ url: "vtgrid://x" }), /not a power grid address/);
});

test("the page draws every continent's regions in sets, and switches ask again", () => {
  for (const [fam, name] of [["us", "POWER_STATES"], ["ca", "CANADA_PROVINCES"], ["sa", "SA_COUNTRIES"], ["eu", "EU_COUNTRIES"], ["as", "AS_COUNTRIES"]])
    assert.ok(page.includes(`regionSets("${fam}", ${name}, (src, file) => addGrid(src, file, { fam: "${fam}", master: false }))`), fam);
  assert.match(page, /addProtocol\(GRID_SCHEME, gridProtocol\(/);
  assert.match(page, /has\.tiles\?\.\[0\] !== file\.tiles\) has\.setTiles\?\.\(\[file\.tiles\]\)/);
});
