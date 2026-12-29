// THE CONTINENT-WIDE GRID FILES HOLD WHOLE LINES AT EVERY ZOOM (2026-12-27).
//
// power_us.pmtiles and power_europe.pmtiles were cut with tippecanoe's
// --drop-densest-as-needed: features were thrown away until each tile fitted
// 500 KB, so about two thirds of the >=230 kV length was missing at every zoom
// and the rest drew as loose pieces. This reads the committed files back and
// fails if any part of a big line is not drawn at a zoom level (against the
// file's own deepest zoom), or if a file's zoom range and the client's hand-off table disagree.
import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";
import path from "node:path";
import { ASIA_FAR, GRID_FAMILIES } from "../client/src/lib/gridHandoff.ts";
import { highestOfTag } from "../client/src/lib/lineHierarchy";
import { clipLine, joinLines, maxVolts, tileFeatures, tilesAtMaxZoom } from "../scripts/grid_overview_lines.mjs";
import { oneLinePerCorridor } from "../scripts/grid_overview_trunk.mjs";
import { roughArea } from "../scripts/grid_asia_rough.mjs";
import { Coverage, inRing, lengthKm, missingParts } from "../scripts/grid_overview_fill.mjs";

const TILES = path.join(import.meta.dirname, "..", "client", "public", "tiles");
const committed = Object.values(GRID_FAMILIES).map((f) => f.file as string).filter((f) => f.startsWith("grid_"));

type Pt = [number, number];
/** drawn pieces of one zoom: >=230 kV and 100-230 kV, as projected (0..1) points, each clipped to its own tile */
function pieces(file: string, zoom: number): { hv: Pt[][]; mv: Pt[][] } {
  const out = { hv: [] as Pt[][], mv: [] as Pt[][] };
  for (const t of tilesAtMaxZoom(file, (z: number) => z === zoom) as Iterable<{ z: number; x: number; y: number; bytes: Buffer }>) {
    const n = 2 ** t.z;
    for (const f of tileFeatures(t.bytes) as Iterable<{ type: number; props: { voltage?: unknown }; parts: number[][][]; ext: number }>) {
      const v = f.type === 2 ? maxVolts(f.props.voltage) : -1;
      if (v < 100000) continue;
      for (const part of f.parts) for (const c of clipLine(part, f.ext) as Pt[][]) out[v >= 230000 ? "hv" : "mv"].push(c.map((p) => [(t.x + p[0] / f.ext) / n, (t.y + p[1] / f.ext) / n]));
    }
  }
  return out;
}
/** walk each piece in steps of at most `step` */
function eachPoint(lines: Pt[][], step: number, cb: (x: number, y: number) => void): void {
  for (const l of lines) for (let i = 1; i < l.length; i++) {
    const dx = l[i][0] - l[i - 1][0], dy = l[i][1] - l[i - 1][1], n = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / step));
    for (let k = 0; k < n; k++) cb(l[i - 1][0] + (dx * k) / n, l[i - 1][1] + (dy * k) / n);
  }
}
/** share of `truth` that has a line of `drawn` within about two screen pixels at `zoom` */
function covered(truth: Pt[][], drawn: Pt[][], zoom: number): number {
  const cells = 2 ** zoom * 512, on = new Set<number>(); let all = 0, hit = 0;
  eachPoint(drawn, 0.5 / cells, (x, y) => { const cx = Math.floor(x * cells), cy = Math.floor(y * cells); for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) on.add((cy + j) * cells + cx + i); });
  eachPoint(truth, 1 / cells, (x, y) => { all++; if (on.has(Math.floor(y * cells) * cells + Math.floor(x * cells))) hit++; });
  return hit / all;
}

test("the four rebuilt overviews are the files the map asks for, with the zoom range the hand-off uses", () => {
  assert.deepEqual([...committed].sort(), ["grid_canada.pmtiles", "grid_europe.pmtiles", "grid_southamerica.pmtiles", "grid_us.pmtiles"]);
  for (const f of Object.values(GRID_FAMILIES)) {
    if (!f.file.startsWith("grid_")) continue;
    const fd = fs.openSync(path.join(TILES, f.file), "r"), h = Buffer.alloc(127); fs.readSync(fd, h, 0, 127, 0); fs.closeSync(fd);
    assert.equal(h[101], f.masterMaxzoom, `${f.file} max zoom`);
  }
});

for (const file of committed) {
  test(`${file}: at every zoom, the big lines are drawn end to end`, () => {
    const max = Object.values(GRID_FAMILIES).find((f) => f.file === file)!.masterMaxzoom;
    const full = pieces(path.join(TILES, file), max);
    assert.ok(full.hv.length > 500 && full.mv.length > 500, "the file holds both classes");
    for (const z of [3, 5, 6, 7]) {
      const at = pieces(path.join(TILES, file), z), any = [...at.hv, ...at.mv];
      const hv = covered(full.hv, at.hv, z); // the 2026-07 files: about 0.2 to 0.5
      assert.ok(hv > 0.995, `z${z}: ${(hv * 100).toFixed(1)}% of the >=230 kV network is drawn`);
      // the 100-230 kV class joins at zoom 5; where it runs beside a bigger line, the bigger line stands for it
      if (z >= 5) { const mv = covered(full.mv, any, z); assert.ok(mv > 0.995, `z${z}: ${(mv * 100).toFixed(1)}% of the 100-230 kV network is drawn`); }
    }
  });
}

test("one line per corridor: a parallel circuit is left out, a line with any part of its own stays whole", () => {
  const row = (v: number, coords: Pt[]) => ({ v, coords, raw: "" });
  const long = row(345000, [[-97, 32], [-96, 32]]), twin = row(345000, [[-96.9, 32.0003], [-96.2, 32.0003]]);
  const branch = row(230000, [[-96.5, 32], [-96.5, 32.3]]), under = row(138000, [[-96.8, 32], [-96.4, 32]]), overBig = row(500000, [[-96.8, 32], [-96.4, 32]]);
  assert.deepEqual(oneLinePerCorridor([twin, long]).map((r: object) => r), [long]);
  assert.equal(oneLinePerCorridor([long, branch]).length, 2);
  assert.deepEqual(oneLinePerCorridor([under, long]), [long], "a smaller line under a bigger one");
  assert.ok(oneLinePerCorridor([under, overBig]).includes(overBig), "a big line is never left out for a smaller one");
});

test("joinLines joins ends that are the same point and never bridges a gap", () => {
  assert.deepEqual(joinLines([[[0, 0], [10, 0]], [[20, 0], [11, 0]]]).map((l: number[][]) => [l[0], l[l.length - 1]]), [[[0, 0], [20, 0]]], "one grid unit of rounding");
  assert.equal(joinLines([[[0, 0], [10, 0]], [[14, 0], [20, 0]]]).length, 2, "a real gap stays a gap");
  assert.equal(joinLines([[[0, 0], [10, 0]], [[10, 0], [20, 0]], [[10, 0], [10, 9]]]).length, 2, "a tee keeps its branch");
});

test("a tag listing two circuits is read at the higher one; no number is untagged", () => {
  assert.equal(maxVolts("345000;138000"), 345000);
  assert.equal(maxVolts("138000;345000"), 345000);
  assert.equal(maxVolts("yes"), -1);
  assert.equal(maxVolts(undefined), -1);
});

test("a second source only adds the stretch the region files do not have", () => {
  const cover = new Coverage(150);
  cover.add([[-86, 36], [-85.5, 36]], 161000);
  cover.add([[-86, 35.5], [-85, 35.5]], 69000);
  const line: Pt[] = [[-86, 36.0005], [-85, 36.0005]]; // the same line, 55 m off, twice as long
  const parts = missingParts(line, 161000, cover) as Pt[][];
  assert.equal(parts.length, 1);
  assert.ok(Math.abs(parts[0][0][0] - -85.5) < 0.006 && parts[0].at(-1)![0] === -85, "from where the region's line ends to the end");
  assert.ok(Math.abs(lengthKm(parts[0]) - 45) < 1.5);
  assert.equal(missingParts([[-86, 35.5], [-85, 35.5]], 161000, cover).length, 1, "a smaller line alongside does not stand for a big one");
  assert.equal(missingParts([[-86, 36], [-85.6, 36]], 100000, cover).length, 0, "one of the same class does");
});

test("the US file is built from the states, with the old national file only as a filler", () => {
  const m = JSON.parse(fs.readFileSync(path.join(TILES, "grid_us.meta.json"), "utf8")) as { built_from: string[] };
  assert.equal(m.built_from.filter((f) => /^power_[a-z]{2}\.pmtiles$/.test(f)).length, 51);
  assert.ok(!m.built_from.includes("power_us.pmtiles"), "as a region it draws its lines a second time");
});

test("Tennessee's lost lines are back in the US file and in its own", () => {
  // power_tn.pmtiles was thinned when it was cut. Inside the outline it held 1,650 km of >=230 kV and 5,389 km of 100-230 kV
  const { ring } = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "..", "scripts", "grid_fill_tennessee.json"), "utf8")) as { ring: Pt[] };
  assert.ok(inRing([-86.78, 36.16], ring) && !inRing([-84.39, 33.75], ring), "Nashville is in the outline, Atlanta is not");
  const lngLat = (p: Pt): Pt => [p[0] * 360 - 180, (Math.atan(Math.sinh(Math.PI * (1 - 2 * p[1]))) * 180) / Math.PI];
  for (const file of ["grid_us.pmtiles", "grid_tn.pmtiles"]) {
    const { hv, mv } = pieces(path.join(TILES, file), 9);
    const km = (l: Pt[][]) => l.map((c) => c.map(lngLat)).filter((c) => inRing(c[0], ring)).reduce((s, c) => s + lengthKm(c), 0);
    const got = [km(hv), km(mv)];
    assert.ok(got[0] > 2500 && got[1] > 9500, `${file}: ${got.map(Math.round)} km`);
  }
});

test("Tennessee's street lines wait for zoom 11: nearly every street in Nashville and Memphis has one", () => {
  const file = path.join(TILES, "grid_tn.pmtiles");
  const count = (z: number) => {
    const n = { street: 0, small: 0, areas: 0 };
    for (const t of tilesAtMaxZoom(file, (q: number) => q === z) as Iterable<{ bytes: Buffer }>) for (const f of tileFeatures(t.bytes) as Iterable<{ props: { power?: string; v?: number; voltage?: string } }>) {
      if (f.props.power === "substation" || f.props.power === "plant") n.areas++;
      else if (highestOfTag(f.props.voltage) < 100000 && highestOfTag(f.props.voltage) >= 0) n[f.props.power === "minor_line" ? "street" : "small"]++;
    }
    return n;
  };
  const at = { 9: count(9), 10: count(10), 11: count(11) };
  assert.equal(at[10].street, 0, "a smaller tile where the map doesn't draw them");
  assert.ok(at[10].small > 1000 && at[11].street > 50000, JSON.stringify(at));
  assert.ok(at[9].areas > 100 && at[10].areas > 100, "substations and plants draw from zoom 9");
  const src = fs.readFileSync(path.join(import.meta.dirname, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.match(src, /\["any", \["!=", \["get", "power"\], "minor_line"\], \[">=", \["zoom"\], 11\]\]/);
});

test("Asia's far-out file: big lines whole at zooms 3 and 5, and it stops where the main file is whole", () => {
  const file = path.join(TILES, ASIA_FAR.file), full = pieces(file, 6);
  assert.ok(full.hv.length > 5000 && full.mv.length > 5000, "the file holds both classes");
  for (const z of [3, 5]) {
    const at = pieces(file, z), hv = covered(full.hv, at.hv, z);
    assert.ok(hv > 0.995, `z${z}: ${(hv * 100).toFixed(1)}% of the >=230 kV network is drawn`);
  }
  assert.equal([...tilesAtMaxZoom(file, (z: number) => z > 6)].length, 0);
  assert.equal(ASIA_FAR.maxzoom, 7);
  assert.ok(ASIA_FAR.maxzoom <= GRID_FAMILIES.as.masterMaxzoom, "the main file draws alone above it");
});

test("the simplified backbone (Russia, Iran, the Gulf) is far-out only, marked, and names no voltage", () => {
  const rough = new Map<number, number>();
  for (const t of tilesAtMaxZoom(path.join(TILES, ASIA_FAR.file), () => true) as Iterable<{ z: number; bytes: Buffer }>) for (const f of tileFeatures(t.bytes) as Iterable<{ props: { rough?: number; voltage?: string } }>) {
    if (f.props.rough === undefined) { assert.ok(f.props.voltage, "every other line carries its tag"); continue; }
    assert.equal(f.props.voltage, undefined);
    rough.set(t.z, (rough.get(t.z) ?? 0) + 1);
  }
  assert.ok((rough.get(2) ?? 0) > 300 && (rough.get(3) ?? 0) > 500);
  for (const z of [4, 5, 6]) assert.equal(rough.get(z), undefined);
  const world = JSON.parse(fs.readFileSync(path.join(import.meta.dirname, "..", "datacore", "boundaries", "ne_110m_admin0.json"), "utf8")) as { features: Array<{ properties: { iso3: string } }> };
  const wanted = roughArea(world, (f: { properties: { iso3: string } }) => f.properties.iso3) as (p: Pt) => boolean;
  assert.deepEqual([[37.6, 55.75], [51.4, 35.7], [46.7, 24.7], [30.5, 50.45], [116.4, 39.9]].map((p) => wanted(p as Pt)), [true, true, true, false, false], "Moscow, Tehran, Riyadh; not Kyiv, not Beijing");
});
