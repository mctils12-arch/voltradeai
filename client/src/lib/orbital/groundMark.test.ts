// Run: npx tsx --test client/src/lib/orbital/groundMark.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { DASHES, GROUND_MARK_LAYERS, GroundMark, plumbLine } from "./groundMark.js";
import { buildArcVertices, ARC_VERT_STRIDE, ARC_VERTS_PER_SEG } from "./arcLayer.js";

const ISS = { lonDeg: -80, latDeg: 12, altKm: 420 };

test("the line goes straight up from the ground spot to the satellite", () => {
  const v = buildArcVertices([{ pts: plumbLine(ISS), color: [1, 1, 1, 1] }]);
  assert.equal(v.length / ARC_VERT_STRIDE / ARC_VERTS_PER_SEG, DASHES, "dashes, each on its own");
  let low = Infinity, high = 0;
  for (let i = 0; i < v.length; i += ARC_VERT_STRIDE) {
    assert.ok(v[i] === v[0] && v[i + 1] === v[1], "never leaves the point under it");
    low = Math.min(low, v[i + 2]); high = Math.max(high, v[i + 2]);
  }
  assert.ok(low === 0 && high > 0.9 * 420_000 && high <= 420_000, `${low} to ${high} m`);
});

test("the target faces the reader at every tilt", () => {
  for (const l of GROUND_MARK_LAYERS) {
    assert.equal(l.paint?.["circle-pitch-alignment"], "viewport", l.id);
    assert.equal(l.paint?.["circle-pitch-scale"], "viewport", l.id);
  }
});

test("it is made on first use, stands under the satellites, and leaves nothing behind", () => {
  const layers: string[] = ["orbital_sats"], sources = new Map<string, { data: { features: { geometry: { coordinates: number[] } }[] } | null }>(), registry = new Map<string, unknown>();
  let made = 0;
  const map = {
    style: {}, addSource: (id: string) => { made++; sources.set(id, { data: null }); },
    getSource: (id: string) => { const s = sources.get(id); return s && { setData: (d: never) => { s.data = d; } }; },
    addLayer: (l: { id: string }, before?: string) => { made++; layers.splice(before ? layers.indexOf(before) : layers.length, 0, l.id); },
    getLayer: (id: string) => layers.includes(id) || undefined, removeLayer: (id: string) => { layers.splice(layers.indexOf(id), 1); }, removeSource: (id: string) => { sources.delete(id); },
  };
  const mark = new GroundMark(map as never, "orbital_sats", registry);
  mark.show(null);
  assert.equal(made, 0, "off costs nothing");
  mark.show(ISS); const after = made; mark.show({ ...ISS, lonDeg: -79 });
  assert.equal(made, after, "made once");
  assert.equal(layers.at(-1), "orbital_sats", "the satellite is drawn over its own mark");
  assert.deepEqual(sources.get("sat-nadir")!.data!.features[0].geometry.coordinates, [-79, 12]);
  mark.show(null);
  assert.equal(sources.get("sat-nadir")!.data!.features.length, 0);
  mark.dispose();
  assert.deepEqual([layers, sources.size, registry.size], [["orbital_sats"], 0, 0]);
});
