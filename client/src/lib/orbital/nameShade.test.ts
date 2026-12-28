// Run: npx tsx --test client/src/lib/orbital/nameShade.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { NameShade, SHADE_ID, SHADE_LAYER } from "./nameShade.js";

function fakeMap() {
  const layers = ["places-water", "places-city"], sources = new Map<string, { data: { features: { geometry: { coordinates: number[] }; properties: { size: number } }[] }; moves: number }>(), images = new Set<string>();
  return { layers, sources, images, style: {}, transform: { centerPoint: { x: 850, y: 480 } },
    addSource: (id: string) => { sources.set(id, { data: { features: [] }, moves: 0 }); },
    getSource: (id: string) => { const s = sources.get(id); return s && { setData: (d: never) => { s.data = d; s.moves++; } }; },
    addLayer: (l: { id: string }) => { layers.push(l.id); }, getLayer: (id: string) => layers.includes(id) || undefined, getLayersOrder: () => layers,
    moveLayer: (id: string) => { layers.splice(layers.indexOf(id), 1); layers.push(id); }, removeLayer: (id: string) => { layers.splice(layers.indexOf(id), 1); }, removeSource: (id: string) => { sources.delete(id); },
    addImage: (id: string) => { images.add(id); }, hasImage: (id: string) => images.has(id), removeImage: (id: string) => { images.delete(id); },
    unproject: (p: { x: number; y: number }) => ({ lng: -p.x / 10, lat: p.y / 10 }) };
}

test("the marker takes part in the map's own rule for names, unseen", () => {
  assert.equal(SHADE_LAYER.layout?.["icon-allow-overlap"], true, "always there");
  assert.equal(SHADE_LAYER.layout?.["icon-ignore-placement"], false, "names keep clear of it");
  assert.equal(SHADE_LAYER.paint?.["icon-opacity"], 0);
});

test("it stands behind the locked satellite, as large as it is drawn, a few times a second", () => {
  const map = fakeMap(), shade = new NameShade(map as never);
  shade.show(null, 0);
  assert.equal(map.sources.size, 0, "off costs nothing");
  for (let t = 0; t < 1000; t += 16) shade.show(100, t);
  const s = map.sources.get(SHADE_ID)!;
  assert.deepEqual(s.data.features[0].geometry.coordinates, [-85, 48]);
  assert.equal(s.data.features[0].properties.size * 64, 160);
  assert.ok(s.moves >= 3 && s.moves <= 5, `${s.moves} moves in a second`);
});

test("names switched on later still make way, and letting go brings them back at once", () => {
  const map = fakeMap(), shade = new NameShade(map as never);
  shade.show(100, 0);
  map.layers.push("places-admin");
  shade.show(100, 300);
  assert.equal(map.layers.at(-1), SHADE_ID);
  shade.show(null, 310);
  assert.equal(map.sources.get(SHADE_ID)!.data.features.length, 0);
  const moves = map.sources.get(SHADE_ID)!.moves;
  shade.show(null, 900);
  assert.equal(map.sources.get(SHADE_ID)!.moves, moves, "and then it rests");
  shade.dispose();
  assert.deepEqual([map.layers, map.sources.size, map.images.size], [["places-water", "places-city", "places-admin"], 0, 0]);
});
