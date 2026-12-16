// Water-name labels only where there is water (Map Master Prompt Part 17, 2026-12-15).
// Run: npx tsx --test client/src/lib/placesWater.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SMALL_WATER_MIN_ZOOM, waterLabelFilter, waterLabelShown, type PlacesWaterData } from './placesWater.ts';

const here = dirname(fileURLToPath(import.meta.url));
const FILE = join(here, '..', '..', 'public', 'tiles', 'places_water.json');
const data = (existsSync(FILE) ? JSON.parse(readFileSync(FILE, 'utf8')) : null) as (PlacesWaterData & {
  checked: number; dry: Array<[string, number, number, string, number | null]>;
}) | null;

test('the shipped check: Mike\'s West Virginia/Kentucky names', () => {
  assert.ok(data, 'client/public/tiles/places_water.json is shipped');
  const d = data!;
  // valleys, no mapped water within 150 m, well above sea level: not labeled as water at any zoom
  for (const n of ['Nye Cove', 'Haw Cove']) {
    assert.ok(d.drop_names.US.includes(n), `${n} is dropped`);
    assert.equal(waterLabelShown({ cc: 'US', name: n }, 16, d), false);
  }
  // real water too small to see from afar (a river pool): labeled only from z12, centred on the water
  for (const n of ['Wilson Hole', 'Jakes Hole']) {
    assert.ok(d.small_names.US.includes(n), `${n} waits for zoom ${SMALL_WATER_MIN_ZOOM}`);
    assert.equal(waterLabelShown({ cc: 'US', name: n }, 9, d), false);
    assert.equal(waterLabelShown({ cc: 'US', name: n }, 13, d), true);
  }
  // big water keeps its label everywhere
  for (const n of ['Chesapeake Bay', 'Tampa Bay', 'Sandusky Bay']) assert.equal(waterLabelShown({ cc: 'US', name: n }, 5, d), true, n);
  assert.ok(d.checked > 50_000, 'the whole world was checked');
  const dropped = Object.values(d.drop_names).reduce((a, n) => a + n.length, 0);
  assert.ok(dropped < d.checked * 0.05, `only real misfiles are dropped (${dropped} of ${d.checked})`);
});

test('the filter expression: rank gate first, then not dropped, then small water from z12; no data = as before', () => {
  const gate = ['<=', 1, ['zoom']];
  assert.deepEqual(waterLabelFilter(gate, null), ['all', gate, ['==', ['get', 'kind'], 'water']]);
  const f = waterLabelFilter(gate, { drop_names: { US: ['Nye Cove'] }, small_names: { US: ['Jakes Hole'] } }) as unknown[];
  assert.equal(f.length, 5);
  assert.deepEqual((f[3] as unknown[])[0], '!');
  assert.deepEqual(((f[3] as unknown[])[1] as unknown[])[2], ['US|Nye Cove']);
  assert.deepEqual((f[4] as unknown[])[1], ['>=', ['zoom'], SMALL_WATER_MIN_ZOOM]);
  // empty lists add no clause (match needs at least one label)
  assert.equal((waterLabelFilter(gate, { drop_names: {}, small_names: {} }) as unknown[]).length, 3);
});

test('a name is only listed when every label with it in that country qualifies (no namesake loses its label)', () => {
  const d = { drop_names: { US: ['Blue Hole'] }, small_names: {} };
  assert.equal(waterLabelShown({ cc: 'MX', name: 'Blue Hole' }, 5, d), true, 'another country is untouched');
});

test('wiring: datamap applies the filter, centres water labels, fetches the check once', () => {
  const page = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  const i = page.indexOf('map.addLayer({ id: "places-water"');
  const block = page.slice(i, i + 900);
  assert.match(block, /"text-offset": \[0, 0\]/);
  assert.match(block, /filter: waterLabelFilter\(showByZoom, placesWaterData\)/);
  assert.match(page, /fetch\(tilePath\(PLACES_WATER_FILE\)\)/);
  assert.match(page, /map\.setFilter\("places-water", waterLabelFilter\(showByZoom, d\)/);
});
