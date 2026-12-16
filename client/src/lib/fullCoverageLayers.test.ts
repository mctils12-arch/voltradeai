// Whole-map environmental overlays named at a glance (Map Master Prompt Part 17, 2026-12-15).
// Run: npx tsx --test client/src/lib/fullCoverageLayers.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { FULL_COVERAGE, activeFullCoverage, fullCoverageHeadline } from './fullCoverageLayers.ts';

const here = dirname(fileURLToPath(import.meta.url));

test('the three green suspects are all named, distinctly', () => {
  const names = new Map(FULL_COVERAGE.map((f) => [f.id, f.name]));
  assert.equal(names.get('vegetation'), 'Vegetation (NDVI)');
  assert.equal(names.get('soilmoisture'), 'Soil moisture (SMAP)');
  assert.equal(names.get('biomass'), 'Biomass density (GEDI)');
  assert.equal(new Set(FULL_COVERAGE.map((f) => f.name)).size, FULL_COVERAGE.length, 'no two overlays share a name');
  for (const f of FULL_COVERAGE) assert.ok(f.what.length > 10, `${f.id} says what it is`);
});

test('only the ones that are on, in list order, on the head line', () => {
  const on = activeFullCoverage({ biomass: true, aircraft: true, vegetation: true, soilmoisture: false });
  assert.deepEqual(on.map((f) => f.id), ['vegetation', 'biomass']);
  assert.equal(fullCoverageHeadline(on), 'covering the map: Vegetation (NDVI) +1');
  assert.equal(fullCoverageHeadline(on.slice(1)), 'covering the map: Biomass density (GEDI)');
  assert.equal(fullCoverageHeadline([]), '');
});

test('every full-coverage id is a real layer with a legend chip and a map layer', () => {
  const page = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  for (const f of FULL_COVERAGE) assert.ok(page.includes(`enabled.${f.id}`), `${f.id} is wired in datamap`);
  const reg = JSON.parse(readFileSync(join(here, '..', '..', '..', 'datacore', 'layers.json'), 'utf8')) as { layers: Array<{ id: string }> };
  const ids = new Set(reg.layers.map((l) => l.id));
  for (const f of FULL_COVERAGE) assert.ok(ids.has(f.id), `${f.id} is in the layer registry`);
});

test('wiring: named on the legend head (even collapsed) and first in the body, each with an Off', () => {
  const page = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  const head = page.indexOf('data-testid="legend-fullcov-head"');
  const body = page.indexOf('{legendOpen && (', head);
  assert.ok(head > 0 && body > head, 'the head line sits in the head button, outside the open-only body');
  const sec = page.indexOf('data-testid="legend-fullcov"');
  const env = page.indexOf('<div className="vt-legend-sec-head">Environmental</div>');
  assert.ok(sec > body && sec < env, 'the section comes before every other legend section');
  assert.match(page, /setEnabled\(\(s\) => \(\{ \.\.\.s, \[f\.id\]: false \}\)\)/);
});
