// Region picker (Mike, 2026-12-15). Run: npx tsx --test client/src/lib/regionPicker.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  regionFamilies, familySpecOfGroup, familyTree, regionIds, toggleNode, nodeState, invertNodes, setNodes,
  searchRegions, regionsInView, viewLonRanges, collapseFamilies, isFamilyEntry, familyMasterNext,
  familyStatusLine, parsePickerPrefs, clampPicker, decodeShape, shapeBoxes, onIds,
  memberIds, membersOn, familyStatus, familyIndex, inScope, wholeOver, searchMembers,
  type ShapeAsset, type FamilyLayer,
} from './regionPicker.js';

import { GRID_MASTER_IDS } from './gridMaster.js';
import { findLayers } from './layerFind.js';

const here = dirname(fileURLToPath(import.meta.url));
const registry: FamilyLayer[] = JSON.parse(readFileSync(join(here, '..', '..', '..', 'datacore', 'layers.json'), 'utf8')).layers;
const shapes: ShapeAsset = JSON.parse(readFileSync(join(here, 'regionShapes.json'), 'utf8'));
const fams = regionFamilies(registry);
const grid = fams.find((f) => f.spec.id === 'powergrid')!;

test('the family is found from the registry groups, every region-split group in it', () => {
  assert.ok(grid, 'power grid family found');
  const regGroups = [...new Set(registry.filter((l) => familySpecOfGroup(l.group)).map((l) => l.group))];
  assert.deepEqual([...grid.groups].sort(), regGroups.sort(), 'every grid* group in the registry joins the family');
  const live = registry.filter((l) => familySpecOfGroup(l.group) && l.status === 'live');
  assert.equal(grid.regions.length, live.length, 'every live per-region layer is a region (none dropped by the id parser)');
  // the whole pictures and HIFLD are not regions: they are the family's other choices
  for (const id of ['powergrid', 'powergrid_canada', 'powergrid_europe', 'powergrid_hifld']) {
    assert.ok(!grid.regions.some((r) => r.id === id), `${id} is not a region`);
  }
});

test('a new continent group joins automatically (data-driven, no code change)', () => {
  const extra = [
    ...registry,
    { id: 'powergrid_af_ng', name: 'Grid — Nigeria', group: 'grid_af', status: 'live' },
    { id: 'powergrid_af_za', name: 'Grid — South Africa', group: 'grid_af', status: 'live' },
    { id: 'powergrid_oc_au', name: 'Grid — Australia', group: 'grid_oc', status: 'live' },
    { id: 'powergrid_oc_nz', name: 'Grid — New Zealand', group: 'grid_oc', status: 'planned' },
  ];
  const g = regionFamilies(extra).find((f) => f.spec.id === 'powergrid')!;
  assert.ok(g.groups.includes('grid_af') && g.groups.includes('grid_oc'));
  const tree = familyTree(g);
  const af = tree.find((c) => c.id === 'af')!;
  assert.equal(af.label, 'Africa');
  assert.deepEqual(af.countries.map((c) => c.name), ['Nigeria', 'South Africa']);
  assert.ok(!g.regions.some((r) => r.id === 'powergrid_oc_nz'), 'a planned layer is not offered');
  // and the new countries have shapes from the asset with no table edit
  assert.ok(decodeShape(shapes, 'ng') && decodeShape(shapes, 'za') && decodeShape(shapes, 'au'));
  assert.equal(familySpecOfGroup('grid_generation'), null, 'a group that only starts with the stem word is not the family');
});

test('ids map to the right place: US state, Canadian province, country, composite', () => {
  const by = (id: string) => grid.regions.find((r) => r.id === id)!;
  assert.deepEqual([by('powergrid_nc').continent, by('powergrid_nc').country, by('powergrid_nc').level, by('powergrid_nc').name],
    ['na', 'us', 'subdivision', 'North Carolina']);
  assert.deepEqual(by('powergrid_nc').shapeKeys, ['us-nc']);
  assert.deepEqual([by('powergrid_ca_ab').country, by('powergrid_ca_ab').shapeKeys[0]], ['ca', 'ca-ab']);
  assert.deepEqual([by('powergrid_eu_de').continent, by('powergrid_eu_de').level], ['eu', 'country']);
  assert.ok(by('powergrid_as_gcc').shapeKeys.length > 1, 'Gulf States region covers several countries');
  // every region has something to draw on the mini-map (polygon or dot)
  for (const r of grid.regions) {
    assert.ok(r.shapeKeys.some((k) => decodeShape(shapes, k)), `${r.id} (${r.name}) has no mini-map shape`);
  }
});

test('tree: continent → country → state; US and Canada carry their subdivisions', () => {
  const tree = familyTree(grid);
  assert.equal(tree[0].id, 'na');
  const na = tree[0];
  const us = na.countries.find((c) => c.code === 'us')!;
  assert.equal(us.name, 'United States');
  assert.equal(us.regions.length, registry.filter((l) => l.group === 'grid' && l.status === 'live').length);
  assert.equal(us.leaf, null);
  assert.equal(regionIds(tree.find((c) => c.id === 'eu')!).length, registry.filter((l) => l.group === 'grid_eu' && l.status === 'live').length);
});

test('tap toggles map to the right layer ids; continent toggle; invert; all off', () => {
  const tree = familyTree(grid);
  let en: Record<string, boolean> = { aircraft: true };
  en = toggleNode(en, ['powergrid_nc']);
  en = toggleNode(en, ['powergrid_sc']);
  assert.deepEqual(onIds(en, grid).sort(), ['powergrid_nc', 'powergrid_sc']);
  en = toggleNode(en, ['powergrid_nc']);
  assert.deepEqual(onIds(en, grid), ['powergrid_sc'], 'second tap turns it off');
  const eu = regionIds(tree.find((c) => c.id === 'eu')!);
  en = toggleNode(en, eu);
  assert.equal(nodeState(en, eu), 'all', 'continent tap turns every country in it on');
  en = toggleNode(en, eu);
  assert.equal(nodeState(en, eu), 'none', 'second continent tap turns them off');
  en = toggleNode(en, ['powergrid_eu_de']);
  assert.equal(nodeState(en, eu), 'some');
  en = toggleNode(en, eu);
  assert.equal(nodeState(en, eu), 'all', 'a partly-on continent completes to all');
  const all = grid.regions.map((r) => r.id);
  const inv = invertNodes(en, all);
  assert.equal(onIds(inv, grid).length, all.length - onIds(en, grid).length);
  const off = setNodes(inv, all, false);
  assert.equal(onIds(off, grid).length, 0);
  assert.equal(off.aircraft, true, 'other layers untouched');
});

test('view-based selection: the regions intersecting the main map view', () => {
  // the Carolinas and around
  const v = { west: -84, south: 33, east: -76, north: 36.5 };
  const ids = regionsInView(grid, shapes, v);
  assert.ok(ids.includes('powergrid_nc') && ids.includes('powergrid_sc'), JSON.stringify(ids));
  assert.ok(!ids.includes('powergrid_tx') && !ids.includes('powergrid_eu_de'));
  assert.ok(!ids.includes('powergrid_ak'), 'Alaska (crosses the antimeridian) does not match every view');
  // a view across the antimeridian
  const pac = { west: 170, south: 50, east: 200, north: 72 };
  assert.deepEqual(viewLonRanges(pac), [[170, 180], [-180, -160]]);
  assert.ok(regionsInView(grid, shapes, pac).includes('powergrid_ak'));
  // a world view is every region that has a shape
  assert.equal(regionsInView(grid, shapes, { west: -540, south: -90, east: 540, north: 90 }).length, grid.regions.length);
  assert.ok(shapeBoxes(shapes, ['us-ak']).length > 1, 'one box per ring');
});

test('search: "North Car" finds North Carolina first', () => {
  const r = searchRegions(grid, 'North Car');
  assert.equal(r[0].id, 'powergrid_nc');
  assert.ok(searchRegions(grid, 'ger').some((x) => x.id === 'powergrid_eu_de'));
  assert.deepEqual(searchRegions(grid, '   '), []);
  assert.ok(searchRegions(grid, 'canada').some((x) => x.id === 'powergrid_ca_ab'), 'country name finds its provinces');
});

test('panel: a family collapses to ONE entry at its first member', () => {
  const ordered = [{ id: 'aircraft' }, ...grid.regions.map((r) => ({ id: r.id })), { id: 'fires' }];
  const c = collapseFamilies(ordered, fams);
  assert.equal(c.length, 3);
  assert.ok(isFamilyEntry(c[1]));
  assert.deepEqual([(c[0] as { id: string }).id, (c[2] as { id: string }).id], ['aircraft', 'fires']);
});

test('master switch: off remembers, on restores, nothing remembered turns on the light picture', () => {
  let en: Record<string, boolean> = { powergrid_nc: true, powergrid_sc: true };
  const a = familyMasterNext(en, grid, undefined);
  assert.equal(onIds(a.enabled, grid).length, 0);
  assert.deepEqual(a.remember!.sort(), ['powergrid_nc', 'powergrid_sc']);
  const b = familyMasterNext(a.enabled, grid, a.remember);
  assert.deepEqual(onIds(b.enabled, grid).sort(), ['powergrid_nc', 'powergrid_sc']);
  const c = familyMasterNext({}, grid, undefined);
  assert.deepEqual(membersOn(c.enabled, grid).sort(), [...GRID_MASTER_IDS].sort(), 'everything, as the old All power grids switch did');
  assert.equal(familyMasterNext({}, { ...grid, wholes: [] }, undefined).openPicker, true, 'a family with no light picture asks');
  assert.equal(onIds(c.enabled, grid).length, 0, 'never turns all 163 on by surprise');
  const d = familyMasterNext({}, grid, ['powergrid_gone', 'powergrid_tx']);
  assert.deepEqual(onIds(d.enabled, grid), ['powergrid_tx'], 'a remembered id the registry dropped is ignored');
  assert.equal(familyStatusLine(7, 163), '7 of 163 regions on');
  assert.equal(familyStatusLine(0, 163), 'off');
});

const HIFLD = ['powergrid_hifld', 'powergrid_hifld_sub'];
const page = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');

test('one spot: every power grid layer is behind the one row, and nothing else is', () => {
  assert.deepEqual(grid.wholes.map((w) => w.id).sort(), [...GRID_MASTER_IDS].sort(), 'every continent the registry has');
  assert.deepEqual(grid.options.map((o) => o.id), HIFLD);
  const grids = registry.filter((l) => l.id.startsWith('powergrid') && l.id !== 'powergrid_hifld_plants').map((l) => l.id);
  assert.deepEqual(memberIds(grid).sort(), grids.sort());
  const index = familyIndex(fams);
  for (const id of grids) assert.equal(index.get(id), 'powergrid', id);
  for (const id of ['powergrid_hifld_plants', 'powerplants', 'grid_demand', 'grid_generation']) assert.equal(index.get(id), undefined, `${id} keeps its own row`);
  // the panel: one entry for all of them, wherever the registry lists them
  const entries = collapseFamilies(registry, fams);
  assert.equal(entries.filter(isFamilyEntry).length, 1);
  assert.equal(entries.length, registry.length - grids.length + 1);
  assert.doesNotMatch(page, /renderAllGridsRow|powergrid_all|setAllGrids/, 'no second switch');
});

test('the one switch: off clears everything of it and nothing else, and on brings back exactly that', () => {
  const before = { aircraft: true, powergrid: true, powergrid_tx: true, powergrid_eu_de: true, powergrid_hifld: true, powergrid_hifld_plants: true };
  const off = familyMasterNext(before, grid, undefined);
  assert.deepEqual(membersOn(off.enabled, grid), []);
  assert.equal(off.enabled.aircraft, true);
  assert.equal(off.enabled.powergrid_hifld_plants, true, 'power plants are not the grid');
  const on = familyMasterNext(off.enabled, grid, off.remember);
  assert.deepEqual(membersOn(on.enabled, grid).sort(), ['powergrid', 'powergrid_eu_de', 'powergrid_hifld', 'powergrid_tx']);
  assert.equal(before.powergrid, true, 'input never mutated');
  // what a browser saved before the rows were joined still works: a list of regions
  assert.deepEqual(parsePickerPrefs('{"last":{"powergrid":["powergrid_nc"]}}').last?.powergrid, ['powergrid_nc']);
});

test('the row says what is on, in words', () => {
  assert.equal(familyStatus({}, grid), 'off');
  assert.equal(familyStatus({ powergrid_nc: true, powergrid_sc: true }, grid), `2 of ${grid.regions.length} regions on`);
  assert.equal(familyStatus(Object.fromEntries(GRID_MASTER_IDS.map((id) => [id, true])), grid), 'everything, one light picture');
  assert.equal(familyStatus({ powergrid_europe: true, powergrid_nc: true, powergrid_hifld: true }, grid),
    `1 of ${grid.regions.length} regions on · Europe, one light picture · official US lines`);
});

test('the picker offers each level its own light picture, and the official US map only where the US is', () => {
  const ids = (l: Array<{ id: string }>) => l.map((x) => x.id);
  assert.deepEqual(ids(inScope(grid.wholes)).sort(), [...GRID_MASTER_IDS].sort());
  assert.deepEqual(ids(inScope(grid.wholes, 'na')), ['powergrid', 'powergrid_canada']);
  assert.deepEqual(ids(inScope(grid.wholes, 'na', 'us')), ['powergrid']);
  assert.deepEqual(ids(inScope(grid.wholes, 'eu')), ['powergrid_europe']);
  assert.deepEqual(ids(inScope(grid.wholes, 'eu', 'de')), []);
  assert.deepEqual(ids(inScope(grid.options, 'na', 'us')), HIFLD);
  assert.deepEqual(ids(inScope(grid.options, 'eu')), []);
});

test('a place whose own region is off still reads as on while a light picture covers it', () => {
  assert.equal(wholeOver({ powergrid_europe: true }, grid, 'eu', 'de'), true);
  assert.equal(wholeOver({ powergrid_europe: true }, grid, 'as', 'jp'), false);
  assert.equal(wholeOver({ powergrid: true }, grid, 'na', 'us'), true);
  assert.equal(wholeOver({ powergrid: true }, grid, 'na', 'ca'), false);
  assert.equal(wholeOver({ powergrid: true }, grid, 'na'), false, 'all of North America needs both');
  assert.equal(wholeOver({}, grid, 'af'), false, 'a continent with no picture is never covered');
});

test('nothing is lost to a search: power, grid, transmission, substations and HIFLD find the row and the choice', () => {
  assert.deepEqual(searchMembers(grid, 'transm').options.map((o) => o.id), HIFLD);
  assert.deepEqual(searchMembers(grid, 'substations').options.map((o) => o.id), ['powergrid_hifld_sub']);
  assert.deepEqual(searchMembers(grid, 'hifld').options.map((o) => o.id), HIFLD);
  assert.deepEqual(searchMembers(grid, 'all of eu').wholes.map((w) => w.id), ['powergrid_europe']);
  assert.deepEqual(searchMembers(grid, ' '), { wholes: [], options: [] });
  const also = page.match(/also: \[([^\n]*?)\],/)?.[1] ?? '';
  for (const part of ['regions', 'wholes', 'options']) assert.ok(also.includes(`l.family.${part}`), part);
  const row = { id: 'family_powergrid', name: grid.spec.label, group: '', also: [...grid.regions.map((r) => r.name), ...grid.wholes.map((w) => w.name), ...grid.options.map((o) => `${o.name} ${o.also}`)] };
  for (const q of ['power', 'grid', 'transmission', 'substation', 'hifld', 'texas', 'europe']) assert.equal(findLayers([row], q).length, 1, q);
});

test('persistence: picker prefs parse tolerantly', () => {
  assert.deepEqual(parsePickerPrefs(null), {});
  assert.deepEqual(parsePickerPrefs('nope'), {});
  const p = parsePickerPrefs(JSON.stringify({ last: { powergrid: ['powergrid_nc', 'BAD ID', 3] }, size: { w: 500, h: 400 } }));
  assert.deepEqual(p, { last: { powergrid: ['powergrid_nc'] }, size: { w: 500, h: 400 } });
});

test('the picker stays on-screen at 390 / 412 / 768 / 1440', () => {
  for (const [cw, ch] of [[390, 780], [412, 860], [768, 1000], [1440, 860]]) {
    for (const r of [{ left: -500, top: -500, w: 2000, h: 2000 }, { left: cw, top: ch, w: 560, h: 520 }, { left: 10, top: 10, w: 10, h: 10 }]) {
      const c = clampPicker(r, cw, ch);
      assert.ok(c.left >= 0 && c.top >= 0 && c.left + c.w <= cw && c.top + c.h <= ch, `${cw}x${ch} ${JSON.stringify(r)} -> ${JSON.stringify(c)}`);
    }
  }
});

test('the picker is placed again when the map\'s buttons have finished sliding, however late a busy page starts them', () => {
  const box = readFileSync(join(here, '..', 'components', 'RegionPicker.tsx'), 'utf8'), css = readFileSync(join(here, '..', 'index.css'), 'utf8');
  assert.match(css, /\.vt-nav-cluster \{[^}]*transition: right 0\.2s ease;/, 'the slide it waits for');
  assert.match(box, /e\.propertyName === "right" && \(e\.target as Element\)\.matches\("\.vt-nav-cluster"\)\) again\(\);/);
  assert.match(box, /const again = \(\) => \{ if \(!moved\.current\) place\(true\); \};/, 'never one the person has moved');
  assert.match(box, /page\?\.addEventListener\("transitionend", onSlid\);[\s\S]*page\?\.removeEventListener\("transitionend", onSlid\);/);
});
