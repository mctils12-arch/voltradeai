// Layers panel: a layer keeps its place, on or off, and one button shows only what is on (2026-12-29).
// Run: npx tsx --test client/src/lib/layersOnNow.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { groupRows, layersOnNow, onlyOnNow, panelCountLine } from './layersOnNow.js';

const here = dirname(fileURLToPath(import.meta.url));
type L = { id: string; group: string };
const panel: L[] = [
  { id: 'aircraft', group: 'live' }, { id: 'vessels', group: 'live' },
  { id: 'imagery', group: 'base' }, { id: 'terrain', group: 'base' },
  { id: 'fires', group: 'hazards' },
];

const ids = (l: readonly L[]) => l.map((x) => x.id);

test('a layer keeps its place in its group, on or off; what is on is listed in panel order', () => {
  const on = new Set(['fires', 'aircraft', 'terrain']);
  const isOn = (l: L) => on.has(l.id);
  assert.deepEqual(ids(layersOnNow(panel, isOn)), ['aircraft', 'terrain', 'fires']);
  const base = panel.filter((l) => l.group === 'base');
  assert.deepEqual(ids(groupRows(base, isOn, null)), ['imagery', 'terrain']);
  on.add('imagery'); on.delete('terrain');
  assert.deepEqual(ids(groupRows(base, isOn, null)), ['imagery', 'terrain'], 'a switch moves nothing');
});

test("Show what's on: only what is on, in the same order; a layer switched off meanwhile keeps its row, one switched on joins", () => {
  const on = new Set(['aircraft', 'fires']);
  const isOn = (l: L) => on.has(l.id);
  const only = onlyOnNow(['aircraft', 'fires']);
  const shown = () => ids(groupRows(panel, isOn, only));
  assert.deepEqual(shown(), ['aircraft', 'fires']);
  on.delete('aircraft');
  assert.deepEqual(shown(), ['aircraft', 'fires']);
  on.add('imagery');
  assert.deepEqual(shown(), ['aircraft', 'imagery', 'fires']);
  assert.deepEqual(ids(groupRows(panel, isOn, onlyOnNow(['imagery', 'fires']))), ['imagery', 'fires'], 'pressed again, the one that is off is gone');
  assert.deepEqual(only.closed, {}, 'its groups start open');
});

test('count line', () => {
  assert.equal(panelCountLine(5, 260), '5 on, 255 off');
  assert.equal(panelCountLine(0, 0), '0 on, 0 off');
});

test('datamap: the count line and the bar for what is on sit directly above the groups, and a group lists all of its layers', () => {
  const src = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  const onNow = src.indexOf('{layers.length > 0 && renderOnNow()}');
  const groups = src.indexOf('{PANEL_GROUPS.flatMap((g) => {', onNow);
  assert.ok(onNow > 0 && groups > onNow, 'order: count line + bar, groups');
  // 2026-12-16: the units and time settings left this spot for the Map settings popover (was: On now, units,
  // groups), so NOTHING stands between the bar and the layer groups; the unit switch still exists, in the popover
  assert.equal(src.slice(onNow + '{layers.length > 0 && renderOnNow()}'.length, groups).trim(), '', 'nothing between the bar and the groups');
  const settings = src.slice(src.indexOf('const renderMapSettings = '), src.indexOf('const renderOnNow = '));
  assert.match(settings, /<div className="vt-units-toggle" role="group" aria-label="Unit system">/, 'the unit switch lives in Map settings');
  const grp = src.slice(src.indexOf('const renderPanelGroup = '), src.indexOf('const renderPanelGroup = ') + 2500);
  assert.match(grp, /const rows = groupRows\(members, isLayerOn, onlyOn\);/);
  assert.match(grp, /\{onCount\}\/\{members\.length\} on/, 'the group count still counts the whole group');
  const on = src.slice(src.indexOf('const renderOnNow = '), src.indexOf('const renderAllCamerasRow = '));
  assert.doesNotMatch(on, /renderLayerRow|renderFamilyRow/, 'no row is listed above the groups: a layer stays in its own');
  assert.match(on, /data-vt-only-on aria-pressed=\{!!onlyOn\}/);
  assert.match(on, /data-vt-all-off/);
  assert.match(src, /useEffect\(\(\) => \{ if \(!panelOpen\) setOnlyOn\(null\); \}, \[panelOpen\]\);/, 'a panel opened again lists everything');
  assert.match(on, /panelCountLine\(onNow\.length, total\)/);
});
