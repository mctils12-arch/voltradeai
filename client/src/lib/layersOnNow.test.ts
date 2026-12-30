// Layers panel "On now" (Map Master Prompt Part 17, 2026-12-15).
// Run: npx tsx --test client/src/lib/layersOnNow.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { groupRowsOff, layersOnNow, panelCountLine } from './layersOnNow.js';

const here = dirname(fileURLToPath(import.meta.url));
type L = { id: string; group: string };
const panel: L[] = [
  { id: 'aircraft', group: 'live' }, { id: 'vessels', group: 'live' },
  { id: 'imagery', group: 'base' }, { id: 'terrain', group: 'base' },
  { id: 'fires', group: 'hazards' },
];

test('On now lists the active layers in panel order; the groups keep only what is off', () => {
  const on = new Set(['fires', 'aircraft', 'terrain']);
  const isOn = (l: L) => on.has(l.id);
  assert.deepEqual(layersOnNow(panel, isOn).map((l) => l.id), ['aircraft', 'terrain', 'fires']);
  assert.deepEqual(groupRowsOff(panel.filter((l) => l.group === 'base'), isOn).map((l) => l.id), ['imagery']);
  // turning a layer on moves it up; off returns it to its group
  on.add('imagery'); on.delete('aircraft');
  assert.deepEqual(layersOnNow(panel, isOn).map((l) => l.id), ['imagery', 'terrain', 'fires']);
  assert.deepEqual(groupRowsOff(panel.filter((l) => l.group === 'live'), isOn).map((l) => l.id), ['aircraft', 'vessels']);
  // every layer appears exactly once across On now + the groups
  const all = [...layersOnNow(panel, isOn), ...groupRowsOff(panel, isOn)].map((l) => l.id).sort();
  assert.deepEqual(all, panel.map((l) => l.id).sort());
});

test('count line', () => {
  assert.equal(panelCountLine(5, 260), '5 on, 255 off');
  assert.equal(panelCountLine(0, 0), '0 on, 0 off');
});

test('datamap: count line and On now sit directly above the groups, and the groups drop on layers', () => {
  const src = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  const onNow = src.indexOf('{layers.length > 0 && renderOnNow()}');
  const groups = src.indexOf('{PANEL_GROUPS.flatMap((g) => {', onNow);
  assert.ok(onNow > 0 && groups > onNow, 'order: count line + On now, groups');
  // 2026-12-16: the units and time settings left this spot for the Map settings popover (was: On now, units,
  // groups), so NOTHING stands between On now and the layer groups; the unit switch still exists, in the popover
  assert.equal(src.slice(onNow + '{layers.length > 0 && renderOnNow()}'.length, groups).trim(), '', 'nothing between On now and the groups');
  const settings = src.slice(src.indexOf('const renderMapSettings = '), src.indexOf('const renderOnNow = '));
  assert.match(settings, /<div className="vt-units-toggle" role="group" aria-label="Unit system">/, 'the unit switch lives in Map settings');
  const grp = src.slice(src.indexOf('const renderPanelGroup = '), src.indexOf('const renderPanelGroup = ') + 2500);
  assert.match(grp, /const rows = rowStayRef\.current\.groupRows\(members, isLayerOn\);/);
  assert.match(grp, /\{onCount\}\/\{members\.length\} on/, 'the group count still counts the whole group');
  const on = src.slice(src.indexOf('const renderOnNow = '), src.indexOf('const renderPanelGroup = '));
  assert.match(on, /renderLayerRow\(l\)/, 'each On-now row is the same row, toggle included');
  assert.match(on, /panelCountLine\(onNow\.length, total\)/);
});
