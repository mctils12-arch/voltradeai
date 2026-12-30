// Drape-order guard — pins the stack-split prevention rule (probe-proven
// 2026-07-20: a custom layer under a draped layer defeats MapLibre's
// terrain RTT cache; 588ms/frame buried vs 180ms floated, same scene).
// Run: npx tsx --test client/src/lib/drapeOrder.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  buriedCustomIds,
  floatBuriedCustomLayers,
  fullLayerOrder,
  installDrapeOrderGuard,
  drapeStackCount,
  drapeSinkPlan,
  settleAirspace,
  sinkDrapedLayers,
  settleOnDrape,
  DRAPED_TYPES,
  type OrderedLayer,
} from './drapeOrder.js';

const L = (id: string, type: string): OrderedLayer => ({ id, type });

test('buriedCustomIds: flags exactly the customs with a draped layer above', () => {
  // the real-world burial that caused the report: custom between raster and line
  assert.deepEqual(
    buriedCustomIds([L('bg', 'background'), L('imagery', 'raster'), L('aircraft-3d', 'custom'),
      L('aircraft-veclines', 'line'), L('sym', 'symbol')]),
    ['aircraft-3d'],
  );
  // custom above all draped layers (only symbols above it) — nothing to do
  assert.deepEqual(
    buriedCustomIds([L('bg', 'background'), L('imagery', 'raster'), L('veclines', 'line'),
      L('sym', 'symbol'), L('aircraft-3d', 'custom')]),
    [],
  );
  // multiple buried customs report in bottom-to-top order
  assert.deepEqual(
    buriedCustomIds([L('a3d', 'custom'), L('fill', 'fill'), L('track', 'custom'), L('hs', 'hillshade')]),
    ['a3d', 'track'],
  );
  // every draped type triggers; non-draped types (symbol/circle/heatmap/
  // fill-extrusion) never do
  for (const t of DRAPED_TYPES) {
    assert.deepEqual(buriedCustomIds([L('c', 'custom'), L('x', t)]), ['c'], `draped ${t}`);
  }
  for (const t of ['symbol', 'circle', 'heatmap', 'fill-extrusion']) {
    assert.deepEqual(buriedCustomIds([L('c', 'custom'), L('x', t)]), [], `non-draped ${t}`);
  }
  assert.deepEqual(buriedCustomIds([]), []);
});

/** minimal fake MapLibre map: style internals + moveLayer-to-top */
function fakeMap(layers: OrderedLayer[]) {
  const state = {
    order: layers.map((l) => l.id),
    layers: Object.fromEntries(layers.map((l) => [l.id, { ...l }])),
    handlers: {} as Record<string, Array<() => void>>,
    moved: [] as string[],
  };
  const map = {
    style: { get _order() { return state.order; }, _layers: state.layers },
    moveLayer(id: string, beforeId?: string) {
      state.moved.push(id);
      state.order = state.order.filter((x) => x !== id);
      // MapLibre's contract: no beforeId = to the top; else just beneath it
      const at = beforeId == null ? -1 : state.order.indexOf(beforeId);
      if (beforeId != null && at < 0) throw new Error(`no layer ${beforeId}`);
      if (at < 0) state.order.push(id); else state.order.splice(at, 0, id);
      // real maplibre fires styledata on the NEXT update; emulate the echo
      queueMicrotask(() => (state.handlers.styledata ?? []).forEach((f) => f()));
    },
    on(ev: string, fn: () => void) { (state.handlers[ev] ??= []).push(fn); },
    off(ev: string, fn: () => void) {
      state.handlers[ev] = (state.handlers[ev] ?? []).filter((f) => f !== fn);
    },
    emit(ev: string) { (state.handlers[ev] ?? []).forEach((f) => f()); },
  };
  return { map, state };
}

test('floatBuriedCustomLayers: floats buried customs to top, preserves relative order, idempotent', () => {
  const { map, state } = fakeMap([
    L('bg', 'background'), L('a3d', 'custom'), L('veclines', 'line'),
    L('track', 'custom'), L('hs', 'hillshade'), L('sym', 'symbol'),
  ]);
  const n = floatBuriedCustomLayers(map as any);
  assert.equal(n, 2, 'both buried customs moved');
  assert.deepEqual(state.order, ['bg', 'veclines', 'hs', 'sym', 'a3d', 'track'],
    'draped layers now contiguous at the bottom; customs on top in original relative order');
  assert.equal(floatBuriedCustomLayers(map as any), 0, 'second pass is a no-op');
});

test('fullLayerOrder: reads style internals, degrades to empty when absent', () => {
  const { map } = fakeMap([L('bg', 'background'), L('c', 'custom')]);
  assert.deepEqual(fullLayerOrder(map as any), [L('bg', 'background'), L('c', 'custom')]);
  assert.deepEqual(fullLayerOrder({} as any), [], 'no style → empty, no throw');
});

test('installDrapeOrderGuard: fixes current state, reacts to styledata, terminates (no move storm)', async () => {
  const { map, state } = fakeMap([
    L('bg', 'background'), L('imagery', 'raster'), L('a3d', 'custom'), L('veclines', 'line'),
  ]);
  const off = installDrapeOrderGuard(map as any);
  assert.deepEqual(state.order, ['bg', 'imagery', 'veclines', 'a3d'], 'buried state fixed on install');
  const movesAfterInstall = state.moved.length;
  // let the moveLayer-echoed styledata microtasks drain — must not re-move
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(state.moved.length, movesAfterInstall, 'echoed styledata caused no further moves');

  // a later stream buries it again (new draped layer appended on top)
  state.layers['flood'] = { id: 'flood', type: 'fill' };
  state.order.push('flood');
  (map as any).emit('styledata');
  assert.deepEqual(state.order, ['bg', 'imagery', 'veclines', 'flood', 'a3d'], 're-floated above the new fill');

  off();
  state.layers['more'] = { id: 'more', type: 'raster' };
  state.order.push('more');
  (map as any).emit('styledata');
  assert.equal(state.order[state.order.length - 1], 'more', 'uninstalled guard no longer reorders');
});

// ── 2026-12-07: the rule is wider than custom layers ────────────────────
// Owner: "the system is slow in general with many layer on". MapLibre opens
// a new terrain texture stack at ANY non-draped layer, and two stacks
// already defeat the cross-frame cache (each stack frees the texture pool
// and the next one re-stamps the same textures). Production v1.0.1608, 25
// layers, only the order changed: 3 stacks ~1,490 ms/frame with 421 draws
// into terrain textures every frame; 1 stack ~112 ms with 0.

test('drapeStackCount: one stack per run of consecutive draped layers', () => {
  assert.equal(drapeStackCount([]), 0);
  assert.equal(drapeStackCount([L('sym', 'symbol'), L('c', 'custom')]), 0, 'nothing draped');
  assert.equal(drapeStackCount([L('bg', 'background'), L('img', 'raster'), L('ln', 'line'), L('sym', 'symbol')]), 1);
  // every non-draped type splits — not only custom
  for (const t of ['symbol', 'circle', 'heatmap', 'fill-extrusion', 'custom']) {
    assert.equal(drapeStackCount([L('img', 'raster'), L('x', t), L('ln', 'line')]), 2, `${t} between two draped layers splits the stack`);
  }
  // the production order measured on 2026-12-07 (D = draped, s = not):
  // DDDDDDDDDDDDDDsssssssssDDDDsssDDsssssssDDs
  const measured = 'DDDDDDDDDDDDDDsssssssssDDDDsssDDsssssssDDs'.split('').map((c, i) => L(`l${i}`, c === 'D' ? 'line' : 'symbol'));
  assert.equal(drapeStackCount(measured), 4);
});

test('drapeSinkPlan: names every draped layer above a non-draped one, in order, and the anchor', () => {
  assert.equal(drapeSinkPlan([]), null);
  assert.equal(drapeSinkPlan([L('bg', 'background'), L('img', 'raster')]), null, 'all draped');
  assert.equal(drapeSinkPlan([L('sym', 'symbol'), L('pts', 'circle')]), null, 'nothing draped');
  assert.equal(drapeSinkPlan([L('bg', 'background'), L('ln', 'line'), L('sym', 'symbol'), L('c', 'custom')]), null, 'already one run at the bottom');
  // the owner's 12:01 set in miniature: icons mounted first, then a layer with fills and lines
  assert.deepEqual(
    drapeSinkPlan([L('bg', 'background'), L('imagery', 'raster'), L('aircraft-sym', 'symbol'), L('vessels-sym', 'symbol'),
      L('tfr-fill', 'fill'), L('tfr-line', 'line'), L('tfr-sym', 'symbol'), L('grid-hv', 'line')]),
    { ids: ['tfr-fill', 'tfr-line', 'grid-hv'], beforeId: 'aircraft-sym' },
  );
  // a style that starts with a non-draped layer: everything draped sinks beneath it
  assert.deepEqual(drapeSinkPlan([L('sym', 'symbol'), L('bg', 'background'), L('ln', 'line')]), { ids: ['bg', 'ln'], beforeId: 'sym' });
});

test('sinkDrapedLayers: one stack afterwards, order kept on both sides, idempotent, survives a vanished layer', () => {
  const { map, state } = fakeMap([
    L('bg', 'background'), L('imagery', 'raster'), L('aircraft-sym', 'symbol'), L('vessels-sym', 'symbol'),
    L('tfr-fill', 'fill'), L('tfr-line', 'line'), L('tfr-sym', 'symbol'), L('grid-hv', 'line'), L('places', 'circle'),
  ]);
  assert.equal(drapeStackCount(fullLayerOrder(map as any)), 3, 'before: three stacks');
  assert.equal(sinkDrapedLayers(map as any), 3);
  assert.deepEqual(state.order,
    ['bg', 'imagery', 'tfr-fill', 'tfr-line', 'grid-hv', 'aircraft-sym', 'vessels-sym', 'tfr-sym', 'places'],
    'draped run keeps its order (tfr-fill < tfr-line < grid-hv); the rest keeps its order');
  assert.equal(drapeStackCount(fullLayerOrder(map as any)), 1, 'after: one stack');
  assert.equal(sinkDrapedLayers(map as any), 0, 'second pass is a no-op');

  // a layer listed in the order but gone from the style when moved: skipped, the rest still sink
  const gone = fakeMap([L('img', 'raster'), L('sym', 'symbol'), L('a', 'fill'), L('b', 'line')]);
  const realMove = gone.map.moveLayer.bind(gone.map);
  gone.map.moveLayer = (id: string, beforeId?: string) => { if (id === 'a') throw new Error('vanished'); realMove(id, beforeId); };
  assert.equal(sinkDrapedLayers(gone.map as any), 1);
  assert.deepEqual(gone.state.order, ['img', 'b', 'sym', 'a']);
});

test('installDrapeOrderGuard: a draped layer added above icons sinks; customs still float; no move storm', async () => {
  const { map, state } = fakeMap([
    L('bg', 'background'), L('imagery', 'raster'), L('aircraft-sym', 'symbol'), L('a3d', 'custom'),
  ]);
  const off = installDrapeOrderGuard(map as any);
  assert.deepEqual(state.moved, [], 'clean order: install moves nothing');

  // the user switches on a layer with a fill, a line and an icon — appended on top, as datamap does
  for (const l of [L('alerts-fill', 'fill'), L('alerts-line', 'line'), L('alerts-sym', 'symbol')]) {
    state.layers[l.id] = { ...l };
    state.order.push(l.id);
  }
  (map as any).emit('styledata');
  assert.equal(drapeStackCount(fullLayerOrder(map as any)), 1, 'one stack again');
  assert.deepEqual(state.order, ['bg', 'imagery', 'alerts-fill', 'alerts-line', 'aircraft-sym', 'alerts-sym', 'a3d'],
    'pass 1 floated the custom above the new draped layers; pass 2 sank those beneath the first icon layer');
  const moves = state.moved.length;
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(state.moved.length, moves, 'echoed styledata caused no further moves');

  // fifty more layers of every kind, in the worst order: still one stack — the cost of a draped
  // layer at rest does not grow with how many there are
  for (let i = 0; i < 50; i++) {
    const t = ['symbol', 'fill', 'circle', 'line', 'raster'][i % 5];
    state.layers[`x${i}`] = { id: `x${i}`, type: t };
    state.order.push(`x${i}`);
    (map as any).emit('styledata');
  }
  assert.equal(drapeStackCount(fullLayerOrder(map as any)), 1, 'one stack with 57 layers');
  assert.deepEqual(buriedCustomIds(fullLayerOrder(map as any)), [], 'no custom layer under a draped one');
  off();
});

test('settleAirspace: over the ground, the clouds and the city, under craft and names; beside the guard and a cloud that settles too, it comes to rest', async () => {
  const { map, state } = fakeMap([L('bg', 'background'), L('clouds-3d-view', 'custom'), L('names', 'symbol'), L('craft', 'custom')]);
  const ids = ['class-airspace-columns', 'flight-restrictions-columns'];
  for (const id of ids) { state.layers[id] = { ...L(id, 'custom') }; state.order.push(id); }
  const cloud = (): void => { settleOnDrape(map as any, 'clouds-3d-view'); };
  map.on('styledata', cloud);
  for (const id of ids) map.on('styledata', () => { settleAirspace(map as any, id); });
  installDrapeOrderGuard(map as any);
  (map as any).emit('styledata'); await new Promise((r) => setTimeout(r, 5));
  for (const l of [L('borders', 'line'), L('planes', 'symbol'), L('trail', 'custom')]) { state.layers[l.id] = { ...l }; state.order.push(l.id); }
  for (let i = 0; i < 4; i++) { (map as any).emit('styledata'); await new Promise((r) => setTimeout(r, 5)); }
  assert.deepEqual(state.order.slice(0, 3), ['bg', 'borders', 'clouds-3d-view']);
  assert.deepEqual([...state.order.slice(3, 5)].sort(), ids);
  assert.deepEqual([...state.order.slice(5)].sort(), ['craft', 'names', 'planes', 'trail'], 'names, craft and trails on top');
  const moves = state.moved.length;
  (map as any).emit('styledata'); await new Promise((r) => setTimeout(r, 5));
  assert.equal(state.moved.length, moves, 'settled: nothing moves again');
  assert.equal(settleAirspace(map as any, 'gone'), false); assert.equal(settleAirspace({} as any, ids[0]), false);
});

test('settleOnDrape: a cloud stays over the ground and under craft and names, with the guard, whichever hears first', async () => {
  for (const first of ['guard', 'cloud']) {
    const { map, state } = fakeMap([L('bg', 'background'), L('cloud', 'custom'), L('names', 'symbol'), L('craft', 'custom')]);
    const settle = (): void => { settleOnDrape(map as any, 'cloud'); };
    if (first === 'cloud') map.on('styledata', settle);
    installDrapeOrderGuard(map as any);
    if (first === 'guard') map.on('styledata', settle);
    for (const l of [L('borders', 'line'), L('planes', 'symbol')]) { state.layers[l.id] = { ...l }; state.order.push(l.id); }
    (map as any).emit('styledata');
    await new Promise((r) => setTimeout(r, 5));
    assert.deepEqual(state.order.slice(0, 3), ['bg', 'borders', 'cloud'], first);
    assert.equal(drapeStackCount(fullLayerOrder(map as any)), 1);
    const moves = state.moved.length;
    (map as any).emit('styledata'); await new Promise((r) => setTimeout(r, 5));
    assert.equal(state.moved.length, moves, 'settled: nothing moves again');
  }
  const alone = fakeMap([L('bg', 'background'), L('cloud', 'custom')]);
  assert.equal(settleOnDrape(alone.map as any, 'cloud'), false); assert.equal(settleOnDrape(alone.map as any, 'gone'), false); assert.equal(settleOnDrape({} as any, 'x'), false);
});
