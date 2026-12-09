// Overlay avoidance core — pins "nothing on the map covers anything else"
// for the legend / layers panel / nav cluster trio (human 2026-12-08).
// Run: npx tsx --test client/src/lib/overlayAvoid.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { solveAvoid, AVOID_GAP, type Rect } from './overlayAvoid.js';

const box: Rect = { left: 0, top: 0, right: 1440, bottom: 880 };
const panel: Rect = { left: 1120, top: 0, right: 1440, bottom: 880 };
// cluster cards slid inboard (right:348px) when the panel is open
const clusterOpen: Rect = { left: 948, top: 100, right: 1092, bottom: 780 };
const clusterClosed: Rect = { left: 1280, top: 100, right: 1424, bottom: 780 };
const overlap = (a: Rect, b: Rect) =>
  a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
const sh = (r: Rect, dx: number, dy: number): Rect =>
  ({ left: r.left + dx, right: r.right + dx, top: r.top + dy, bottom: r.bottom + dy });

test('legend dragged top-right slides clear of the open layers panel', () => {
  const legend: Rect = { left: 1000, top: 10, right: 1272, bottom: 70 };
  const r = solveAvoid({ box, legend, panel, cluster: null });
  assert.equal(r.legendDx, panel.left - AVOID_GAP - legend.right);
  assert.ok(!overlap(sh(legend, r.legendDx, 0), panel));
});

test('panel closed: legend returns home (zero offset)', () => {
  const legend: Rect = { left: 1000, top: 10, right: 1272, bottom: 70 };
  const r = solveAvoid({ box, legend, panel: null, cluster: clusterClosed });
  assert.equal(r.legendDx, 0);
});

test('legend default bottom-left spot is left alone', () => {
  const legend: Rect = { left: 18, top: 500, right: 290, bottom: 816 };
  assert.deepEqual(solveAvoid({ box, legend, panel, cluster: clusterOpen }),
    { legendDx: 0, clusterDx: 0, clusterDy: 0 });
});

test('legend never slides off the page', () => {
  const legend: Rect = { left: 40, top: 10, right: 1200, bottom: 70 };
  const r = solveAvoid({ box, legend, panel, cluster: null });
  assert.equal(r.legendDx, -40);
});

test('expanded legend over the cluster: cluster moves out of the way, no overlap', () => {
  const legend: Rect = { left: 820, top: 10, right: 1092, bottom: 420 };
  const r = solveAvoid({ box, legend, panel, cluster: clusterOpen });
  const leg = sh(legend, r.legendDx, 0);
  const cl = sh(clusterOpen, r.clusterDx, r.clusterDy);
  assert.ok(!overlap(leg, cl), 'cluster still under the legend');
  assert.ok(!overlap(cl, panel), 'cluster pushed onto the panel');
  assert.ok(cl.left >= box.left && cl.bottom <= box.bottom, 'cluster off-page');
});

test('collapsed legend above the cluster: nothing moves', () => {
  const legend: Rect = { left: 820, top: 10, right: 1092, bottom: 50 };
  assert.deepEqual(solveAvoid({ box, legend, panel, cluster: clusterOpen }),
    { legendDx: 0, clusterDx: 0, clusterDy: 0 });
});

test('cluster prefers the smallest move (short cluster nudged down)', () => {
  const cluster: Rect = { left: 948, top: 100, right: 1092, bottom: 400 };
  const legend: Rect = { left: 900, top: 10, right: 1100, bottom: 140 };
  const r = solveAvoid({ box, legend, panel: null, cluster });
  assert.equal(r.clusterDx, 0);
  assert.equal(r.clusterDy, legend.bottom + AVOID_GAP - cluster.top);
});

test('no legend: nothing moves', () => {
  assert.deepEqual(solveAvoid({ box, legend: null, panel, cluster: clusterOpen }),
    { legendDx: 0, clusterDx: 0, clusterDy: 0 });
});
