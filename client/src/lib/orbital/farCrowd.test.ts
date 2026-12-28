import { test } from 'node:test';
import assert from 'node:assert/strict';
import { earthRadiusPx, farCrowd, CROWD_MIN_SIZE } from './farCrowd.js';
import { GLOBE_RADIUS_M } from './occlusion.js';
import { VERT_SRC } from './satLayer.js';

const JUNK = 12_500, MARK = 7.8;

test('a crowd near the Earth thins as the Earth gets small: smaller first, then see-through', () => {
  assert.deepEqual(farCrowd(JUNK, MARK, 460), { size: 1, opacity: 1 }); // the Earth fills a phone
  const mid = farCrowd(JUNK, MARK, 134), far = farCrowd(JUNK, MARK, 40);
  assert.ok(mid.size < 1 && mid.opacity === 1, JSON.stringify(mid));
  assert.ok(far.size === CROWD_MIN_SIZE && far.opacity > 0.05 && far.opacity < 0.3, JSON.stringify(far));
});

test('the marks cover the same share of the Earth at every distance', () => {
  for (const r of [134, 60, 20]) {
    const c = farCrowd(JUNK, MARK, r);
    const share = ((JUNK / 2) * 0.15 * (MARK * c.size) ** 2 * c.opacity) / (Math.PI * r * r);
    assert.ok(Math.abs(share - 0.35) < 1e-9, `${r}: ${share}`);
  }
});

test('a few marks, the picked one included, never change; broken numbers change nothing', () => {
  assert.deepEqual(farCrowd(1, 20, 20), { size: 1, opacity: 1 });
  assert.deepEqual(farCrowd(24, MARK, 40), { size: 1, opacity: 1 });
  for (const bad of [NaN, Infinity]) assert.deepEqual(farCrowd(JUNK, MARK, bad), { size: 1, opacity: 1 });
  assert.deepEqual(farCrowd(0, MARK, 0), { size: 1, opacity: 1 });
});

test('the Earth on the screen: one Earth radius up it is 1/sqrt(3) of the focal length', () => {
  assert.ok(Math.abs(earthRadiusPx(GLOBE_RADIUS_M / 1000, 1000) - 1000 / Math.sqrt(3)) < 1e-9);
  assert.equal(earthRadiusPx(0, 1000), Infinity);
});

test('the shader changes only marks near the Earth, by their true height', () => {
  const src = VERT_SRC('/* prelude */', '#define GLOBE');
  assert.match(src, /smoothstep\(2\.0e6, 2\.0e7, g_alt\)/);
  assert.match(src, /gl_PointSize = [^;]*mix\(u_near\.x, 1\.0, high\)/);
  assert.match(src, /v_color\.a \*= u_opacity \* mix\(u_near\.y, 1\.0, high\)/);
});
