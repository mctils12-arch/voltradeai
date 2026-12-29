// Run: npx tsx --test client/src/lib/orbital/owners.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { OWNERS, ownerName } from './owners.js';

test('a catalogue code reads as a name; an unlisted one stays as written; "not known" is left out', () => {
  assert.equal(ownerName('US'), 'United States');
  assert.equal(ownerName('PRC'), 'China');
  assert.equal(ownerName('ITSO'), 'Intelsat');
  assert.equal(ownerName('QQQ'), 'QQQ');
  for (const c of [null, undefined, '', 'TBD', 'UNK']) assert.equal(ownerName(c), null);
  for (const [k, v] of Object.entries(OWNERS)) assert.ok(/^[A-Z0-9]{2,5}$/.test(k) && v.length >= 3, k);
});
