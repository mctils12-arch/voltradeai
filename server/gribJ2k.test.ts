import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { decodeGribJ2k } from "./gribJ2k";

// NOAA's own message: CFSv2 ocean salinity 105 m down, run 2026-12-24 (public domain); the answers are ECMWF eccodes'
const msg = new Uint8Array(fs.readFileSync(new URL("./__fixtures__/cfs_salty_105m_20261224.grb2", import.meta.url)));
const ECCODES: [number, number][] = [[1638, 0.03228], [3741, 0.03188], [4202, 0.03228], [13882, 0.03332], [14186, 0.03244], [18937, 0.03375], [25677, 0.03476], [31309, 0.03569], [39506, 0.03592], [50093, 0.03385], [50524, 0.03419], [52970, 0.03399]];

test("gribJ2k: a real NOAA ocean message reads as eccodes reads it, land and all", () => {
  const g = decodeGribJ2k(msg);
  assert.deepEqual([g.ni, g.nj, g.lat0, g.lon0, g.dLat, g.dLon, g.category, g.parameter, g.depthM], [360, 181, 90, 0, 1, 1, 4, 3, 105]);
  const sea = g.values.filter((v) => !Number.isNaN(v));
  assert.equal(sea.length, 41595);
  assert.ok(Math.abs(sea.reduce((a, b) => a + b, 0) / sea.length - 0.03458031349921866) < 1e-6);
  for (const [i, v] of ECCODES) assert.ok(Math.abs(g.values[i] - v) < 2e-6, `cell ${i}: ${g.values[i]} against ${v}`);
});

test("gribJ2k: a cut or foreign file throws, never a guessed field", () => {
  assert.throws(() => decodeGribJ2k(msg.slice(0, 400)));
  assert.throws(() => decodeGribJ2k(new TextEncoder().encode("<html>not found</html>".repeat(20))));
});
