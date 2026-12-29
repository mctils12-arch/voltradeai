// NOAA GOES electrons to today's outer-belt reading.
// Run: npx tsx --test server/goesBelts.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { GOES_ELECTRONS_URL, RETRY_MS, TTL_MS, createGoesBelts, parseGoesElectrons } from "./goesBelts";

const row = (time_tag: string, flux: unknown, energy = ">=2 MeV") => ({ time_tag, satellite: 19, flux, energy });
const reply = (body: unknown, status = 200) => ({ ok: status === 200, status, json: async () => body });

test("one day's mean and the newest value, whatever order the rows come in", () => {
  const r = parseGoesElectrons([row("2026-12-28T01:05:00Z", 300), row("2026-12-28T01:10:00Z", 500), row("2026-12-28T01:00:00Z", 100)]);
  assert.deepEqual(r, { electrons: 300, latest: 500, at: "2026-12-28T01:10:00Z", satellite: 19, samples: 3, error: null });
});

test("a gap, a fill value or another energy is left out, never read as zero", () => {
  const r = parseGoesElectrons([row("2026-12-28T01:00:00Z", 200), row("2026-12-28T01:05:00Z", null), row("2026-12-28T01:10:00Z", -99999), row("2026-12-28T01:15:00Z", 9e9, ">=0.8 MeV")]);
  assert.equal(r.electrons, 200);
  assert.equal(r.samples, 1);
  for (const junk of [null, {}, [], "x"]) { const n = parseGoesElectrons(junk); assert.equal(n.electrons, null); assert.ok(n.error); }
});

test("asks NOAA once per 10 minutes, however many people have the layer on", async () => {
  let t = 1e9; const asked: string[] = [];
  const read = createGoesBelts(async (u) => { asked.push(u); return reply([row("2026-12-28T01:00:00Z", 200)]); }, () => t);
  await Promise.all([read(), read(), read()]);
  t += TTL_MS - 1; await read();
  assert.deepEqual(asked, [GOES_ELECTRONS_URL]);
  t += 2; await read();
  assert.equal(asked.length, 2);
});

test("a failed read keeps the last good one with its own time, says so, and tries again in a minute", async () => {
  let t = 1e9, up = true, asked = 0;
  const read = createGoesBelts(async () => { asked++; return up ? reply([row("2026-12-28T01:00:00Z", 200)]) : reply(null, 503); }, () => t);
  await read();
  up = false; t += TTL_MS + 1;
  const bad = await read();
  assert.equal(bad.electrons, 200); assert.equal(bad.at, "2026-12-28T01:00:00Z"); assert.match(bad.error!, /503/);
  t += RETRY_MS + 1; up = true;
  assert.equal((await read()).error, null);
  assert.equal(asked, 3);
});
