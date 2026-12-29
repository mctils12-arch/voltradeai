// NOAA's MetOp daily belt counts to "how many times a typical day".
// Run: npx tsx --test server/metopBelts.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { METOP_BASE, METOP_MIN_DAYS, METOP_RETRY_MS, METOP_TTL_MS, combine, createMetopBelts, parseBeltFile } from "./metopBelts";

// NOAA's own lines, bi_M03_2026.txt, 18 March 2026
const REAL = `:Data_list: bi_M03_2026.txt
:Created: 25-Dec-2026 05:02:28
#Source: NOAA POES/MetOp (metop03)
18  3 2026  4     2.9200     3.0113     0.7658     0.6854
18  3 2026  5     5.5405     1.9054     4.7502     8.1026
18  3 2026 14     0.7805     0.7878    -1.0000     0.4748
18  3 2026 19     0.3907     0.3920     0.2482     0.2274
`;
/** a made-up year: outer belt 2 on every day but the last */
const year = (y: number, days: number, last: number): string => Array.from({ length: days }, (_, i) => {
  const d = new Date(Date.UTC(y, 0, 1 + i)), at = `${d.getUTCDate()} ${d.getUTCMonth() + 1} ${y}`;
  return `${at} 5 1.0 1.0 1.0 ${i === days - 1 ? last : 2}\n${at} 19 0.4 0.4 0.3 0.3`;
}).join("\n");

test("reads NOAA's lines: electrons over 300 keV by zone, protons in the inner zone", () => {
  assert.deepEqual(parseBeltFile(REAL), [{ at: Date.UTC(2026, 2, 18), inner: 1.9054, gap: 4.7502, outer: 8.1026, protons: 0.392 }]);
  assert.deepEqual(parseBeltFile("<html>moved</html>"), []);
});

test("NOAA's -1 (too few to count) is a gap, never a zero", () => {
  const [d] = parseBeltFile("1 1 2026 5 1.2 1.1 -1.0000 0.9");
  assert.ok(Number.isNaN(d.gap)); assert.equal(d.outer, 0.9);
});

test("each satellite is held to its own typical day, then the two are averaged", () => {
  const c = combine([{ name: "MetOp-B", days: parseBeltFile(year(2026, 200, 8)) }, { name: "MetOp-C", days: parseBeltFile(year(2026, 200, 2)) }]);
  assert.equal(c.electrons.outer, 2); // 4 times and 1 times, averaged as ratios
  assert.equal(c.electrons.inner, 1); assert.equal(c.protons, 1);
  assert.equal(c.day, "2026-07-19"); assert.deepEqual(c.satellites, ["MetOp-B", "MetOp-C"]);
  assert.ok(c.outerRank! > 0.45 && c.outerRank! < 0.55);
});

test("a satellite without the newest day is left out, and too few days is not called typical", () => {
  const c = combine([{ name: "MetOp-B", days: parseBeltFile(year(2026, 150, 8)) }, { name: "MetOp-C", days: parseBeltFile(year(2026, 200, 6)) }]);
  assert.deepEqual(c.satellites, ["MetOp-C"]); assert.equal(c.electrons.outer, 3);
  const few = combine([{ name: "MetOp-C", days: parseBeltFile(year(2026, METOP_MIN_DAYS - 1, 6)) }]);
  assert.equal(few.day, null); assert.ok(few.error);
});

const reply = (body: string, status = 200) => ({ ok: status === 200, status, text: async () => body });

test("in the first days of January last year's file carries it", async () => {
  const asked: string[] = [], t = Date.UTC(2027, 0, 2);
  const r = await createMetopBelts(async (u) => { asked.push(u); return u.includes("_2027") ? reply("", 404) : reply(year(2026, 365, 4)); }, () => t)();
  assert.equal(r.day, "2026-12-31"); assert.equal(r.electrons.outer, 2); assert.equal(r.error, null);
  assert.deepEqual(asked.sort(), [`${METOP_BASE}/metop01/bi_M01_2026.txt`, `${METOP_BASE}/metop01/bi_M01_2027.txt`, `${METOP_BASE}/metop03/bi_M03_2026.txt`, `${METOP_BASE}/metop03/bi_M03_2027.txt`]);
});

test("asks once per 6 hours for everybody; a failed read keeps the last good day and says so", async () => {
  let t = Date.UTC(2026, 11, 28), up = true, asked = 0;
  const read = createMetopBelts(async () => { asked++; return up ? reply(year(2026, 300, 4)) : reply("", 503); }, () => t);
  await Promise.all([read(), read()]); t += METOP_TTL_MS - 1; await read();
  assert.equal(asked, 4);
  up = false; t += 2;
  const bad = await read();
  assert.equal(bad.electrons.outer, 2); assert.match(bad.error!, /503/);
  up = true; t += METOP_RETRY_MS + 1;
  assert.equal((await read()).error, null);
});
