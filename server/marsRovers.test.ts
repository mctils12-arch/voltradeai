import { test } from "node:test";
import assert from "node:assert/strict";
import { createMarsRovers, parseRoverPlace, AFTER_A_FAILURE_MS, ROVERS, ASK_EVERY_MS } from "./marsRovers";

const NOW = Date.UTC(2026, 11, 30);
// NASA's own answers of December 2026, only the fields that are read
const PERCY = { features: [{ properties: { sol: 2072, lat: 18.43556365, lon: 77.23274418, yaw: -10.59, dist_km: "45.28" } }] };
const CURIOSITY = { features: [{ properties: { sol: 5109, lat: -4.82914945, lon: 137.3896942, yaw: 138.99, dist_km: 38.58 } }] };
const answer = (json: unknown, status = 200) => ({ ok: status === 200, status, json: async () => json });

test("NASA's newest place, with the Earth day of its Martian day and the direction from north", () => {
  assert.deepEqual(parseRoverPlace("perseverance", PERCY, NOW), { lat: 18.43556365, lon: 77.23274418, yaw: 349.41, sol: 2072, date: "2026-12-18", drivenKm: 45.28 });
  assert.deepEqual(parseRoverPlace("curiosity", CURIOSITY, NOW), { lat: -4.82914945, lon: 137.3896942, yaw: 138.99, sol: 5109, date: "2026-12-20", drivenKm: 38.58 });
  const two = { features: [...CURIOSITY.features, { properties: { ...CURIOSITY.features[0].properties, sol: 5045, lat: -4.82466475 } }] };
  assert.equal((parseRoverPlace("curiosity", two, NOW) as { sol: number }).sol, 5109);
});

test("an answer that cannot be right is refused, never drawn", () => {
  const with_ = (o: object) => ({ features: [{ properties: { ...PERCY.features[0].properties, ...o } }] });
  for (const bad of [null, {}, { features: [] }, { features: [null] }, with_({ lat: null }), with_({ lon: "x" }), with_({ sol: "" })]) assert.match(String(parseRoverPlace("perseverance", bad, NOW)), /no place/);
  assert.match(String(parseRoverPlace("perseverance", with_({ lat: 0, lon: 0 }), NOW)), /km from where it landed/);
  assert.match(String(parseRoverPlace("curiosity", PERCY, NOW)), /km from where it landed/);
  assert.match(String(parseRoverPlace("perseverance", with_({ sol: 2100 }), NOW)), /has not come yet/);
  assert.equal((parseRoverPlace("perseverance", with_({ yaw: undefined, dist_km: -1 }), NOW) as { yaw: null }).yaw, null);
});

test("asked at most every six hours, once for many visitors; a failure keeps the last good place and asks again sooner", async () => {
  let t = NOW, asked = 0, down = false;
  const read = createMarsRovers(async (url) => { asked++; if (down && url === ROVERS.curiosity.url) return answer(null, 503); return answer(url === ROVERS.perseverance.url ? PERCY : CURIOSITY); }, () => t);
  const [a, b] = await Promise.all([read(), read()]);
  assert.equal(asked, 2); assert.equal(a, b); assert.equal(a.curiosity?.sol, 5109); assert.equal(a.error, null);
  t += ASK_EVERY_MS - 1; await read(); assert.equal(asked, 2);
  t += 1; down = true;
  const c = await read();
  assert.equal(asked, 4); assert.equal(c.curiosity?.sol, 5109); assert.match(c.error!, /Curiosity: NASA answered 503/);
  t += AFTER_A_FAILURE_MS; down = false;
  assert.equal((await read()).error, null); assert.equal(asked, 6);
});

test("NASA out of reach from the start: no place, and it says so; nothing throws", async () => {
  const r = await createMarsRovers(async () => { throw new Error("timeout"); }, () => NOW)();
  assert.equal(r.perseverance, null); assert.equal(r.curiosity, null); assert.match(r.error!, /timeout/);
});
