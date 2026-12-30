import { test } from "node:test";
import assert from "node:assert/strict";
import { MARS_SET } from "./marsCraft.ts";
import { MARS_SITES } from "./marsMissions.ts";
import { freshRovers, placeRovers } from "./marsRovers.ts";
import { marsSiteCard } from "./spaceCards.ts";

const site = (id: string) => MARS_SITES.find((s) => s.id === id)!, craft = (id: string) => MARS_SET.spots.find((c) => c.site === id)!;

test("no answer, a broken one or an older one leaves both rovers where they are", async () => {
  const before = JSON.stringify([MARS_SITES, MARS_SET.spots]), old = { lat: 18.4, lon: 77.2, yaw: 5, sol: 10, date: "2021-03-01", drivenKm: 1 };
  for (const bad of [null, undefined, "", {}, { perseverance: null, curiosity: null }, { perseverance: old }, { curiosity: { ...old, lat: "north", sol: 9999 } }]) assert.equal(placeRovers(bad), false);
  assert.equal(await freshRovers(async () => { throw new Error("offline"); }), false);
  assert.equal(await freshRovers((async () => ({ ok: false, json: async () => ({ curiosity: { ...old, sol: 9999 } }) })) as unknown as typeof fetch), false);
  assert.equal(JSON.stringify([MARS_SITES, MARS_SET.spots]), before);
});

test("NASA's newer place moves the symbol, the 3D rover and what the card says, together, and nothing else", async () => {
  const others = JSON.stringify(MARS_SITES.filter((s) => s.id !== "curiosity")), typed = site("curiosity").asOf!.sol;
  const next = { lat: -4.831, lon: 137.391, yaw: 201.5, sol: typed + 30, date: "2027-01-20", drivenKm: 39.14 };
  assert.equal(await freshRovers((async (url: string) => { assert.equal(url, "/api/data/mars/rovers"); return { ok: true, json: async () => ({ curiosity: next, perseverance: null }) }; }) as unknown as typeof fetch), true);
  assert.deepEqual([site("curiosity").lat, site("curiosity").lon, craft("curiosity").lat, craft("curiosity").lon, craft("curiosity").face], [-4.831, 137.391, -4.831, 137.391, 201.5]);
  const card = marsSiteCard("curiosity")!, words = JSON.stringify(card);
  assert.match(words, /January 20, 2027|Jan 20, 2027/); assert.match(words, /24\.3 miles \(39\.1 km\) driven/); assert.match(words, /-4\.8310°/);
  assert.equal(JSON.stringify(MARS_SITES.filter((s) => s.id !== "curiosity")), others);
  assert.equal(placeRovers({ curiosity: next }), false);   // the same place again moves nothing
});
