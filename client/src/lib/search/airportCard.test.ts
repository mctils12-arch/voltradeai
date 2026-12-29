// Run: npx tsx --test client/src/lib/search/airportCard.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { airportOnlyCard, fetchAirportWx } from "./airportCard.js";
import { AIRPORT_COORDS } from "../faaAirports.js";

const answer = (status: number, body: unknown) => (async () => ({ ok: status === 200, status, json: async () => body })) as unknown as typeof fetch;

test("a station's report is returned; no station, a failed read and a cancelled one are not", async () => {
  assert.equal((await fetchAirportWx("CLT", { fetchImpl: answer(200, { id: "KCLT" }) }))?.id, "KCLT");
  assert.equal(await fetchAirportWx("CLT", { fetchImpl: answer(404, { error: "none" }) }), null);
  assert.equal(await fetchAirportWx("CLT", { fetchImpl: (async () => { throw Object.assign(new Error("x"), { name: "AbortError" }); }) as unknown as typeof fetch }), null);
});

test("two airports are asked for by their station's own code", async () => {
  const asked: string[] = [];
  const spy = (async (u: string) => { asked.push(u); return { ok: false, status: 404 }; }) as unknown as typeof fetch;
  await fetchAirportWx("YUM", { fetchImpl: spy });
  await fetchAirportWx("CLT", { fetchImpl: spy });
  assert.deepEqual(asked, ["/api/data/airport-wx/KNYL", "/api/data/airport-wx/CLT"]);
});

test("with no report the airport's own card opens, and claims nothing about delays", () => {
  const c = airportOnlyCard("ASE", AIRPORT_COORDS.ASE);
  assert.equal(c.kind, "faaairport");
  assert.equal(c.title, "Aspen-Pitkin County (ASE)");
  assert.equal(c.subtitle, "Aspen, CO");
  assert.ok(!("stats" in c));
  assert.doesNotMatch(c.body, /delay/i);
});

test("picking an airport opens a card, not only the view", () => {
  const sheet = readFileSync(new URL("../../components/MapSearch.tsx", import.meta.url), "utf-8");
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf-8");
  assert.match(sheet, /a\.type === "airport"\) \{\s*setNote\(null\);\s*pRef\.current\.onOpenAirport\(a\);/);
  assert.match(page, /onOpenAirport=\{openAirportCb\}/);
  assert.match(page, /const det = await fetchAirportWx\(a\.code, \{ signal: ac\.signal \}\);\s*if \(ac\.signal\.aborted \|\| detailRef\.current\) return;/, "a card opened meanwhile is not replaced");
});
