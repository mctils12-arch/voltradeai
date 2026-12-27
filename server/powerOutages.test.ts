import { test } from "node:test";
import assert from "node:assert/strict";
import { joinOutages, frozenFile, outagesAnswer, ensureOutages, registerPowerOutageRoutes, _resetOutagesForTests, OUTAGE_TTL_MS } from "./powerOutages";

// Rows as MassOutage and ODIN served them on 2026-12-27 at 22:40 UTC.
const NOW = Date.parse("2026-12-27T22:41:00Z"), READ = "2026-12-27T22:40:39.478Z";
const MAP = { data: { counties: {
  "23009": [7093, 14.98, 5, 3, 3, 0, 47335], "41053": [3466, 8.22, 4, 2, 2, 0, 42162], "06037": [2852, 0.08, 2, 0, 2, 0, 3799750],
  "42095": [840, 0.55, 1, 0, 1, 0, 153166], "36055": [643, 0.19, 1, 0, 1, 0, 341132], "36007": [368, 0.4, 0, 0, 0, 0, 91336], "01001": [1, 0, 0, -1, 0, 0, 30263],
} } };
const row = (fips: string, utility_id: string, utility_name: string | null, customers_out: number, etr: string | null = null) => ({ fips, utility_id, utility_name, customers_out, etr });
const ROWS = { data: { updated_at: READ, rows: [
  row("23009", "1179", "Versant Power", 7093), row("41053", "14354", "PacifiCorp", 15), row("41053", "16555", "Salem Electric - (OR)", 3451, "2026-12-28T03:00:00.000Z"),
  row("06037", "17609", "Southern California Edison Co", 2852, "2026-12-08T22:30:00.000Z"), row("42095", "12390", "Metropolitan Edison Co", 840),
  row("36055", "16183", "Rochester Gas & Electric Corp", 643, "2026-08-12T16:30:00.000Z"), row("36007", "13511", "New York State Elec & Gas Corp", 368), row("01001", "3222", null, 1),
] } };
const odin = (t: string) => ({ results: [
  { communitydescriptor: "06037", utility_id: "17609", n: 2852, t }, { communitydescriptor: "42095", utility_id: "12390", n: 840, t: null },
  { communitydescriptor: "36007", utility_id: "14349", n: 368, t: "2026-07-12T21:11:08+00:00" }, { communitydescriptor: "41053", utility_id: "14354", n: 1, t: null },
] });
const FROZEN = frozenFile(odin("2026-12-08T13:33:47+00:00"), NOW);
const find = (s: ReturnType<typeof joinOutages>, f: string) => s.counties.find((c) => c.fips === f);

test("counts, share and utilities are joined by county, the biggest first", () => {
  const s = joinOutages(MAP, ROWS, NOW, FROZEN);
  assert.deepEqual(s.counties.map((c) => c.fips), ["23009", "41053", "01001"]);
  const p = find(s, "41053")!;
  assert.equal(p.out, 3466); assert.ok(Math.abs(p.pct! - 8.22) < 0.01);
  assert.deepEqual(p.utilities.map((u) => u.name), ["Salem Electric - (OR)", "PacifiCorp"]);
  assert.equal(p.utilities[0].etr, "2026-12-28T03:00:00.000Z");
});

test("a share the source does not trust is not known, never zero", () => {
  assert.equal(find(joinOutages(MAP, ROWS, NOW), "01001")!.pct, null);
});

test("counts that only repeat the frozen government file are left out, also under another utility number", () => {
  const s = joinOutages(MAP, ROWS, NOW, FROZEN);
  for (const f of ["06037", "42095", "36007"]) assert.equal(find(s, f), undefined, f);
  assert.equal(s.old_out, 2852 + 840 + 643 + 368); assert.equal(s.old_counties, 4);
  // without the file, only a restoration time long past gives an old row away
  assert.deepEqual(joinOutages(MAP, ROWS, NOW).counties.map((c) => c.fips), ["23009", "41053", "42095", "36007", "01001"]);
});

test("a government file that moves again drops nothing, and an answer that is not the file is an error", () => {
  assert.equal(frozenFile(odin("2026-12-27T20:00:00+00:00"), NOW), null);
  assert.throws(() => frozenFile({ results: [] }, NOW));
  assert.throws(() => frozenFile({ error_code: "x" }, NOW));
});

test("a changed answer is an error, not a country without outages", () => {
  assert.throws(() => joinOutages({ data: {} }, ROWS, NOW));
  assert.throws(() => joinOutages(MAP, { data: { rows: null } }, NOW));
});

const ok = (body: unknown) => Promise.resolve({ ok: true, status: 200, json: async () => body });
const fetcher = (calls: string[], fail: (u: string) => boolean = () => false) => (url: string) => {
  calls.push(url);
  if (fail(url)) return Promise.resolve({ ok: false, status: 503, json: async () => ({}) });
  return ok(url.includes("opendatasoft") ? odin("2026-12-08T13:33:47+00:00") : url.endsWith("/map") ? MAP : ROWS);
};

test("many visitors share one read; the next read waits its turn and does not read the hourly file again", async () => {
  _resetOutagesForTests(); const calls: string[] = [], f = fetcher(calls);
  const sets = await Promise.all([1, 2, 3].map(() => ensureOutages(f, NOW)));
  assert.equal(calls.length, 3); assert.equal(sets[0], sets[2]); assert.equal(sets[0]!.counties.length, 3);
  await ensureOutages(f, NOW + OUTAGE_TTL_MS - 1000); assert.equal(calls.length, 3);
  await ensureOutages(f, NOW + OUTAGE_TTL_MS + 1000); assert.equal(calls.length, 5);
});

test("the reading still comes when the government file cannot be read", async () => {
  _resetOutagesForTests();
  assert.equal((await ensureOutages(fetcher([], (u) => u.includes("opendatasoft")), NOW))!.counties.length, 5);
});

test("a failing source is not asked again within the minute, and an old reading is not served as now", async () => {
  _resetOutagesForTests(); const calls: string[] = [], down = fetcher(calls, () => true);
  assert.equal(await ensureOutages(down, NOW), null);
  const n = calls.length; await ensureOutages(down, NOW + 30_000); assert.equal(calls.length, n);
  assert.match(String(outagesAnswer(null, NOW).error), /503/);
  const s = joinOutages(MAP, ROWS, NOW, FROZEN);
  assert.equal(outagesAnswer(s, NOW).count, 3);
  const old = outagesAnswer(s, NOW + 40 * 60_000);
  assert.deepEqual(old.counties, []); assert.match(String(old.error), /minutes old/);
});

test("the shapes route serves every county with its state", () => {
  const h: Record<string, (q: unknown, r: unknown) => void> = {};
  registerPowerOutageRoutes({ get: (p, f) => { h[p] = f as never; } });
  let body: { objects: { counties: { geometries: { id: string }[] }; states: unknown } } | null = null; const head: Record<string, string> = {};
  const res = { set: (k: string, v: string) => { head[k] = v; }, json: (b: never) => { body = b; }, status: () => res };
  h["/api/data/us-counties"]({}, res);
  assert.ok(body!.objects.counties.geometries.length > 3200); assert.ok(body!.objects.states);
  assert.match(head["Cache-Control"], /max-age=604800/);
  assert.ok(h["/api/data/power-outages"]);
});
