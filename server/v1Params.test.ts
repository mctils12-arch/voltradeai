import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { V1_CHECKS, isDay, v1QueryProblem } from "./v1Params";
import { V1_CONTRACTS_CAP, contractsPart, publicArchiveStats, topCount } from "./v1Answers";
import { apiMeta, openApiSpec } from "./apiProduct";
import { archiveStats } from "./datacoreArchive";

const NOW = Date.UTC(2026, 11, 28, 15);
const ask = (p: string, q: Record<string, unknown>) => v1QueryProblem(`/api/v1/data/${p}`, q, NOW);

test("a value that can't be read is named", () => {
  assert.equal(ask("cot-history", { weeks: "many" }), "weeks must be a number");
  assert.equal(ask("cot-history", { weeks: "12abc" }), "weeks must be a number");
  assert.equal(ask("insider-history", { from: "2026-02-30" }), "from must be a day written YYYY-MM-DD");
  assert.equal(ask("insider-history", { filed_to: "yesterday" }), "filed_to must be a day written YYYY-MM-DD");
  assert.equal(ask("13f-holdings-history", { from: "2026-12-10", to: "2026-12-01" }), "from must not be after to");
  assert.equal(ask("earnings-language-history", { from: "2027-01-05" }), "from is in the future");
  assert.equal(ask("crop-conditions-history", { commodity: "rice" }), "commodity must be CORN or SOYBEANS");
  assert.equal(ask("cot-history", { weeks: ["1", "2"] }), "weeks was sent more than once");
  assert.equal(v1QueryProblem("/api/v1/tracks/aircraft/a1b2c3", { hours: "x" }, NOW), "hours must be a number");
  assert.equal(v1QueryProblem("/API/v1/graph/", { hops: "two" }, NOW), "hops must be a number");
});

test("good values, empty ones, and numbers outside their range pass", () => {
  assert.equal(ask("cot-history", {}), null);
  assert.equal(ask("cot-history", { weeks: "", code: "088691" }), null);
  assert.equal(ask("cot-history", { weeks: "9999" }), null, "brought into range by the route and echoed");
  assert.equal(ask("cot-history", { weeks: "-1" }), null);
  assert.equal(ask("insider-history", { from: "2026-12-01", to: "2026-12-01", limit: "50" }), null);
  assert.equal(ask("insider-history", { to: "2027-06-01" }), null, "a later end is held at today");
  assert.equal(ask("crop-conditions-history", { commodity: "corn" }), null);
  assert.equal(ask("cot", { anything: "x" }), null);
  assert.equal(isDay("2028-02-29"), true);
});

test("every number an address documents is checked, and every check belongs to a real address", () => {
  const paths = openApiSpec().paths;
  const own = new Set(["/api/v1/replay/window", "/api/v1/disruptions"]); // these check their own values
  for (const [p, item] of Object.entries(paths)) {
    if (own.has(p)) continue;
    const numbers = item.get.parameters.filter((x) => x.schema.type === "integer").map((x) => x.name);
    const key = p.startsWith("/api/v1/tracks/") ? "/api/v1/tracks" : p;
    assert.deepEqual([...(V1_CHECKS[key]?.numbers ?? [])].sort(), numbers.sort(), p);
  }
  const live = apiMeta().endpoints.map((e) => e.path);
  for (const p of Object.keys(V1_CHECKS)) assert.ok(live.some((x) => x === p || x.startsWith(`${p}/:`)), p);
});

test("top is at least 1", () => {
  assert.deepEqual([undefined, "", "x", "-5", "0", "7", "999"].map((v) => topCount(v, 50, 200)), [50, 50, 50, 1, 1, 7, 200]);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("topCount(req.query.top, 50, 200)").length - 1, 2, "the keyed route and the open one");
});

test("contracts: the largest by size, how many are here and how many are held", () => {
  const held = Array.from({ length: 700 }, (_, i) => ({ amt: i % 2 ? i : -i }));
  const r = contractsPart(held);
  assert.deepEqual([r.total, r.returned, r.contracts.length], [700, V1_CONTRACTS_CAP, V1_CONTRACTS_CAP]);
  assert.equal(r.contracts[0].amt, 699);
  assert.equal(r.contracts[1].amt, -698, "a large cut counts by its size");
  assert.deepEqual(contractsPart([]), { total: 0, returned: 0, contracts: [] });
});

test("archive growth is given without the folder it sits in", () => {
  const out = publicArchiveStats(archiveStats("/nowhere/at/all"));
  assert.equal("base" in out, false);
  assert.ok(out.kinds && "totalBytes" in out);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("publicArchiveStats(archiveStats())").length - 1, 2);
});
