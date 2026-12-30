import { test } from "node:test";
import assert from "node:assert/strict";
import { lookupEntity, searchTerm } from "./graphSearch";

const answer = (status: number, body: unknown, seen: string[] = []) =>
  (async (u: string) => { seen.push(u); return new Response(JSON.stringify(body), { status }); }) as unknown as typeof fetch;

test("a search while the graph is being built says so, instead of showing nothing", async () => {
  assert.deepEqual(await lookupEntity({ entity: "STLD", hops: 1 }, answer(200, { warming_up: true })), { state: "warming" });
});

test("an unknown name, an outage and a page that is not the graph are told apart", async () => {
  assert.equal((await lookupEntity({ entity: "x", hops: 1 }, answer(404, { error: "entity not found: x" }))).state, "missing");
  assert.equal((await lookupEntity({ entity: "x", hops: 1 }, answer(500, { error: "x" }))).state, "error");
  assert.equal((await lookupEntity({ entity: "x", hops: 1 }, answer(200, { kind: "raw" }))).state, "error");
  assert.equal((await lookupEntity({ entity: "x", hops: 1 }, (async () => { throw new Error("offline"); }) as typeof fetch)).state, "error");
});

test("a found entity carries its answer, and its id is sent safely", async () => {
  const seen: string[] = [];
  const a = await lookupEntity({ entity: "facility:site:cushing_hub", hops: 2 }, answer(200, { nodes: [], entity: "facility:site:cushing_hub" }, seen));
  assert.equal(a.state, "found");
  assert.equal(seen[0], "/api/data/graph?entity=facility%3Asite%3Acushing_hub&hops=2");
});

test("Search after opening a connection asks for its id, not for its name", () => {
  const opened = { id: "facility:site:cushing_hub", label: "Cushing Oil Hub" };
  assert.equal(searchTerm("Cushing Oil Hub", opened), "facility:site:cushing_hub");
  assert.equal(searchTerm(" STLD ", opened), "STLD");
  assert.equal(searchTerm("STLD", null), "STLD");
});
