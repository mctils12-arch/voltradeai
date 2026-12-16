// Two airline controls on screen (the Legend's and the search sheet's) see
// the same pick: one request, one camera move (2026-12-11).
import { test } from "node:test";
import assert from "node:assert/strict";
import { claimFleetFly, fetchFleetGroupShared, type FleetGroupAnswer } from "./fleetGroupNav.js";

const answer = (): FleetGroupAnswer => ({
  at: 1, prefix: "AAL", snapshot: { rows: 10, last_ingest_at: null, age_s: 1, state: "live", note: null },
  matched: 1, left_out_stale: 0, max_position_age_s: 120, matched_fresh: 1, returned: 1, cap: 1500, sampled: false,
  sources: {}, fields: ["lon", "lat", "callsign", "age_s"], rows: [[-95, 39, "AAL1", 1]],
});

function slowFetch() {
  const calls: string[] = [];
  const aborted: string[] = [];
  let release: () => void = () => undefined;
  const gate = new Promise<void>((r) => { release = r; });
  const impl = (async (url: string, init?: { signal?: AbortSignal }) => {
    calls.push(url);
    init?.signal?.addEventListener("abort", () => aborted.push(url));
    await gate;
    if (init?.signal?.aborted) throw Object.assign(new Error("aborted"), { name: "AbortError" });
    return { ok: true, json: async () => answer() };
  }) as unknown as typeof fetch;
  return { impl, calls, aborted, release: () => release() };
}

test("two controls asking for the same airline at once share ONE request and get the same answer", async () => {
  const f = slowFetch();
  const a = new AbortController(), b = new AbortController();
  const pa = fetchFleetGroupShared("AAL", { fetchImpl: f.impl, signal: a.signal });
  const pb = fetchFleetGroupShared("AAL", { fetchImpl: f.impl, signal: b.signal });
  f.release();
  const [ra, rb] = await Promise.all([pa, pb]);
  assert.equal(f.calls.length, 1);
  assert.ok(ra && ra === rb);
  // one camera move: the first claim flies, the second does not
  assert.equal(claimFleetFly(ra!), true);
  assert.equal(claimFleetFly(rb!), false);
  // a later pick is a new request and a new answer: it flies again
  const f2 = slowFetch();
  const pc = fetchFleetGroupShared("AAL", { fetchImpl: f2.impl });
  f2.release();
  const rc = await pc;
  assert.equal(f2.calls.length, 1);
  assert.equal(claimFleetFly(rc!), true);
});

test("the shared request is aborted only when every control waiting on it has aborted", async () => {
  const f = slowFetch();
  const a = new AbortController(), b = new AbortController();
  const pa = fetchFleetGroupShared("UAL", { fetchImpl: f.impl, signal: a.signal });
  const pb = fetchFleetGroupShared("UAL", { fetchImpl: f.impl, signal: b.signal });
  a.abort();
  assert.deepEqual(f.aborted, [], "one control closing leaves the other's request running");
  b.abort();
  assert.equal(f.aborted.length, 1, "the last one closing aborts it");
  f.release();
  assert.equal(await pa, null);
  assert.equal(await pb, null);
  // and the next ask starts a fresh request
  const f2 = slowFetch();
  const pc = fetchFleetGroupShared("UAL", { fetchImpl: f2.impl });
  f2.release();
  assert.ok(await pc);
  assert.equal(f2.calls.length, 1);
});
