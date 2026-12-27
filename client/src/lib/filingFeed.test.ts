import { test } from "node:test";
import assert from "node:assert/strict";
import { filingFeed, filingLoadFailed } from "./filingFeed";
import { feedPhase } from "./feed";

const phase = (first: Parameters<typeof filingFeed>[0], error = false) => feedPhase(filingFeed(first, error, () => {}));

test("a 500 with an error body is a failed load, never 'no filings'", () => {
  assert.equal(filingLoadFailed({ error: "database is locked" } as any, false), true);
  assert.equal(phase({ error: "database is locked" }), "error");
  assert.equal(phase(null, true), "error");
});

test("loading, warm-up and an empty archive are three different states", () => {
  assert.equal(phase(null), "loading");
  assert.equal(phase({ warming_up: true }), "warming");
  assert.equal(phase({ warming_up: true, filings: [] }), "warming");
  assert.equal(phase({ filings: [] }), "ready");
  assert.equal(phase({ filings: [{ accession: "x" }] }), "ready");
});
