import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { apiMeta, openApiSpec } from "../../../server/apiProduct";
import type { MetaEndpoint } from "./apiMetaGuard";
import { WRAPPER_SAMPLE, curlLine, isNotReady, previewUrl, sampleText } from "./apiSamples";

const endpoints = apiMeta().endpoints as MetaEndpoint[];
const page = (f: string) => readFileSync(new URL(`../pages/${f}`, import.meta.url), "utf8");

test("a copied line has its address in quotes and the one key placeholder", () => {
  assert.equal(curlLine("https://voltradeai.com/api/v1/graph?entity=STLD&hops=1"),
    'curl -H "x-api-key: YOUR_KEY" \\\n  "https://voltradeai.com/api/v1/graph?entity=STLD&hops=1"');
  assert.equal(curlLine("https://voltradeai.com/api/v1/meta", false), 'curl "https://voltradeai.com/api/v1/meta"');
  assert.match(page("developers.tsx"), /return curlLine\(/);
});

test("the live example asks for the same values the curl line does", () => {
  const replay = endpoints.find((e) => e.path === "/api/v1/replay/window")!;
  assert.equal(previewUrl(replay).split("?")[1], replay.example!.split("?")[1]);
  assert.match(previewUrl(replay), /^\/api\/data\/replay\/window\?layers=/);
  assert.equal(previewUrl({ preview: "/api/data/cot" }), "/api/data/cot");
});

test("a cut sample says so, a whole one does not", () => {
  assert.equal(sampleText({ a: 1 }), '{\n  "a": 1\n}');
  const cut = sampleText({ rows: "x".repeat(3000) }, 100);
  assert.match(cut, /\n\nCut here\. 2,\d{3} more characters follow in the full answer\.$/);
});

test("a source that is still being collected is not shown as a sample", () => {
  assert.equal(isNotReady({ kind: "raw", warming_up: true }), true);
  for (const v of [{ kind: "raw" }, { warming_up: false }, null, "text"]) assert.equal(isNotReady(v), false);
});

test("the example answer has exactly the wrapper every keyed address sends", () => {
  const schema = openApiSpec().paths["/api/v1/data/bank-failures"].get.responses["200"].content!["application/json"] as { schema: { required: string[] } };
  assert.deepEqual(Object.keys(WRAPPER_SAMPLE), schema.schema.required);
});

test("the pages say what a key can read and how its limits count", () => {
  const dev = page("developers.tsx"), keys = page("apikeys.tsx");
  assert.match(dev, /"Every address on this page\. Attribution required\."/);
  assert.match(dev, /Requests in a rolling 24 hours/);
  assert.match(keys, /in a rolling 24 hours/);
  assert.match(keys, /counts one UTC day, from midnight UTC, and includes refused requests/);
});

test("revoking a key takes two presses", () => {
  const keys = page("apikeys.tsx");
  assert.match(keys, /onClick=\{\(\) => setConfirmId\(k\.id\)\}/);
  assert.equal(keys.split("revoke(k.id)").length - 1, 1, "only the second button sends");
  assert.match(keys, /Yes, revoke it/);
});
