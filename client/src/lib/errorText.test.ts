import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { extractErrorMessage } from "./errorText";

const FALLBACK = "The report could not be loaded.";

test("the server's own sentence is shown without the status or the JSON", () => {
  assert.equal(extractErrorMessage(new Error('500: {"error":"Analysis failed."}'), FALLBACK), "Analysis failed.");
  assert.equal(extractErrorMessage(new Error('400: {"ok":false,"error":"Revoke one first"}'), FALLBACK), "Revoke one first");
});

test("anything a person cannot read becomes the fallback", () => {
  for (const raw of [
    "502: <html><body>Bad gateway</body></html>", "500: ", "500: {}", '500: {"error":{"code":1}}', '500: {"error":""}',
    '500: {"error":"{\\"message\\":\\"x\\"}"}', "timeout: no answer from /api/x in 100 ms", "Failed to fetch",
    "Unexpected token '<', \"<!DOCTYPE\" is not valid JSON", "",
  ]) assert.equal(extractErrorMessage(new Error(raw), FALLBACK), FALLBACK, raw);
  assert.equal(extractErrorMessage(undefined, FALLBACK), FALLBACK);
});

test("a message the page wrote itself is kept", () => {
  assert.equal(extractErrorMessage(new Error("Research failed"), FALLBACK), "Research failed");
});

test("the pages use the one helper and print no raw error message", () => {
  for (const page of ["apikeys", "research", "InsightsView", "ETFBuilderView", "news", "watchlist"]) {
    const src = readFileSync(new URL(`../pages/${page}.tsx`, import.meta.url), "utf8");
    assert.match(src, /import \{ extractErrorMessage \} from "@\/lib\/errorText";/, page);
    assert.doesNotMatch(src, /function extractErrorMessage/, `${page} has no copy of its own`);
    assert.doesNotMatch(src, /\(error as (any|Error)\)\??\.message/, page);
  }
});
