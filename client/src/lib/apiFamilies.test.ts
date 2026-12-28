// Run: npx tsx --test client/src/lib/apiFamilies.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FRONT_PAGE_DATA, markOf, mayPassOn } from "./apiFamilies";
import { apiMeta, LICENSE_MARKS, TIER_LIMITS } from "../../../server/apiProduct";
import { SELF_SERVE_TIER } from "../../../server/apiKeyAccounts";

const here = path.dirname(fileURLToPath(import.meta.url));
const body = fs.readFileSync(path.join(here, "../pages/_landing_body.html.txt"), "utf8");
const api = body.slice(body.indexOf('id="api"'), body.indexOf('id="early-access"'));

test("the front page names only data its source lets others pass on", () => {
  for (const [title, keys] of Object.entries(FRONT_PAGE_DATA)) {
    assert.ok(api.includes(`<strong>${title}</strong>`), title);
    for (const k of keys) assert.equal(LICENSE_MARKS[k]?.resell, "ok", k);
  }
  assert.equal((api.match(/<li><strong>/g) ?? []).length, Object.keys(FRONT_PAGE_DATA).length, "a line without a licence check behind it");
  for (const re of [/ship/i, /vessel/i, /aircraft|plane/i, /insider/i, /13F/i, /short/i, /options/i]) assert.ok(!re.test(api), `${re} is not cleared to pass on`);
});
test("the limits it states are the ones a free key gets", () => {
  const free = TIER_LIMITS[SELF_SERVE_TIER];
  assert.ok(api.includes(`${free.perMinute} requests a minute`) && api.includes(`${free.perDay.toLocaleString("en-US")} a day`));
});
test("endpoints find their own mark, history routes included", () => {
  assert.equal(markOf("/api/v1/data/crop-conditions-history", LICENSE_MARKS), LICENSE_MARKS["data/crop-conditions"]);
  assert.equal(markOf("/api/v1/meta", LICENSE_MARKS), null);
  assert.equal(mayPassOn("/api/v1/data/insider", LICENSE_MARKS), false);
  assert.equal(mayPassOn("/api/v1/tracks/:kind/:id", LICENSE_MARKS), false, "planes, ships and trains differ, so the whole route is not promised");
  for (const e of apiMeta().endpoints) if (!/meta$|tracks\//.test(e.path)) assert.ok(markOf(e.path, LICENSE_MARKS), e.path);
});
