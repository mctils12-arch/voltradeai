// Contact, API keys and developers pages say what really happens (2026-12-27).
// Source-text pins, like developers.graphQuery.test.ts: no component render is
// available under the test runner.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { safeNext } from "../lib/account";
const read = (rel: string) => readFileSync(new URL(rel, import.meta.url), "utf8").replace(/\s+/g, " ");
const contact = read("./contact.tsx");
const apikeys = read("./apikeys.tsx");
const developers = read("./developers.tsx");

test("the contact form never claims the message was sent, and shows the address", () => {
  assert.doesNotMatch(contact, /Thanks/);
  assert.match(contact, /Your mail app should have opened with your message in it\. The message is sent from there/);
  assert.match(contact, /copy this address and write to us: \{CONTACT_EMAIL\}/);
  assert.match(contact, /\{submitted && \(/, "the form, with what was typed, stays on the page");
  assert.doesNotMatch(contact, /\{submitted \?/);
});

test("logging in from the API keys page comes back to it", () => {
  assert.match(apikeys, /<Link href="\/login\?next=\/apikeys"/);
  assert.match(read("../App.tsx"), /safeNext\(window\.location\.search\)/);
  assert.equal(safeNext("?next=/apikeys"), "/apikeys");
  for (const out of ["//evil.example", "/\\evil.example", "https://evil.example"]) assert.equal(safeNext(`?next=${encodeURIComponent(out)}`), "/app", "the login route follows internal paths only");
});

test("the API keys page carries no internal billing notes and no promise", () => {
  assert.doesNotMatch(apikeys, /human's review|monetization checklist|will appear here|billing activates/);
  assert.match(apikeys, /There is no charge for the keys on this page/);
});

test("the developers page says an account can make a key, as the server does", () => {
  const visible = developers.replace(/\/\*\*.*?\*\//g, "");
  assert.doesNotMatch(visible, /invite-only|when preview keys open up|meta\.auth/);
  assert.match(visible, /Your account makes its own keys/);
  const routes = read("../../../server/routes.ts");
  assert.match(routes, /app\.post\("\/api\/account\/api-keys", requireAuth\(/, "being logged in is the only condition");
  assert.match(read("../../../server/apiKeyAccounts.ts"), /SELF_SERVE_TIER = "dev"/, "at the Developer limits the page names");
});

test("the example answer's age reads the field the data routes send", () => {
  assert.match(developers, /freshnessLabel\(run\.data\?\.generated_at \?\? run\.data\?\.built_at \?\? run\.data\?\.time\)/);
  const ftd = read("../../../server/routes.ts").split('app.get("/api/data/ftd"')[1].slice(0, 900);
  assert.match(ftd, /time: hit\.at,/);
});
