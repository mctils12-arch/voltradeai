// What may not leave the server in an error report, a span or a log
// (server/sentryScrub.ts). Every secret below is a synthetic string.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { EMAIL_REDACTED, REDACTED, scrubDeep, scrubEvent, scrubLog, scrubSpan, scrubString, scrubUrlToPath } from "./sentryScrub";

const here = path.dirname(fileURLToPath(import.meta.url));

// the things that must never appear in anything sent
const SECRETS = [
  "jane.doe@corp.example", "owner+billing@sub.corp.example",
  "session=abc123sessiontoken", "abc123sessiontoken",
  "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "eyJhbGciOiJIUzI1NiJ9.payload.sig",
  "diagtoken-0123456789abcdef", "sk_test_51Abcdefghijklmnop", "whsec_0123456789abcdef",
  "hunter2-password", "reset-token-zzz999", "4242 body card number",
];
const leaks = (value: unknown): string[] => SECRETS.filter((s) => JSON.stringify(value).includes(s));

/** An event shaped like the worst case: everything the SDK could attach. */
const worstCase = () => ({
  event_id: "0123456789abcdef0123456789abcdef",
  level: "error",
  platform: "node",
  message: "login failed for jane.doe@corp.example with Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
  user: { id: "42", email: "jane.doe@corp.example", ip_address: "203.0.113.9", username: "jane" },
  request: {
    method: "POST",
    url: "https://app.example/api/admin/users/jane.doe@corp.example/tier?token=reset-token-zzz999&plan=annual",
    query_string: "token=reset-token-zzz999&plan=annual",
    cookies: { session: "abc123sessiontoken" },
    headers: {
      cookie: "session=abc123sessiontoken", authorization: "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
      "x-diag-token": "diagtoken-0123456789abcdef", "stripe-signature": "t=1,v1=whsec_0123456789abcdef", "user-agent": "Mozilla/5.0",
    },
    data: { password: "hunter2-password", note: "4242 body card number" },
    env: { REMOTE_ADDR: "203.0.113.9" },
  },
  exception: {
    values: [{
      type: "Error",
      value: "Stripe rejected sk_test_51Abcdefghijklmnop for owner+billing@sub.corp.example (GET /x?api_key=diagtoken-0123456789abcdef)",
      stacktrace: { frames: [{ filename: "/app/dist/index.cjs", function: "handler", lineno: 10, colno: 2, in_app: true, vars: { password: "hunter2-password" } }] },
    }],
  },
  breadcrumbs: [{ category: "console", message: "sent mail to jane.doe@corp.example", data: { url: "/api/auth/reset?token=reset-token-zzz999" } }],
  extra: { headers: { Authorization: "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig" }, nested: { deep: { email: "jane.doe@corp.example", webhookSecret: "whsec_0123456789abcdef" } } },
  tags: { route: "POST /api/admin/users/:email/tier", status: "500" },
  contexts: { runtime: { name: "node", version: "v20.19.0" } },
});

test("an event carrying everything forbidden leaves with none of it", () => {
  const out = scrubEvent(worstCase());
  assert.deepEqual(leaks(out), [], "no cookie, credential, token, body, query secret or e-mail survives");
  assert.equal("user" in out, false, "the user is removed whole, id and address included");
  assert.ok(!JSON.stringify(out).includes("203.0.113.9"), "no client address");
  assert.deepEqual(out.request, { method: "POST", url: `/api/admin/users/${EMAIL_REDACTED}/tier` },
    "of the request only the method and the path remain: no cookies, headers, body, query string or env");
});

test("what is useful for debugging is kept", () => {
  const out = scrubEvent(worstCase());
  assert.equal(out.event_id, "0123456789abcdef0123456789abcdef");
  assert.equal(out.level, "error");
  assert.deepEqual(out.tags, { route: "POST /api/admin/users/:email/tier", status: "500" });
  assert.deepEqual(out.contexts, { runtime: { name: "node", version: "v20.19.0" } });
  const ex = out.exception.values[0];
  assert.equal(ex.type, "Error");
  assert.equal(ex.value, `Stripe rejected ${REDACTED} for ${EMAIL_REDACTED} (GET /x?api_key=${REDACTED})`);
  assert.deepEqual({ ...ex.stacktrace.frames[0], vars: undefined }, { filename: "/app/dist/index.cjs", function: "handler", lineno: 10, colno: 2, in_app: true, vars: undefined });
  assert.deepEqual(ex.stacktrace.frames[0].vars, { password: REDACTED }, "a local variable named like a credential is blanked");
  assert.equal(out.message, `login failed for ${EMAIL_REDACTED} with Bearer ${REDACTED}`);
});

test("the input event is not modified", () => {
  const input = worstCase();
  const copy = JSON.stringify(input);
  scrubEvent(input);
  assert.equal(JSON.stringify(input), copy);
});

test("scrubString: each shape, and ordinary text left alone", () => {
  assert.equal(scrubString("mail a.b+c@x-y.example.org now"), `mail ${EMAIL_REDACTED} now`);
  assert.equal(scrubString("Authorization: Bearer abcdef123456"), `Authorization: Bearer ${REDACTED}`);
  assert.equal(scrubString("basic dXNlcjpwYXNz in header"), `basic ${REDACTED} in header`);
  assert.equal(scrubString("key sk_live_ABCDEF123456 and rk_test_ABCDEF123456"), `key ${REDACTED} and ${REDACTED}`);
  assert.equal(scrubString("/api/diag/book?x-diag-token=abcdef&days=7"), `/api/diag/book?x-diag-token=${REDACTED}&days=7`);
  assert.equal(scrubString("?session_id=cs_test_1&plan=annual"), `?session_id=${REDACTED}&plan=annual`);
  assert.equal(scrubString("password=hunter2 api_key=K apiKey=K2 access_token=T"), `password=${REDACTED} api_key=${REDACTED} apiKey=${REDACTED} access_token=${REDACTED}`);
  // not secrets: left exactly as written
  for (const plain of ["GET /api/data/aircraft/track/:hex 200 in 41ms", "N560QS departed KTEB at 13:30Z", "bbox=-74.2,40.5,-73.7,40.9&zoom=9", "TypeError: x is not a function"]) {
    assert.equal(scrubString(plain), plain);
  }
});

test("scrubUrlToPath: the path only, never the host, the query or the fragment", () => {
  assert.equal(scrubUrlToPath("https://app.example/api/x/1?token=abc#frag"), "/api/x/1");
  assert.equal(scrubUrlToPath("/api/x?token=abc"), "/api/x");
  assert.equal(scrubUrlToPath("/api/admin/users/a@b.example/tier"), `/api/admin/users/${EMAIL_REDACTED}/tier`);
  assert.equal(scrubUrlToPath(""), "/");
});

test("scrubDeep: keys that name a credential are blanked whatever they hold; booleans and nulls are left", () => {
  const out = scrubDeep({
    Cookie: "a=b", "x-diag-token": "t", apiKey: "k", api_key: "k", sessionId: 7, userEmail: "a@b.example", "e-mail": "a@b.example", dsn: "https://k@o1.ingest.sentry.example/1",
    hasToken: true, password: null, count: 3, list: ["x@y.example", 5, { secret: "s" }],
  });
  assert.deepEqual(out, {
    Cookie: REDACTED, "x-diag-token": REDACTED, apiKey: REDACTED, api_key: REDACTED, sessionId: REDACTED, userEmail: REDACTED, "e-mail": REDACTED, dsn: REDACTED,
    hasToken: true, password: null, count: 3, list: [EMAIL_REDACTED, 5, { secret: REDACTED }],
  });
});

test("scrubDeep cannot be made to throw or run away: cycles, depth and size are bounded", () => {
  const cyclic: Record<string, unknown> = { name: "a" };
  cyclic.self = cyclic;
  assert.doesNotThrow(() => scrubDeep(cyclic));
  let deep: Record<string, unknown> = { leaf: "jane.doe@corp.example" };
  for (let i = 0; i < 50; i++) deep = { next: deep };
  assert.deepEqual(leaks(scrubDeep(deep)), []);
  const wide = Object.fromEntries(Array.from({ length: 20_000 }, (_, i) => [`k${i}`, "jane.doe@corp.example"]));
  const out = scrubDeep(wide);
  assert.ok(Object.keys(out).length < 6000);
  assert.deepEqual(leaks(out), []);
  assert.equal(scrubString("x".repeat(100_000)).length, 8192);
  for (const odd of [null, undefined, 5, true, Symbol.iterator, () => 1, new Date(0), Buffer.from("a")]) assert.doesNotThrow(() => scrubDeep(odd));
});

test("a log line and a span are scrubbed the same way", () => {
  const log = scrubLog({ level: "error", message: "reset mail to jane.doe@corp.example failed: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", attributes: { "user.email": "jane.doe@corp.example", route: "/api/auth/reset", n: 2 } });
  assert.deepEqual(leaks(log), []);
  assert.equal(log.level, "error");
  assert.deepEqual(log.attributes, { "user.email": REDACTED, route: "/api/auth/reset", n: 2 });
  const span = scrubSpan({ span_id: "ab12", trace_id: "cd34", start_timestamp: 1.5, name: "GET /api/users/jane.doe@corp.example", attributes: { "http.route": "/api/users/:id", "http.request.header.cookie": "session=abc123sessiontoken", "url.query": "token=reset-token-zzz999" } });
  assert.deepEqual(leaks(span), []);
  assert.deepEqual([span.span_id, span.trace_id, span.start_timestamp], ["ab12", "cd34", 1.5], "ids and times are untouched");
  assert.equal(span.attributes["http.route"], "/api/users/:id");
});

test("the scrubber is pure: it imports nothing and touches no I/O", () => {
  const src = fs.readFileSync(path.join(here, "sentryScrub.ts"), "utf8");
  assert.ok(!/^import /m.test(src));
  assert.ok(!/\bfetch\(|require\(|process\.|console\./.test(src));
});
