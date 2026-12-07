// The browser's run-time config route (server/clientConfig.ts). It is public,
// so the test that matters is the first one: the exact set of keys it may
// return. Adding a key means changing that assertion on purpose.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import express from "express";
import { CLIENT_CONFIG_KEYS, clientConfig, registerClientConfig } from "./clientConfig";
import { buildCsp } from "./securityHeaders";
import pkg from "../package.json";

const here = path.dirname(fileURLToPath(import.meta.url));
const DSN = "https://0123456789abcdef0123456789abcdef@o4500000000000000.ingest.us.sentry.io/4500000000000001";
const PH_KEY = "phc_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcdefg";

// an environment holding every kind of secret this server reads, to prove none of it can ride along
const LOADED_ENV = {
  SENTRY_DSN_WEB: DSN, POSTHOG_KEY: PH_KEY, POSTHOG_HOST: "https://us.i.posthog.com",
  SENTRY_DSN_SERVER: "https://ffffffffffffffffffffffffffffffff@o4500000000000000.ingest.us.sentry.io/4500000000000002",
  STRIPE_SECRET_KEY: "sk_test_synthetic_not_a_real_key", STRIPE_WEBHOOK_SECRET: "whsec_synthetic_not_a_real_secret",
  DIAG_TOKEN: "diag-token-synthetic-0123456789", ADMIN_STATS_TOKEN: "admin-token-synthetic", AGENTMAIL_API_KEY: "am_synthetic_key",
  ALPACA_KEY: "alpaca-key-synthetic", ALPACA_SECRET: "alpaca-secret-synthetic", OWNER_EMAIL: "owner@corp.example", RESEND_KEY: "re_synthetic",
};

test("the route returns exactly four keys, whatever the environment holds", () => {
  assert.deepEqual([...CLIENT_CONFIG_KEYS], ["sentry_dsn_web", "posthog_key", "posthog_host", "release"]);
  for (const env of [{}, LOADED_ENV, { ...LOADED_ENV, SENTRY_DSN_WEB: undefined }]) {
    assert.deepEqual(Object.keys(clientConfig(env)).sort(), ["posthog_host", "posthog_key", "release", "sentry_dsn_web"],
      "adding a key to a public route is a deliberate change: update this assertion and say why");
  }
});

test("it serves the three browser values and the release, and nothing else from the environment", () => {
  const cfg = clientConfig(LOADED_ENV);
  assert.deepEqual(cfg, { sentry_dsn_web: DSN, posthog_key: PH_KEY, posthog_host: "https://us.i.posthog.com", release: pkg.version });
  const body = JSON.stringify(cfg);
  for (const [name, value] of Object.entries(LOADED_ENV)) {
    if (["SENTRY_DSN_WEB", "POSTHOG_KEY", "POSTHOG_HOST"].includes(name)) continue;
    assert.ok(!body.includes(value), `${name} must never be served`);
  }
  assert.deepEqual(clientConfig({}), { sentry_dsn_web: null, posthog_key: null, posthog_host: null, release: pkg.version });
});

test("a value that is not shaped like the public identifier it should be is not echoed", () => {
  const served = (env: Record<string, string>) => { const c = clientConfig(env); return [c.sentry_dsn_web, c.posthog_key, c.posthog_host]; };
  // secrets pasted into the wrong variable
  assert.deepEqual(served({ SENTRY_DSN_WEB: "sk_test_synthetic_not_a_real_key", POSTHOG_KEY: "phx_PersonalApiKeySecret0123456789abcdef", POSTHOG_HOST: "whsec_synthetic" }), [null, null, null]);
  // a DSN must be https, carry a key and a numeric project, and nothing after it
  for (const bad of ["http://key12345@o1.ingest.sentry.io/1", "https://o1.ingest.sentry.io/1", "https://key12345@o1.ingest.sentry.io/abc",
    "https://key12345:secretpart@o1.ingest.sentry.io/1", "https://key12345@o1.ingest.sentry.io/1?x=1", "javascript:alert(1)", "x".repeat(400)]) {
    assert.equal(clientConfig({ SENTRY_DSN_WEB: bad }).sentry_dsn_web, null, bad.slice(0, 50));
  }
  // a host must be a bare https origin
  for (const bad of ["http://us.i.posthog.com", "https://us.i.posthog.com/path", "https://user:pw@us.i.posthog.com", "us.i.posthog.com", "https://us.i.posthog.com?x=1"]) {
    assert.equal(clientConfig({ POSTHOG_HOST: bad }).posthog_host, null, bad);
  }
  assert.equal(clientConfig({ SENTRY_DSN_WEB: `  ${DSN}  ` }).sentry_dsn_web, DSN, "surrounding space is trimmed");
});

test("GET /api/client-config answers the same four keys over HTTP, cacheable, with no cookie needed", async () => {
  const app = express();
  registerClientConfig(app, LOADED_ENV);
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  try {
    const res = await fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}/api/client-config`);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("cache-control"), "public, max-age=300");
    const body = (await res.json()) as Record<string, unknown>;
    assert.deepEqual(Object.keys(body).sort(), ["posthog_host", "posthog_key", "release", "sentry_dsn_web"]);
    assert.equal(body.sentry_dsn_web, DSN);
  } finally {
    await new Promise<void>((r) => server.close(() => r()));
  }
});

test("source: the module reads three variables and imports no other server module", () => {
  const src = fs.readFileSync(path.join(here, "clientConfig.ts"), "utf8");
  const read = [...new Set([...src.matchAll(/\benv\.([A-Z][A-Z0-9_]+)/g)].map((m) => m[1]))].sort();
  assert.deepEqual(read, ["POSTHOG_HOST", "POSTHOG_KEY", "SENTRY_DSN_WEB"]);
  assert.deepEqual([...src.matchAll(/^import .* from "([^"]+)";$/gm)].map((m) => m[1]), ["../package.json"]);
  const index = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  assert.ok(index.includes("registerClientConfig(app);"));
  assert.ok(index.indexOf("registerClientConfig(app);") < index.indexOf("await registerRoutes("), "registered before the SPA catch-all");
});

test("the content security policy already lets the browser reach its monitoring hosts", () => {
  // No CSP change was needed for Sentry or PostHog: connect-src allows any
  // https origin, and the replay's compression worker is a blob: worker. If
  // either is ever narrowed, this fails: add the monitoring origins by name
  // in the same change (the DSN's host, and POSTHOG_HOST).
  const csp = buildCsp();
  const directive = (name: string): string[] => (csp.split("; ").find((d) => d.startsWith(`${name} `)) || "").split(" ").slice(1);
  assert.ok(directive("connect-src").includes("https:"), "the Sentry ingest origin and the PostHog host are https origins");
  assert.ok(directive("worker-src").includes("blob:"), "the replay compresses in a blob: worker");
});
