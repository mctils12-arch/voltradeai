/**
 * clientConfig.ts — the few settings the BROWSER needs at run time, served
 * from one public route (lead-approved 2026-12-06).
 *
 * WHY A ROUTE. The client is built inside the Docker image with no build-time
 * variables (the Dockerfile is frozen and the client reads no VITE_ value), so
 * a browser key set in Railway can only reach the page at run time.
 *
 * WHAT IT MAY RETURN: exactly the four keys in CLIENT_CONFIG_KEYS, and nothing
 * else, ever. Three are identifiers that are public by design (they are meant
 * to be shipped to browsers); the fourth is the release number.
 *   sentry_dsn_web  SENTRY_DSN_WEB   the browser project's DSN
 *   posthog_key     POSTHOG_KEY      the PostHog PROJECT key ("phc_...")
 *   posthog_host    POSTHOG_HOST     the PostHog ingestion origin
 *   release         package.json     the server's version
 *
 * EVERYONE CAN READ THIS, so a value is served only if it has the shape of
 * the public identifier it is supposed to be. A secret pasted into one of
 * these variables by mistake (a Stripe key, a PostHog personal key "phx_...",
 * a token) is not echoed: the key reads null. server/clientConfig.test.ts
 * asserts the exact key set, so adding a key is a deliberate, reviewed change.
 *
 * Pure module: the environment is passed in; no other server module is imported.
 */
import { version as pkgVersion } from "../package.json";

type Env = Record<string, string | undefined>;

export const CLIENT_CONFIG_KEYS = ["sentry_dsn_web", "posthog_key", "posthog_host", "release"] as const;

export interface ClientConfig {
  sentry_dsn_web: string | null;
  posthog_key: string | null;
  posthog_host: string | null;
  release: string;
}

/** https://<public key>@<host>/<numeric project id>: a Sentry DSN and nothing more. */
const DSN_RE = /^https:\/\/[a-z0-9]{8,64}@[a-z0-9.-]+\.[a-z]{2,}(?::\d{2,5})?\/\d{1,20}$/i;
/** A PostHog project key. Personal keys ("phx_") are secrets and never match. */
const POSTHOG_KEY_RE = /^phc_[A-Za-z0-9]{20,80}$/;
/** An https origin: no path, query, credentials or fragment. */
const ORIGIN_RE = /^https:\/\/[a-z0-9.-]+\.[a-z]{2,}(?::\d{2,5})?$/i;

const shaped = (raw: string | undefined, re: RegExp): string | null => {
  const v = String(raw || "").trim();
  return v.length <= 300 && re.test(v) ? v : null;
};

export function clientConfig(env: Env = process.env): ClientConfig {
  return {
    sentry_dsn_web: shaped(env.SENTRY_DSN_WEB, DSN_RE),
    posthog_key: shaped(env.POSTHOG_KEY, POSTHOG_KEY_RE),
    posthog_host: shaped(env.POSTHOG_HOST, ORIGIN_RE),
    release: pkgVersion,
  };
}

interface AppLike {
  get(path: string, handler: (req: unknown, res: { set(name: string, value: string): unknown; json(body: unknown): unknown }) => void): unknown;
}

/** GET /api/client-config. Public, cacheable for five minutes: it changes only with a deploy. */
export function registerClientConfig(app: AppLike, env: Env = process.env): void {
  app.get("/api/client-config", (_req, res) => {
    res.set("Cache-Control", "public, max-age=300");
    res.json(clientConfig(env));
  });
}
