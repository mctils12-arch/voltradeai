// The browser's run-time settings (GET /api/client-config, server/clientConfig.ts).
// The client is built with no build-time variables, so a key set on the server
// reaches the page only through this one public route. Asked for once per tab.

export interface ClientConfig {
  sentry_dsn_web: string | null;
  posthog_key: string | null;
  posthog_host: string | null;
  release: string;
}

export const EMPTY_CLIENT_CONFIG: ClientConfig = { sentry_dsn_web: null, posthog_key: null, posthog_host: null, release: "" };

const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);

/** Whatever the server answered, as a config: a missing or odd field is null, never an error. */
export function parseClientConfig(raw: unknown): ClientConfig {
  const o = raw !== null && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  return { sentry_dsn_web: str(o.sentry_dsn_web), posthog_key: str(o.posthog_key), posthog_host: str(o.posthog_host), release: str(o.release) ?? "" };
}

type FetchLike = (url: string, init?: { credentials?: "omit" }) => Promise<{ ok: boolean; json(): Promise<unknown> }>;

let pending: Promise<ClientConfig> | null = null;

/** The config, fetched once. Any failure reads as "nothing configured": monitoring must never break a page. */
export function fetchClientConfig(fetchFn?: FetchLike): Promise<ClientConfig> {
  if (!pending) {
    const f: FetchLike = fetchFn ?? ((url, init) => fetch(url, init));
    pending = f("/api/client-config", { credentials: "omit" })
      .then((r) => (r.ok ? r.json() : null))
      .then(parseClientConfig)
      .catch(() => ({ ...EMPTY_CLIENT_CONFIG }));
  }
  return pending;
}

/** test hook */
export function _resetClientConfig(): void {
  pending = null;
}
