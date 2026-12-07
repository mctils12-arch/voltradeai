/**
 * sentryScrub.ts — what may NOT leave this server inside an error report, a
 * trace span or a log line (owner + lead directive 2026-12-06: "no cookies, no
 * Authorization or x-diag-token headers, no request bodies, no query strings
 * containing tokens, no user emails").
 *
 * It is the second of two fences. The first is where the SDK is started
 * (server/sentryServer.ts, client/src/lib/monitoring/sentryBrowser.ts): the
 * SDK is told to collect none of these (no user, no cookies, no bodies, no
 * query strings, no local variables). This module runs on everything the SDK
 * is about to send regardless, so a later change to either side cannot open
 * the fence alone. It lives in shared/ because the server and the browser
 * apply the same rule.
 *
 * WHAT IT DOES TO AN EVENT:
 *   - `user` is removed whole;
 *   - `request` keeps only its method and its path: cookies, headers, body,
 *     query string and environment are removed, not filtered. (The browser
 *     asks to keep one header, User-Agent, and the route after the `#`,
 *     because the app's pages live there; a query on either is still cut.);
 *   - every string anywhere in what is left (message, exception text, stack
 *     frame text, breadcrumbs, tags, extra, contexts) has e-mail addresses,
 *     bearer / basic credentials, Stripe-shaped keys and `token=...`-style
 *     pairs replaced;
 *   - a string that IS a URL (nothing else in it) loses its whole query, on
 *     both sides of a `#`: a search typed into the address, a tail number, a
 *     session id are not for an error report, whatever the parameter is called;
 *   - a value under a key that names a credential (cookie, authorization,
 *     token, secret, password, api key, session, signature, dsn, email) is
 *     replaced whatever it holds.
 *
 * Pure: no imports, no I/O. A scrubber that throws would lose the report, so
 * every walk is bounded and nothing here can throw on odd input.
 */

export const REDACTED = "[redacted]";
export const EMAIL_REDACTED = "[email]";

const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g;
const CREDENTIAL_RE = /\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}/gi;
/** Stripe-shaped secrets (sk_live_, rk_test_, whsec_ ...): recognisable wherever they appear. */
const KEY_SHAPE_RE = /\b(?:(?:sk|rk|pk)_(?:live|test)|whsec)_[A-Za-z0-9]{6,}/g;
/** name=value where the name says the value is a credential, in a query string or anywhere else. */
const SECRET_PAIR_RE = /\b([A-Za-z0-9_.-]*(?:token|secret|password|passwd|signature|session|api[_-]?key|apikey|auth|cookie|dsn)[A-Za-z0-9_.-]*)=([^&\s"'<>),;]+)/gi;
/** Keys whose value is replaced without looking at it. */
const SENSITIVE_KEY_RE = /cookie|authorization|token|secret|passw|api[_-]?key|apikey|session|signature|dsn|e-?mail/i;

const MAX_DEPTH = 8;
const MAX_NODES = 5000;
const MAX_STRING = 8192;

/** A string that is a URL and nothing else: absolute, or a path from the root. */
const WHOLE_URL_RE = /^(?:[a-z][a-z0-9+.-]*:\/\/|\/)\S*$/i;

/** Removes the query from a URL, before and after a `#`; other strings are returned as they are. */
export function dropUrlQuery(s: string): string {
  if (!s.includes("?") || !WHOLE_URL_RE.test(s)) return s;
  return s.split("#").map((part) => part.split("?")[0]).join("#");
}

/** One string with every credential-shaped or personal part replaced. */
export function scrubString(s: string): string {
  const cut = dropUrlQuery(s.length > MAX_STRING ? s.slice(0, MAX_STRING) : s);
  return cut
    .replace(CREDENTIAL_RE, `$1 ${REDACTED}`)
    .replace(KEY_SHAPE_RE, REDACTED)
    .replace(SECRET_PAIR_RE, `$1=${REDACTED}`)
    .replace(EMAIL_RE, EMAIL_REDACTED);
}

/** The path of a URL, scrubbed: no scheme, host, query or fragment. */
export function scrubUrlToPath(url: string): string {
  const noQuery = url.split(/[?#]/)[0];
  const path = noQuery.replace(/^[a-z][a-z0-9+.-]*:\/\/[^/]*/i, "");
  return scrubString(path || "/");
}

function walk(value: unknown, depth: number, budget: { left: number }): unknown {
  if (typeof value === "string") return scrubString(value);
  if (value === null || typeof value !== "object") return value;
  if (depth >= MAX_DEPTH || budget.left <= 0) return REDACTED;
  if (Array.isArray(value)) {
    return value.map((v) => { budget.left -= 1; return walk(v, depth + 1, budget); });
  }
  const proto = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) return value; // Dates, Errors, buffers: the SDK serialises these itself
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    budget.left -= 1;
    if (budget.left <= 0) break;
    out[k] = SENSITIVE_KEY_RE.test(k) && v !== null && v !== undefined && typeof v !== "boolean" ? REDACTED : walk(v, depth + 1, budget);
  }
  return out;
}

/** Any JSON-like value with its strings scrubbed and its credential-named keys blanked. */
export function scrubDeep<T>(value: T): T {
  return walk(value, 0, { left: MAX_NODES }) as T;
}

/** A page address: the path, and the route after `#` when the app routes
 *  there ("/app#/data"). No scheme, host or query, on either side of the `#`. */
export function scrubPageUrl(url: string): string {
  const hashAt = url.indexOf("#");
  const path = scrubUrlToPath(hashAt >= 0 ? url.slice(0, hashAt) : url);
  if (hashAt < 0) return path;
  const route = scrubString(url.slice(hashAt + 1).split("?")[0]);
  return route.startsWith("/") ? `${path}#${route}` : path;
}

interface EventLike { user?: unknown; request?: unknown; [k: string]: unknown }

export interface ScrubEventOptions {
  /** request headers to keep, by exact lower-case name (the browser keeps "user-agent") */
  keepHeaders?: readonly string[];
  /** keep the route after `#` in the request URL (the browser's pages) */
  pageUrl?: boolean;
}

/** An error or transaction event, ready to send. Returns a new object. */
export function scrubEvent<T extends EventLike>(event: T, opts: ScrubEventOptions = {}): T {
  const { user: _user, request, ...rest } = event;
  const out = scrubDeep(rest) as Record<string, unknown>;
  const req = request !== null && typeof request === "object" ? (request as Record<string, unknown>) : null;
  if (req) {
    const kept: Record<string, unknown> = {};
    if (typeof req.method === "string") kept.method = req.method.slice(0, 16);
    if (typeof req.url === "string") kept.url = opts.pageUrl ? scrubPageUrl(req.url) : scrubUrlToPath(req.url);
    const headers = req.headers !== null && typeof req.headers === "object" ? (req.headers as Record<string, unknown>) : null;
    if (headers && opts.keepHeaders?.length) {
      const h: Record<string, string> = {};
      for (const [k, v] of Object.entries(headers)) {
        if (typeof v === "string" && opts.keepHeaders.includes(k.toLowerCase()) && !SENSITIVE_KEY_RE.test(k)) h[k] = scrubString(v);
      }
      if (Object.keys(h).length) kept.headers = h;
    }
    out.request = kept;
  }
  return out as T;
}

/** rrweb's two DOM event kinds. Their text and inputs are masked by the
 *  recorder itself, and they can be megabytes, so they are not walked. Every
 *  other kind (the page's address, navigations, network entries) is small and
 *  is where addresses live. */
const REPLAY_DOM_EVENT_TYPES = new Set([2, 3]);

/** One replay entry, scrubbed unless it is a DOM snapshot. */
export function scrubReplayEntry<T>(entry: T): T {
  const type = entry !== null && typeof entry === "object" ? (entry as { type?: unknown }).type : undefined;
  return typeof type === "number" && REPLAY_DOM_EVENT_TYPES.has(type) ? entry : scrubDeep(entry);
}

/**
 * A replay recording as it is sent uncompressed: one line of JSON (the
 * segment header), a newline, then a JSON array of entries. Returns the same
 * text with every non-DOM entry scrubbed, or null when the text is not that
 * shape (compressed bytes, a format this code does not know): the caller then
 * sends NOTHING rather than something it could not check.
 */
export function scrubReplayRecording(payload: unknown): string | null {
  if (typeof payload !== "string") return null;
  const nl = payload.indexOf("\n");
  if (nl < 0) return null;
  try {
    const entries: unknown = JSON.parse(payload.slice(nl + 1));
    if (!Array.isArray(entries)) return null;
    return `${payload.slice(0, nl)}\n${JSON.stringify(entries.map(scrubReplayEntry))}`;
  } catch {
    return null; // not JSON: unreadable, so unsendable
  }
}

const byteLength = (s: string): number => new TextEncoder().encode(s).length;

/**
 * The last fence, at the transport. Three things reach the wire that no
 * before-send callback sees:
 *   - the envelope's own header repeats the name of the span that started the
 *     trace (`trace.transaction`);
 *   - a replay's summary item (`replay_event`) lists the addresses of the
 *     pages it covers (`urls`), queries included;
 *   - a replay's recording carries the page's full address in its own entries
 *     (the SDK's recording callback is only offered some entry kinds).
 * Returns the envelope with all three scrubbed (new objects), the same
 * envelope when there is nothing to do, or NULL when it holds a recording that
 * could not be read: the caller must then send nothing.
 */
export function scrubEnvelope<E>(envelope: E, opts: ScrubEventOptions = {}): E | null {
  if (!Array.isArray(envelope)) return envelope;
  let changed = false;
  let unreadable = false;
  let header = envelope[0] as Record<string, unknown> | null | undefined;
  const trace = header && typeof header === "object" ? (header.trace as Record<string, unknown> | undefined) : undefined;
  if (header && trace && typeof trace.transaction === "string") {
    header = { ...header, trace: { ...trace, transaction: scrubString(trace.transaction) } };
    changed = true;
  }
  let items = envelope[1] as unknown;
  if (Array.isArray(items)) {
    items = items.map((item: unknown) => {
      if (!Array.isArray(item)) return item;
      const itemHeader = item[0] as Record<string, unknown> | null;
      const payload = item[1] as unknown;
      if (itemHeader && itemHeader.type === "replay_event" && payload !== null && typeof payload === "object" && !ArrayBuffer.isView(payload)) {
        changed = true;
        return [itemHeader, scrubEvent(payload as Record<string, unknown>, opts), ...item.slice(2)];
      }
      if (itemHeader && itemHeader.type === "replay_recording") {
        const clean = scrubReplayRecording(payload);
        if (clean === null) { unreadable = true; return item; }
        changed = true;
        // the item header states the payload's size in bytes; it changes with the text
        return [{ ...itemHeader, length: byteLength(clean) }, clean, ...item.slice(2)];
      }
      return item;
    });
  }
  if (unreadable) return null;
  return changed ? ([header, items, ...envelope.slice(2)] as unknown as E) : envelope;
}

interface LogLike { message: unknown; attributes?: Record<string, unknown>; [k: string]: unknown }

/** A log record: its text and its attributes. */
export function scrubLog<T extends LogLike>(log: T): T {
  return {
    ...log,
    message: typeof log.message === "string" ? scrubString(log.message) : scrubString(String(log.message)),
    ...(log.attributes ? { attributes: scrubDeep(log.attributes) } : {}),
  };
}

interface SpanLike { name: string; attributes?: unknown; [k: string]: unknown }

/** A span: its name and its attributes. Ids and timestamps are left alone. */
export function scrubSpan<T extends SpanLike>(span: T): T {
  return { ...span, name: scrubString(span.name), ...(span.attributes ? { attributes: scrubDeep(span.attributes) } : {}) };
}
