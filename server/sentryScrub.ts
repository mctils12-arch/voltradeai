/**
 * sentryScrub.ts — what may NOT leave this server inside an error report, a
 * trace span or a log line (owner + lead directive 2026-12-06: "no cookies, no
 * Authorization or x-diag-token headers, no request bodies, no query strings
 * containing tokens, no user emails").
 *
 * It is the second of two fences. The first is in sentryServer.ts: the SDK is
 * told to collect none of these (no request data, no user, no headers, no
 * bodies, no local variables) and is never handed a request object. This
 * module runs on everything the SDK is about to send regardless, so a later
 * change to either side cannot open the fence alone.
 *
 * WHAT IT DOES TO AN EVENT:
 *   - `user` is removed whole;
 *   - `request` keeps only its method and its path: cookies, headers, body,
 *     query string and environment are removed, not filtered;
 *   - every string anywhere in what is left (message, exception text, stack
 *     frame text, breadcrumbs, tags, extra, contexts) has e-mail addresses,
 *     bearer / basic credentials, Stripe-shaped keys and `token=...`-style
 *     pairs replaced;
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

/** One string with every credential-shaped or personal part replaced. */
export function scrubString(s: string): string {
  const cut = s.length > MAX_STRING ? s.slice(0, MAX_STRING) : s;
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

interface EventLike { user?: unknown; request?: unknown; [k: string]: unknown }

/** An error or transaction event, ready to send. Returns a new object. */
export function scrubEvent<T extends EventLike>(event: T): T {
  const { user: _user, request, ...rest } = event;
  const out = scrubDeep(rest) as Record<string, unknown>;
  const req = request !== null && typeof request === "object" ? (request as Record<string, unknown>) : null;
  if (req) {
    const kept: Record<string, string> = {};
    if (typeof req.method === "string") kept.method = req.method.slice(0, 16);
    if (typeof req.url === "string") kept.url = scrubUrlToPath(req.url);
    out.request = kept;
  }
  return out as T;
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
