// What a person reads when a request fails (2026-12-27, moved out of
// pages/apikeys.tsx). apiRequest() throws "<status>: <body>", so showing
// error.message printed `500: {"error":"..."}` on the page.

const STATUS_PREFIX = /^\d{3}: ?/;
const TRANSPORT = /^timeout:|failed to fetch|networkerror|load failed|network request failed|unexpected token|JSON/i;

/** The server's own sentence when the body carries one, a message the page
 *  threw itself, else `fallback`. Never a status code, JSON, HTML or a browser
 *  network error. */
export function extractErrorMessage(err: unknown, fallback: string): string {
  const raw = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  if (!STATUS_PREFIX.test(raw)) {
    return raw && !TRANSPORT.test(raw) ? raw : fallback;
  }
  let body: unknown;
  try {
    body = JSON.parse(raw.replace(STATUS_PREFIX, ""));
  } catch {
    return fallback; // an HTML error page or plain proxy text
  }
  const text = body && typeof body === "object" ? (body as { error?: unknown }).error : null;
  return typeof text === "string" && text.trim() && !/^\s*[{[<]/.test(text) ? text : fallback;
}
