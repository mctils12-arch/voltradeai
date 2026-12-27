// Every request the app makes goes to the site's own read-only endpoints.
export class ApiError extends Error { constructor(public status: number, m: string) { super(m); } }
export type Fetcher = (path: string, signal?: AbortSignal) => Promise<any>;

/** base: the site's address, for a worker that has no page address of its own */
export const httpGetFrom = (base: string): Fetcher => async (path, signal) => {
  const ac = new AbortController();
  const stop = () => ac.abort();
  signal?.addEventListener("abort", stop, { once: true });
  const timer = setTimeout(stop, 30_000);
  try {
    const r = await fetch(base + path, { signal: ac.signal, headers: { accept: "application/json" } });
    if (!r.ok) throw new ApiError(r.status, `HTTP ${r.status}`);
    return await r.json();
  } finally { clearTimeout(timer); signal?.removeEventListener("abort", stop); }
};
export const httpGet: Fetcher = httpGetFrom("");
