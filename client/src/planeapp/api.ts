// Every request the app makes goes to the site's own read-only endpoints.
export class ApiError extends Error { constructor(public status: number, m: string) { super(m); } }
/** an answer is whatever the server sent: read it through record() and list() */
export type Fetcher = (path: string, signal?: AbortSignal) => Promise<unknown>;
export const record = (v: unknown): Record<string, unknown> => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
export const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);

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
/** ends the pass this phone got from the Flight Department app (server/planePass.ts) */
export const httpLeave = async (): Promise<void> => { const r = await fetch("/api/planeapp/leave", { method: "POST" }); if (!r.ok) throw new ApiError(r.status, `HTTP ${r.status}`); };
/** the one thing the page can change: the owner's own list of saved planes. The server
 *  refuses it to anyone who isn't signed in as the owner. */
export type Saver = (reg: string, saved: boolean) => Promise<void>;
export const httpSave: Saver = async (reg, saved) => {
  const r = await fetch(`/api/data/aircraft/tracked/${encodeURIComponent(reg)}`, { method: saved ? "POST" : "DELETE", headers: { accept: "application/json" } });
  if (!r.ok) throw new ApiError(r.status, `HTTP ${r.status}`);
};
