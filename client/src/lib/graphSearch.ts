// The Everything Graph page's search. The server answers four ways, and each
// needs its own words: found, no such name (404), still building the graph
// after a restart (200 with warming_up), and a failure. Before 2026-12-27 a
// search during the build showed nothing at all.

export interface GraphRequest { entity: string; hops: number }
export type GraphAnswer<T> =
  | { state: "found"; result: T }
  | { state: "warming" }
  | { state: "missing" }
  | { state: "error" };

export async function lookupEntity<T extends object>(q: GraphRequest, get: typeof fetch = fetch): Promise<GraphAnswer<T>> {
  try {
    const r = await get(`/api/data/graph?entity=${encodeURIComponent(q.entity)}&hops=${q.hops}`);
    if (r.status === 404) return { state: "missing" };
    if (!r.ok) return { state: "error" };
    const d = (await r.json()) as T & { warming_up?: boolean; nodes?: unknown };
    if (d.warming_up) return { state: "warming" };
    return Array.isArray(d.nodes) ? { state: "found", result: d } : { state: "error" };
  } catch {
    return { state: "error" };
  }
}

/** What to ask for when Search is pressed. After a click on a connection the
 *  box shows its name, but the server knows it by id, so the id is sent as
 *  long as the name was not edited. */
export function searchTerm(typed: string, opened: { id: string; label: string } | null): string {
  const t = typed.trim();
  return opened && t === opened.label.trim() ? opened.id : t;
}
