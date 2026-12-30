// The names opened one after another on the Everything Graph, so that a step
// can be taken back on the page itself (the address stays #/data/graph).
export interface GraphStop { /** what was asked for: an id, or the words typed */ entity: string; label: string }

export const GRAPH_TRAIL_MAX = 20;

/** Opening the name that is already open is not a step. */
export function stepTo(trail: readonly GraphStop[], stop: GraphStop): GraphStop[] {
  const last = trail[trail.length - 1];
  const base = last?.entity === stop.entity ? trail.slice(0, -1) : trail;
  return [...base, stop].slice(-GRAPH_TRAIL_MAX);
}

/** The answer's own id and name take the place of the words that found it. */
export function nameLast(trail: readonly GraphStop[], found: GraphStop): GraphStop[] {
  const last = trail[trail.length - 1];
  if (!last || (last.entity === found.entity && last.label === found.label)) return trail as GraphStop[];
  const before = trail.slice(0, -1);
  // the same name reached by typing it again is one step, not two
  return before[before.length - 1]?.entity === found.entity ? [...before.slice(0, -1), found] : [...before, found];
}

export const stepBack = (trail: readonly GraphStop[]): GraphStop[] => trail.slice(0, -1);

/** The name one step back, or null on the first one. */
export const previousStop = (trail: readonly GraphStop[]): GraphStop | null => trail[trail.length - 2] ?? null;

export interface KeptGraph { trail: GraphStop[]; hops: number }
export function asGraph(v: unknown): KeptGraph | null {
  const o = (v ?? {}) as { trail?: unknown; hops?: unknown };
  if (!Array.isArray(o.trail)) return null;
  const text = (x: unknown): x is string => typeof x === "string" && x !== "" && x.length <= 200;
  const trail = o.trail.filter((s): s is GraphStop => !!s && text((s as GraphStop).entity) && text((s as GraphStop).label))
    .map(({ entity, label }) => ({ entity, label })).slice(-GRAPH_TRAIL_MAX);
  return trail.length ? { trail, hops: o.hops === 2 || o.hops === 3 ? o.hops : 1 } : null;
}
