// fleetGroupNav.ts — the answer of GET /api/data/aircraft/group, turned into
// "where to fly" and the words the airline control shows (2026-12-10,
// "Take me there" on an airline). Pure except fetchFleetGroup.

import { clusterFleet, clusterZoom, type FleetCluster } from "./fleetClusters";

export interface FleetGroupAnswer {
  at: number;
  prefix: string;
  snapshot: { rows: number; last_ingest_at: string | null; age_s: number | null; state: "live" | "old" | "empty"; note: string | null };
  matched: number;
  left_out_stale: number;
  max_position_age_s: number;
  matched_fresh: number;
  returned: number;
  cap: number;
  sampled: boolean;
  sources: Record<string, number>;
  fields: string[];
  rows: Array<[number, number, string, number]>;
}

export async function fetchFleetGroup(
  prefix: string, opts: { fetchImpl?: typeof fetch; signal?: AbortSignal } = {},
): Promise<FleetGroupAnswer | null> {
  const f = opts.fetchImpl ?? ((...a: Parameters<typeof fetch>) => fetch(...a));
  try {
    const r = await f(`/api/data/aircraft/group?prefix=${encodeURIComponent(prefix)}`, { signal: opts.signal });
    if (!r.ok) return null;
    const d = (await r.json()) as FleetGroupAnswer | null;
    return d && Array.isArray(d.rows) && d.snapshot ? d : null;
  } catch (e) {
    if ((e as { name?: string })?.name !== "AbortError") console.warn("[fleet-group] lookup failed:", e instanceof Error ? e.message : e);
    return null; // the control words "could not be read"; a lookup never throws
  }
}

// ONE REQUEST, ONE CAMERA MOVE (2026-12-11). Two airline controls can be
// mounted at once (the Legend's, hidden but mounted, and the search sheet's),
// and both see the same pick. They share one in-flight request per prefix:
// the request is aborted only when every control waiting on it has aborted.
// The answer object they both receive is flown to once: the first control to
// claim it moves the camera, the other only shows the count.

interface Inflight { p: Promise<FleetGroupAnswer | null>; ac: AbortController; users: number }
const inflight = new Map<string, Inflight>();

/** fetchFleetGroup, shared by every caller asking for the same prefix while
 *  a request for it is in flight. Each caller's signal releases only its
 *  own share. */
export function fetchFleetGroupShared(
  prefix: string, opts: { fetchImpl?: typeof fetch; signal?: AbortSignal } = {},
): Promise<FleetGroupAnswer | null> {
  let e = inflight.get(prefix);
  if (!e) {
    const ac = new AbortController();
    const entry: Inflight = { ac, users: 0, p: Promise.resolve(null) };
    entry.p = fetchFleetGroup(prefix, { fetchImpl: opts.fetchImpl, signal: ac.signal }).finally(() => {
      if (inflight.get(prefix) === entry) inflight.delete(prefix);
    });
    inflight.set(prefix, entry);
    e = entry;
  }
  const mine = e;
  mine.users++;
  opts.signal?.addEventListener("abort", () => {
    mine.users--;
    if (mine.users <= 0) {
      mine.ac.abort();
      if (inflight.get(prefix) === mine) inflight.delete(prefix);
    }
  }, { once: true });
  return mine.p;
}

const flownAnswers = new WeakSet<object>();
/** True for the first caller to claim this answer: that caller moves the
 *  camera; every later caller with the same answer object does not. */
export function claimFleetFly(answer: object): boolean {
  if (flownAnswers.has(answer)) return false;
  flownAnswers.add(answer);
  return true;
}

export interface FleetNav {
  prefix: string;
  clusters: FleetCluster[];
  answer: FleetGroupAnswer;
}

export function buildFleetNav(answer: FleetGroupAnswer): FleetNav {
  const pts = answer.rows.map((r) => ({ lon: r[0], lat: r[1] }));
  return { prefix: answer.prefix, clusters: clusterFleet(pts), answer };
}

export interface FlyTarget { lon: number; lat: number; zoom: number }

export function flyTargetOf(nav: FleetNav, index: number, minPx: number): FlyTarget | null {
  const c = nav.clusters[index];
  if (!c) return null;
  return { lon: c.center.lon, lat: c.center.lat, zoom: clusterZoom(c, minPx) };
}

const n = (x: number) => x.toLocaleString("en-US");

function ageWords(s: number | null): string {
  if (s == null) return "age unknown";
  if (s < 90) return `${s} s old`;
  if (s < 5400) return `${Math.round(s / 60)} min old`;
  return `${Math.round(s / 3600)} h old`;
}

/** WHEN THE CAMERA MAY MOVE (lead review 2026-12-10). The control lives in
 *  the Legend, which unmounts and mounts again (Legend closed and reopened,
 *  the aircraft layer toggled, the Moon view entered and left) while an
 *  airline stays picked. Mounting is not a pick: only a prefix that CHANGED
 *  while the control was on screen flies the camera. A control that mounted
 *  on an airline already picked shows the count and a "Take me there" button
 *  instead, so the view the user left is never moved for them. */
export function isUsersPick(prefixAtMount: string | null, prefix: string | null, changedSinceMount: boolean): boolean {
  return !!prefix && (changedSinceMount || prefix !== prefixAtMount);
}

export interface FleetStep { index: number; flown: boolean }
/** The control's button: the first tap of a control that has not moved the
 *  camera yet goes to the cluster it SHOWS; after that each tap steps on. */
export function nextFleetStep(s: FleetStep, clusterCount: number): FleetStep {
  if (clusterCount <= 0) return s;
  if (!s.flown) return { index: s.index, flown: true };
  return { index: (s.index + 1) % clusterCount, flown: true };
}
/** The button's words; null when there is nothing for it to do. */
export function fleetStepWords(s: FleetStep, clusterCount: number): string | null {
  if (clusterCount <= 0) return null;
  if (!s.flown) return "Take me there ›";
  return clusterCount > 1 ? "Next cluster ›" : null;
}

/** "2 of 5 · 14 planes" */
export function clusterLabel(nav: FleetNav, index: number): string {
  const c = nav.clusters[index];
  if (!c) return "";
  return `${index + 1} of ${nav.clusters.length} · ${n(c.count)} plane${c.count === 1 ? "" : "s"}`;
}

/** The line under the control: what the answer covers, honestly. */
export function fleetNote(nav: FleetNav): string {
  const a = nav.answer;
  const snap = `worldwide snapshot ${ageWords(a.snapshot.age_s)}, ${n(a.snapshot.rows)} planes held`;
  if (a.snapshot.state === "empty") return a.snapshot.note ?? `No worldwide snapshot is held right now; nothing was fetched.`;
  if (!a.matched_fresh) {
    const stale = a.left_out_stale ? ` (${n(a.left_out_stale)} with a position over ${Math.round(a.max_position_age_s / 60)} min old left out)` : "";
    return `No ${a.prefix}* callsigns with a current position in the ${snap}${stale}.`;
  }
  const parts = [
    `${n(a.matched_fresh)} ${a.prefix}* callsigns the server can see now (${snap}) — not the whole fleet`,
  ];
  if (a.left_out_stale) parts.push(`${n(a.left_out_stale)} left out: position over ${Math.round(a.max_position_age_s / 60)} min old`);
  if (a.sampled) parts.push(`clusters from an even sample of ${n(a.returned)}`);
  if (a.snapshot.state === "old" && a.snapshot.note) parts.push(a.snapshot.note);
  return parts.join("; ");
}
