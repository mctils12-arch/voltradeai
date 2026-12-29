// LARGE METEORS (NASA/JPL CNEOS fireballs) — archiver + snapshot for the
// /data "Large meteors (NASA)" layer (human-approved mockup 2026-08-13:
// plain naming, direction streaks where NASA publishes the velocity
// vector, viewer-local times, per-event coverage links).
//
// SOURCE: https://ssd-api.jpl.nasa.gov/fireball.api (US Government sensors,
// public domain). Bolides — big meteors that exploded in the atmosphere —
// published AFTER the fact, a few dozen per year worldwide. RAW overlay
// (no predictive claim, source attributed) per the RAW-vs-SIGNALS rule.
//
// ACCUMULATION (BUILD-FIRST rule 2): the API serves history, but our store
// merges every poll into a volume-persisted archive anyway — independence
// from upstream availability costs one small JSON file, and the store is
// the layer's serving path (the API is polled 4×/day, never per-request).
//
// DIRECTION: CNEOS publishes the pre-entry velocity vector (vx,vy,vz, km/s,
// geocentric Earth-fixed) for roughly half the events. The ground-track
// heading is the projection of that vector onto the local east/north axes
// at the event point. Events without a vector get NO heading — the client
// draws no streak for them (never an invented direction).
//
// ENTRY ANGLE (Map Master Prompt 19.5 step 5, open_questions mb1, 2026-12-28):
// the same vector's local vertical component gives the angle the meteor came
// in at, below the horizon (`ent`, deg; positive = descending, as a meteor
// must). It is kept SIGNED, with the vector's own speed (`vsp`), so the client
// can refuse a vector that contradicts itself (on the live catalogue 5 of 363
// point upward and 7 disagree with the published speed by more than 1 km/s,
// the 2018 Bering Sea event among them) instead of drawing it. Gate-1 data
// check (2026-12-28, 363 vectors): 9/16/27/24/15/7% across 15° bins from
// grazing to vertical, median 43°, the sin(2θ) shape random arrival
// directions give (7/18/25/25/18/7%, median 45°).
// research/meteor_entry_check_2026-12-28.md.

import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";

// No row limit (2026-12-28): the whole catalogue (~1,000 rows, ~80 KB) comes
// back each poll, so every archived event's derived fields (ent, vsp) are
// re-derived from NASA's own numbers, not only the newest 500 rows'.
export const METEORS_URL = "https://ssd-api.jpl.nasa.gov/fireball.api?vel-comp=true";
export const METEORS_POLL_MS = 6 * 3_600_000; // 4×/day — events land ~weekly
/** newest-event age above which the layer must label itself quiet, not
 *  broken (events are sparse: 30 days without one is NORMAL). */
export const METEORS_QUIET_AFTER_DAYS = 60;

export interface MeteorEvent {
  /** unix seconds of peak brightness (CNEOS date, UTC). */
  t: number;
  date: string;          // "YYYY-MM-DD hh:mm:ss" UTC, verbatim from CNEOS
  la: number;
  lo: number;
  /** total radiated (flash) energy, 1e10 J, as published. */
  e: number;
  /** impact (blast) energy, kt TNT, as published. */
  imp: number;
  /** peak-brightness altitude km, or null when not published. */
  alt: number | null;
  /** entry speed km/s, or null when not published. */
  vel: number | null;
  /** ground-track heading degrees (direction of travel), or null when the
   *  velocity vector wasn't published — no streak then. */
  hdg: number | null;
  /** entry angle below the horizon, degrees (positive = descending), from the
   *  same vector; null when no vector. Rows archived before 2026-12-28 lack
   *  the field until the next poll re-derives it (read absent as null). */
  ent?: number | null;
  /** the vector's own speed, km/s, so the client can check it against `vel`. */
  vsp?: number | null;
}

/** Entry angle below the local horizon (deg; +90 = straight down; negative =
 *  the vector points UP, which no arriving meteor does) from the geocentric
 *  Earth-fixed velocity at (laDeg, loDeg): asin(-v_up / |v|). NaN for a zero vector. */
export function entryAngle(
  vx: number, vy: number, vz: number, laDeg: number, loDeg: number,
): number {
  const lam = (loDeg * Math.PI) / 180;
  const phi = (laDeg * Math.PI) / 180;
  const vu = Math.cos(phi) * Math.cos(lam) * vx + Math.cos(phi) * Math.sin(lam) * vy + Math.sin(phi) * vz;
  const sp = Math.hypot(vx, vy, vz);
  if (!(sp > 0)) return NaN;
  return (Math.asin(Math.max(-1, Math.min(1, -vu / sp))) * 180) / Math.PI;
}

/** Ground-track heading (deg, 0=N, 90=E) from the geocentric Earth-fixed
 *  velocity components at (laDeg, loDeg): project v onto local east/north. */
export function groundHeading(
  vx: number, vy: number, vz: number, laDeg: number, loDeg: number,
): number {
  const lam = (loDeg * Math.PI) / 180;
  const phi = (laDeg * Math.PI) / 180;
  const ve = -Math.sin(lam) * vx + Math.cos(lam) * vy;
  const vn = -Math.sin(phi) * Math.cos(lam) * vx - Math.sin(phi) * Math.sin(lam) * vy + Math.cos(phi) * vz;
  return ((Math.atan2(ve, vn) * 180) / Math.PI + 360) % 360;
}

/** Parse the CNEOS payload (fields-array format) into events. Rows without
 *  coordinates are dropped (they exist — energy-only detections); every
 *  other missing field stays null, never invented. */
export function parseFireballs(json: any): MeteorEvent[] {
  const fields: string[] = Array.isArray(json?.fields) ? json.fields : [];
  const rows: any[] = Array.isArray(json?.data) ? json.data : [];
  if (!fields.length || !rows.length) return [];
  const out: MeteorEvent[] = [];
  for (const row of rows) {
    const r: Record<string, any> = {};
    fields.forEach((f, i) => { r[f] = row[i]; });
    if (r.lat == null || r.lon == null || !r.date) continue;
    const la = Number(r.lat) * (r["lat-dir"] === "S" ? -1 : 1);
    const lo = Number(r.lon) * (r["lon-dir"] === "W" ? -1 : 1);
    if (!Number.isFinite(la) || !Number.isFinite(lo)) continue;
    const tMs = Date.parse(String(r.date).replace(" ", "T") + "Z");
    if (!Number.isFinite(tMs)) continue;
    let hdg: number | null = null;
    let ent: number | null = null;
    let vsp: number | null = null;
    if (r.vx != null && r.vy != null && r.vz != null) {
      const vx = Number(r.vx), vy = Number(r.vy), vz = Number(r.vz);
      if (Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)) {
        hdg = Math.round(groundHeading(vx, vy, vz, la, lo) * 10) / 10;
        const a = entryAngle(vx, vy, vz, la, lo);
        if (Number.isFinite(a)) {
          ent = Math.round(a * 10) / 10;
          vsp = Math.round(Math.hypot(vx, vy, vz) * 100) / 100;
        }
      }
    }
    out.push({
      t: Math.floor(tMs / 1000),
      date: String(r.date),
      la, lo,
      e: Number(r.energy) || 0,
      imp: Number(r["impact-e"]) || 0,
      alt: r.alt != null && Number.isFinite(Number(r.alt)) ? Number(r.alt) : null,
      vel: r.vel != null && Number.isFinite(Number(r.vel)) ? Number(r.vel) : null,
      hdg,
      ent,
      vsp,
    });
  }
  out.sort((a, b) => b.t - a.t);
  return out;
}

/** date+position identifies a physical event across polls. */
export const eventKey = (e: MeteorEvent): string => `${e.date}|${e.la}|${e.lo}`;

/** Merge fresh events into the store (newer poll wins on key collision —
 *  CNEOS occasionally revises energies). Sorted newest-first. */
export function mergeEvents(existing: MeteorEvent[], fresh: MeteorEvent[]): MeteorEvent[] {
  const byKey = new Map<string, MeteorEvent>();
  for (const e of existing) byKey.set(eventKey(e), e);
  for (const e of fresh) byKey.set(eventKey(e), e);
  return Array.from(byKey.values()).sort((a, b) => b.t - a.t);
}

export function storePath(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "meteors.json");
}

export function loadStore(baseDir?: string): MeteorEvent[] {
  try {
    const d = JSON.parse(fs.readFileSync(storePath(baseDir), "utf-8"));
    return Array.isArray(d?.events) ? d.events : [];
  } catch { return []; }
}

export function saveStore(events: MeteorEvent[], baseDir?: string): void {
  const p = storePath(baseDir);
  try {
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, JSON.stringify({ saved_at: Date.now(), events }));
  } catch (e: any) {
    console.error("[meteors] save:", e?.message || e);
  }
}

export interface MeteorsSnapshot {
  events: MeteorEvent[];
  fetched_at: number | null;   // unix ms of the last successful poll
  last_error: string | null;
  with_direction: number;
}

/** Boot the poller. Store-first: serves the archived events immediately
 *  even if the first poll fails (Freshness Law: cached state first). */
export function startMeteorsPoller(deps: {
  fetchImpl: typeof fetch;
  baseDir?: string;
  onCycle?: (count: number) => void;
}): { getSnapshot: () => MeteorsSnapshot; stop: () => void } {
  let events = loadStore(deps.baseDir);
  let fetchedAt: number | null = null;
  let lastError: string | null = null;
  let stopped = false;
  const tick = async () => {
    if (stopped) return;
    try {
      const res = await deps.fetchImpl(METEORS_URL, {
        headers: { "User-Agent": "voltradeai-datacore/1.0 (mctils12@gmail.com)" },
        signal: AbortSignal.timeout(30000) as any,
      });
      if (!res.ok) throw new Error(`CNEOS ${res.status}`);
      const fresh = parseFireballs(await res.json());
      if (fresh.length) {
        events = mergeEvents(events, fresh);
        saveStore(events, deps.baseDir);
      }
      fetchedAt = Date.now();
      lastError = null;
      deps.onCycle?.(events.length);
    } catch (e: any) {
      lastError = String(e?.message || e);
      console.error("[meteors] poll:", lastError);
    }
  };
  const timer = setInterval(() => { void tick(); }, METEORS_POLL_MS);
  (timer as any).unref?.();
  void tick();
  return {
    getSnapshot: () => ({
      events,
      fetched_at: fetchedAt,
      last_error: lastError,
      with_direction: events.filter((e) => e.hdg != null).length,
    }),
    stop: () => { stopped = true; clearInterval(timer); },
  };
}
