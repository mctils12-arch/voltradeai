// moonTracks: where people walked and drove on the Moon (owner, 2026-12-29: "do we have the tracks on where they went? ...
// so we could display the tracks, almost like we sort of display those ocean buoys"). Mapped routes only, from NASA's own
// archives; nothing here is guessed or joined up. The file (/space/moon/tracks.json, made by scripts/build_moon_tracks.py)
// is asked for once, when the camera first comes low over the Moon with the switch on. Pure but for that one fetch.
import { versioned } from "../fileVersions";
import { MOON_RADIUS_M } from "./moonGlobeMath.ts";

/** How a line was worked out: drawn along the prints seen in pictures from orbit, or from the rover's own navigation. */
export type TrackBasis = "traced" | "navigation";
export interface MoonTrack {
  /** "apollo15-out2": used where a landing site's id is, so it can never be one. */
  id: string;
  /** the landing site it set out from (lunarMissions.ts). */
  site: string; mission: string;
  outing: number; by: "rover" | "foot"; date: string; basis: TrackBasis;
  /** metres along the mapped line itself; where stretches are missing it is less than was covered. */
  lengthM: number;
  /** what the archive has not mapped, in words; empty when the line is whole. */
  gaps: string;
  source: string; sourceUrl: string;
  /** its parts, each a run of [lon, lat, lon, lat ...] in degrees. More than one where the mapped line has gaps. */
  parts: Float64Array[];
}

/** Outings 1, 2 and 3: apart for colour-blind eyes too, and each line carries its number. */
export const TRACK_COLORS: readonly string[] = ["#ffb13d", "#4fc3ff", "#ff6fae"];
export const trackColor = (t: Pick<MoonTrack, "outing">): string => TRACK_COLORS[(t.outing - 1) % TRACK_COLORS.length];
export const trackName = (t: Pick<MoonTrack, "outing" | "by">): string => `${t.by === "rover" ? "Drive" : "Walk"} ${t.outing}`;

const D2R = Math.PI / 180;
/** Metres between two places on the Moon's mean sphere. */
export function moonDistM(lon0: number, lat0: number, lon1: number, lat1: number): number {
  const s = Math.sin(((lat1 - lat0) * D2R) / 2), c = Math.sin(((lon1 - lon0) * D2R) / 2);
  return 2 * MOON_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(s * s + Math.cos(lat0 * D2R) * Math.cos(lat1 * D2R) * c * c)));
}
export function partLengthM(p: ArrayLike<number>): number {
  let m = 0;
  for (let i = 2; i < p.length; i += 2) m += moonDistM(p[i - 2], p[i - 1], p[i], p[i + 1]);
  return m;
}

interface FileTrack extends Omit<MoonTrack, "parts" | "lengthM"> { /** degrees x 1e6: the first point, then steps. */ parts: number[][] }
export function readTracks(file: { tracks: FileTrack[] }): MoonTrack[] {
  return file.tracks.map((t) => {
    const parts = t.parts.map((q) => {
      const out = new Float64Array(q.length);
      let lon = 0, lat = 0;
      for (let i = 0; i + 1 < q.length; i += 2) { lon += q[i]; lat += q[i + 1]; out[i] = lon / 1e6; out[i + 1] = lat / 1e6; }
      return out;
    });
    return { ...t, parts, lengthM: parts.reduce((m, p) => m + partLengthM(p), 0) };
  });
}

/** The middle of a track and how far it reaches from there, metres. */
export function trackSpan(t: Pick<MoonTrack, "parts">): { lon: number; lat: number; reachM: number } {
  let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
  for (const p of t.parts) for (let i = 0; i < p.length; i += 2) { a = Math.min(a, p[i]); b = Math.max(b, p[i]); c = Math.min(c, p[i + 1]); d = Math.max(d, p[i + 1]); }
  const lon = (a + b) / 2, lat = (c + d) / 2;
  return { lon, lat, reachM: moonDistM(lon, lat, b, d) };
}

/** A part with a point at least every `step` metres, so the line can follow the ground between its corners. */
export function fillIn(p: ArrayLike<number>, step: number): number[] {
  const out: number[] = [p[0], p[1]];
  for (let i = 2; i < p.length; i += 2) {
    const n = Math.max(1, Math.ceil(moonDistM(p[i - 2], p[i - 1], p[i], p[i + 1]) / step));
    for (let k = 1; k <= n; k++) out.push(p[i - 2] + ((p[i] - p[i - 2]) * k) / n, p[i - 1] + ((p[i + 1] - p[i - 1]) * k) / n);
  }
  return out;
}

/** Points spread along a track (start and end left out), where its name can stand. */
export function namePlaces(t: MoonTrack, n = 7): { lon: number; lat: number }[] {
  const out: { lon: number; lat: number }[] = [];
  for (let k = 1; k <= n; k++) {
    let left = (t.lengthM * k) / (n + 1);
    for (const p of t.parts) for (let i = 2; i < p.length; i += 2) {
      const m = moonDistM(p[i - 2], p[i - 1], p[i], p[i + 1]);
      if (left >= 0 && left < m) { const f = left / m; out.push({ lon: p[i - 2] + (p[i] - p[i - 2]) * f, lat: p[i - 1] + (p[i + 1] - p[i - 1]) * f }); }
      left -= m;
    }
  }
  return out;
}

/** Distance from a point to a line on the screen, px. Breaks (NaN) part one stretch from the next. */
export function screenGap(x: number, y: number, line: ArrayLike<number>): number {
  let best = Infinity;
  for (let i = 2; i + 1 < line.length; i += 2) {
    const ax = line[i - 2], ay = line[i - 1], dx = line[i] - ax, dy = line[i + 1] - ay;
    if (!Number.isFinite(ax + ay + dx + dy)) continue;
    const l = dx * dx + dy * dy, f = l ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l)) : 0;
    best = Math.min(best, Math.hypot(x - ax - dx * f, y - ay - dy * f));
  }
  return best;
}

// ── the file ────────────────────────────────────────────────────────────────
let held: MoonTrack[] = [], asked: Promise<void> | null = null, retryAt = 0;
export const moonTracks = (): readonly MoonTrack[] => held;
export const moonTrack = (id: string): MoonTrack | undefined => held.find((t) => t.id === id);
/** tests and the drawing tool put their own in. */
export function setMoonTracks(t: MoonTrack[]): void { held = t; }
export function loadMoonTracks(onLoad: () => void, get: (url: string) => Promise<{ tracks: FileTrack[] }> = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${r.status}`); return r.json(); }): void {
  if (held.length || asked || Date.now() < retryAt) return;
  asked = get(versioned("/space/moon/tracks.json")).then((f) => { held = readTracks(f); onLoad(); })
    .catch((err) => { retryAt = Date.now() + 60_000; console.warn("[moonTracks] the routes did not load", err); })
    .finally(() => { asked = null; });
}

// ── the switch (the apolloSites.ts pattern). On by default: mapped lines with their source. ──
export const MOON_TRACKS_PREF_KEY = "vt.celestial.moonTracks";
const readPref = (): boolean => { try { return globalThis.localStorage?.getItem(MOON_TRACKS_PREF_KEY) !== "0"; } catch { return true; } };
let on = readPref();
const listeners = new Set<() => void>();
export const getMoonTracksPref = (): boolean => on;
export function setMoonTracksPref(v: boolean): void {
  if (v === on) return;
  on = v;
  try { globalThis.localStorage?.setItem(MOON_TRACKS_PREF_KEY, v ? "1" : "0"); } catch { /* best effort */ }
  Array.from(listeners).forEach((fn) => { try { fn(); } catch { /* the listener's own */ } });
}
export function subscribeMoonTracksPref(fn: () => void): () => void { listeners.add(fn); return () => { listeners.delete(fn); }; }

export const maxFeatures = 16;
export const vramBudget = 1; // MB
