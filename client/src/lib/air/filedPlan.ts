// FILED PLAN OF A PLANE WITH NO SIGNAL (owner, Dec 2026: "when a searched
// aircraft has no ADS-B signal, look up whether a flight plan is filed and show
// its route/ETA instead"). The times half of GET /api/data/aircraft/filed/:ident
// (server/filedRoute.ts) and every sentence the page says about it. Pure: no
// DOM, no map, every time passed in.
//
// HONESTY. A plan is not a position. Nothing here says where the aircraft is;
// "departed" is said only when the FAA's status says the flight is active, and
// a time that has passed without a landing report reads "was due", not "ETA".
// Clock times follow the site-wide time setting (Local by default).

import { fmtClockDay, fmtRelative, type TimeMode } from "../timeDisplay.js";

export type FiledPhase = "underway" | "upcoming" | "undated" | "landed" | "past";
const PHASES: readonly FiledPhase[] = ["underway", "upcoming", "undated", "landed", "past"];

export interface FiledTimes {
  callsign: string;
  departureMs: number | null;
  arrivalMs: number | null;
  arrivalActual: boolean;
  status: string | null;
  phase: FiledPhase;
  updatedMs: number | null;
}

/** The words that mark it on the card, the folded bar and the map label. */
export const NOT_LIVE_BADGE = "NO LIVE SIGNAL";
export const NOT_LIVE_LABEL = "FILED PLAN, NOT LIVE";
export const NOT_LIVE_NOTE = "This is the filed flight plan. It does not show where the plane is now. Not for navigation or flight safety.";
/** Under Details, for a flight number nobody hears: why, and what happens next. */
export const NO_SIGNAL_WHY = "The plane may be out of receiver range or on the ground. This card turns live as soon as its signal is back.";

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** The wire's `filed` block, or null when it is not one (never guessed). */
export function normalizeFiled(raw: unknown): FiledTimes | null {
  if (!raw || typeof raw !== "object") return null;
  const o = raw as Record<string, unknown>;
  const callsign = typeof o.callsign === "string" ? o.callsign.trim().toUpperCase() : "";
  if (!callsign) return null;
  return {
    callsign, departureMs: num(o.departureMs), arrivalMs: num(o.arrivalMs), arrivalActual: o.arrivalActual === true,
    status: typeof o.status === "string" && o.status ? o.status : null,
    phase: PHASES.includes(o.phase as FiledPhase) ? (o.phase as FiledPhase) : "undated",
    updatedMs: num(o.updatedMs),
  };
}

export interface FiledTextOpts { mode?: TimeMode; destZone?: string | null; localZone?: string }

/** { label, value } of the departure line; null when no time is on file. */
export function departureLine(f: Pick<FiledTimes, "departureMs" | "phase">, nowMs: number, o: FiledTextOpts = {}): { label: string; value: string } | null {
  if (f.departureMs == null) return null;
  const left = f.departureMs <= nowMs;
  const label = !left ? "Departs" : f.phase === "underway" || f.phase === "landed" ? "Departed" : "Was due to leave";
  // the destination's clock is for the arrival; a departure reads in the viewer's own
  return { label, value: `${fmtClockDay(f.departureMs, nowMs, { mode: o.mode, localZone: o.localZone })}, ${fmtRelative(f.departureMs, nowMs)}` };
}

/** { label, value } of the arrival line; says so when no time is on file. */
export function arrivalLine(f: Pick<FiledTimes, "arrivalMs" | "arrivalActual">, nowMs: number, o: FiledTextOpts = {}): { label: string; value: string } {
  if (f.arrivalMs == null) return { label: "ETA", value: "not on file yet" };
  const label = f.arrivalActual && f.arrivalMs <= nowMs ? "Landed" : f.arrivalMs < nowMs ? "Was due" : "ETA";
  return { label, value: `${fmtClockDay(f.arrivalMs, nowMs, { mode: o.mode, destZone: o.destZone, localZone: o.localZone })}, ${fmtRelative(f.arrivalMs, nowMs)}` };
}

/** One line for the map's destination label and the folded phone bar. */
export function arrivalText(f: Pick<FiledTimes, "arrivalMs" | "arrivalActual">, nowMs: number, o: FiledTextOpts = {}): string {
  const a = arrivalLine(f, nowMs, o);
  return `${a.label} ${a.value}`;
}

/** The folded phone bar: "KCLT → KTEB filed · ETA 4:40 PM EST" (one line of a
 *  390 px screen; the relative time is on the card and the map label). */
export function filedBarText(route: string | null, f: Pick<FiledTimes, "arrivalMs" | "arrivalActual">, nowMs: number, o: FiledTextOpts = {}): string {
  const head = route ? `${route} filed` : "Filed plan";
  if (f.arrivalMs == null) return `${head} · no ETA yet`;
  return `${head} · ${arrivalLine(f, nowMs, o).label} ${fmtClockDay(f.arrivalMs, nowMs, { mode: o.mode, destZone: o.destZone, localZone: o.localZone })}`;
}

/** Bounds of a route as the map's fitBounds takes them, unwrapped so a route
 *  over the date line is framed the short way; null for fewer than 2 points. */
export function routeBounds(points: ReadonlyArray<{ lat: number; lon: number }>): [[number, number], [number, number]] | null {
  if (points.length < 2) return null;
  let lon = points[0].lon, w = lon, e = lon, s = points[0].lat, n = s;
  for (let i = 1; i < points.length; i++) {
    let d = points[i].lon - points[i - 1].lon;
    if (d > 180) d -= 360; else if (d < -180) d += 360;
    lon += d;
    w = Math.min(w, lon); e = Math.max(e, lon);
    s = Math.min(s, points[i].lat); n = Math.max(n, points[i].lat);
  }
  return [[w, s], [e, n]];
}

/** Room to leave around the route: the card sits over the map's left side on a
 *  wide screen; on a phone it is folded to a bar along the bottom. Never more
 *  than the map can give (MapLibre refuses a fit whose padding fills it). */
export function routeFitPadding(mapW: number, mapH: number, cardRight: number): { top: number; right: number; bottom: number; left: number } {
  const side = Math.max(24, Math.min(80, mapW * 0.12));
  const v = Math.max(40, Math.min(110, mapH * 0.16));
  const left = cardRight > 0 && cardRight < mapW * 0.6 ? cardRight + 24 : side;
  return { top: v, right: side, bottom: v, left };
}
