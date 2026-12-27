// VESSEL TRAIL (2026-12-16, owner report "SHIP TRACKS ZIGZAG"). The ship
// card's trail is the server's sanitized track (shared/trackSanity.ts,
// server/vesselTrackSanity.ts): `points` is the main transmitter, and
// `other_transmitters` holds the positions another transmitter reported under
// the same MMSI. This builds the trail's GeoJSON so each transmitter is its
// own line (the other one in the DESIGN.md warning orange) and never a line
// joining the two, and reads the card's plain-words note.

import { tokenColor } from "./designTokens";

/** the main trail keeps its existing blue; another transmitter is --accent-orange (DESIGN.md: warning) */
export const TRAIL_MAIN_COLOR = "#7cc4ff";
export const TRAIL_OTHER_COLOR = tokenColor("--accent-orange");
/** MapLibre line-color expression for the "trail-line" layer */
export const TRAIL_LINE_COLOR = ["case", ["==", ["get", "other"], true], TRAIL_OTHER_COLOR, TRAIL_MAIN_COLOR];

interface Fix { t?: unknown; la?: unknown; lo?: unknown }
const fin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const okFix = (p: Fix | null | undefined): p is { t: number; la: number; lo: number } =>
  !!p && fin(p.t) && fin(p.la) && fin(p.lo) && Math.abs(p.la) <= 90 && Math.abs(p.lo) <= 180;

/** The other transmitters' segments from a track response (each time-ordered), [] when none. */
export function otherTransmitterSegments(resp: { other_transmitters?: Array<{ points?: Fix[] }> } | null | undefined):
  Array<Array<{ t: number; la: number; lo: number }>> {
  const list = Array.isArray(resp?.other_transmitters) ? resp!.other_transmitters : [];
  return list
    .map((o) => (Array.isArray(o?.points) ? o.points.filter(okFix).sort((a, b) => a.t - b.t) : []))
    .filter((s) => s.length >= 2);
}

/** The trail source's data: one LineString for the main track, one per other transmitter (property other: true). */
export function trailFeatures(main: number[][], others: Array<Array<{ la: number; lo: number }>> = []) {
  const features: Array<{ type: "Feature"; geometry: { type: "LineString"; coordinates: number[][] }; properties: { other: boolean } }> = [];
  if (main.length >= 2) features.push({ type: "Feature", geometry: { type: "LineString", coordinates: main }, properties: { other: false } });
  for (const s of others) {
    if (s.length < 2) continue;
    features.push({ type: "Feature", geometry: { type: "LineString", coordinates: s.map((p) => [p.lo, p.la]) }, properties: { other: true } });
  }
  return { type: "FeatureCollection" as const, features };
}

/** The card's line about what the sanity filter did, or null when it changed nothing. */
export function trackSanityCardNote(resp: { sanity?: { note?: unknown; mmsi_collision?: unknown } } | null | undefined): string | null {
  const note = resp?.sanity?.note;
  if (typeof note !== "string" || !note.trim()) return null;
  return resp?.sanity?.mmsi_collision === true ? `${note.trim()} The other transmitter's track is the orange line.` : note.trim();
}

/** The compact card's flag (always visible, not behind DETAILS) when another transmitter reports this MMSI; null otherwise. */
export function mmsiCollisionFlag(resp: { sanity?: { mmsi_collision?: unknown } } | null | undefined): string | null {
  return resp?.sanity?.mmsi_collision === true
    ? "Two transmitters report this MMSI: the other one's positions are the orange line, not this ship's track"
    : null;
}
