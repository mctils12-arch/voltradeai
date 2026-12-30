// The answer of /api/v1/tracks/:kind/:id, and the id check both track routes
// share (2026-12-28). Pure: the routes read the archive, this shapes it.
import { vesselTrackPayload, type OtherTransmitter, type VesselTrackSanity } from "./vesselTrackSanity";

export type TrackKind = "aircraft" | "vessels" | "trains";
const isTrackKind = (k: string): k is TrackKind => k === "aircraft" || k === "vessels" || k === "trains";

export interface TrackPoint { t: number; la: number; lo: number; al?: number }

/** The newest positions one read returns (datacoreArchive.ts recentTrackAsync). */
export const API_TRACK_MAX_POINTS = 500;
export const TRACK_DEFAULT_HOURS = 24;
/** The read covers today and yesterday in UTC, so 48 hours is the most it can ever hold. */
export const TRACK_MAX_HOURS = 48;
const DAY_SEC = 86_400;

const ID_RULES: Record<TrackKind, { ok: RegExp; error: string }> = {
  // "~" marks an address that is not an ICAO one; the feeds send it and the archive keeps it
  aircraft: { ok: /^~?[0-9a-f]{6}$/, error: "id must be a 6-character ICAO24 hex, for example a1b2c3" },
  // 9 digits, or 7 and 8: a feed that sends the MMSI as a number drops its leading zeros
  vessels: { ok: /^\d{7,9}$/, error: "id must be a 9-digit MMSI, for example 366999001" },
  trains: { ok: /^(FI|NO)-[A-Za-z0-9:._-]{1,60}$/, error: "id must be a train id from the live map, for example FI-62-2026-12-28" },
};

/** The id as the archive stores it, or the reason it can't be one. */
export function trackId(kind: TrackKind, raw: unknown): { ok: true; id: string } | { ok: false; error: string } {
  const text = String(raw ?? "").trim();
  const id = kind === "aircraft" ? text.toLowerCase() : text;
  return ID_RULES[kind].ok.test(id) ? { ok: true, id } : { ok: false, error: ID_RULES[kind].error };
}

/** Kind and id as the keyed address takes them. */
export function trackRequest(kind: string, id: unknown): { ok: true; kind: TrackKind; id: string } | { ok: false; error: string } {
  if (!isTrackKind(kind)) return { ok: false, error: "kind must be aircraft, vessels or trains" };
  const checked = trackId(kind, id);
  return checked.ok ? { ok: true, kind, id: checked.id } : checked;
}

/** The hours a caller gets: within 1..48, 24 when none were sent. */
export function trackHours(raw: unknown): number {
  const n = Number.parseInt(String(raw ?? ""), 10);
  return Number.isFinite(n) ? Math.min(TRACK_MAX_HOURS, Math.max(1, n)) : TRACK_DEFAULT_HOURS;
}

/** The stretch an answer really covers, in unix seconds: the read starts at yesterday's midnight UTC. */
export function trackWindow(hours: number, nowMs: number): { from: number; to: number } {
  const to = Math.floor(nowMs / 1000);
  const readFrom = Math.floor(to / DAY_SEC) * DAY_SEC - DAY_SEC;
  return { from: Math.max(readFrom, to - hours * 3600), to };
}

export interface TrackAnswer {
  id: string;
  kind: TrackKind;
  hours: number;
  /** what was read, unix seconds; shorter than `hours` when the read starts later */
  window: { from: number; to: number };
  count: number;
  max_points: number;
  /** the read reached max_points, so older positions inside the window may be missing */
  truncated: boolean;
  note?: string;
  points: TrackPoint[];
  other_transmitters?: Array<OtherTransmitter<TrackPoint>>;
  sanity?: VesselTrackSanity;
}

/** `read` is the archive's newest positions for the id, oldest first, before any cut by time. */
export function trackAnswer(o: { id: string; kind: TrackKind; read: readonly TrackPoint[]; hours: number; nowMs: number; shiptype?: number | null }): TrackAnswer {
  const window = trackWindow(o.hours, o.nowMs);
  const inWindow = o.read.filter((p) => p.t >= window.from);
  const ship = o.kind === "vessels" ? vesselTrackPayload(inWindow, o.shiptype) : null;
  const points = ship ? ship.points : inWindow;
  const truncated = o.read.length >= API_TRACK_MAX_POINTS && o.read[0].t > window.from;
  const notes: string[] = [];
  if (window.to - window.from < o.hours * 3600) notes.push("positions are read from midnight UTC of the day before, so this answer covers less than the hours asked for; see window");
  if (truncated) notes.push(`only the newest ${API_TRACK_MAX_POINTS} positions are read, so older ones in this window may be missing`);
  if (!points.length) notes.push("no recorded positions for this id in this window");
  return {
    id: o.id, kind: o.kind, hours: o.hours, window, count: points.length, max_points: API_TRACK_MAX_POINTS, truncated,
    ...(notes.length ? { note: notes.join(". ") } : {}),
    points,
    ...(ship ? { other_transmitters: ship.other_transmitters, sanity: ship.sanity } : {}),
  };
}
