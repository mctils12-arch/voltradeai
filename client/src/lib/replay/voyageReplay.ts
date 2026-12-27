// VOYAGE REPLAY ASK (2026-12-10, "Replay this voyage" on the ship card — the
// ship half of the owner's replay entry point; the plane half is
// flightReplay.ts).
//
// The ship card already reads the ship's recent track (GET
// /api/data/track/vessels/:mmsi, no range: our vessel archive's fixes from
// today's and yesterday's hour files, the newest 500 — datacoreArchive
// recentTrackCached). This turns THAT read into one openReplay request, so
// the card needs no second read.
//
// THE VOYAGE RULE. A ship has no takeoff and landing, so "the voyage" is
// defined from what the archive actually holds: the continuous recorded
// stretch that ends at the ship's newest archived fix, walking back while
// consecutive fixes are at most VOYAGE_GAP_SEC apart. A longer hole (the
// ship out of receiver coverage, or the feed down) ends the voyage there.
//   - 6 h: the vessel archive samples a ship every 2 min near ports, 10 min
//     in open water and 30 min at anchor (server/datacoreArchive.ts
//     vesselIntervalMs), so a hole of hours is lost coverage, not cadence;
//     6 h keeps a short coverage dropout inside one voyage (it is still
//     drawn as a gap in the replay) and splits a ship that went dark for
//     most of a day.
//   - a port stop is NOT a split: a ship that sat at a berth for a day and
//     then sailed replays both. The archive holds no berth/departure record
//     this read could use honestly.
//   - the card's read is bounded (about 48 h, newest 500 fixes); a stretch
//     that reaches the read's first fix may have begun earlier — the ask
//     says so (`fromReadStart`), it never claims that is where it began.
// The span:
//   - from = the voyage's first fix;
//   - to = now while the ship is still reporting (newest fix within
//     VOYAGE_LIVE_SEC), else the last fix plus VOYAGE_END_PAD_SEC so the
//     last fix sits inside the range (the vessel replay reads the archive's
//     row times, the same stamps the card was given: no receive-time pad is
//     needed, unlike the plane case).
// The box: around the voyage's fixes only (not the whole read), with the
// same antimeridian rule as the plane (a [w,s,e,n] box cannot hold a track
// across 180°: omitted, the focus still flies to the ship).
// No voyage is a REASON on a disabled control, never a request.

import type { OpenReplayRequest } from "./openReplay.ts";
import { OPEN_REPLAY_RETENTION_SEC } from "./openReplay.ts";
import { fixesBox } from "./flightReplay.ts";

export const VOYAGE_GAP_SEC = 6 * 3600;
export const VOYAGE_LIVE_SEC = 30 * 60;
export const VOYAGE_END_PAD_SEC = 60;
export const NO_VOYAGE_REASON = "No archived voyage to replay";

export interface CardVoyage {
  start_t: number;
  end_t: number;
  /** archived positions in the voyage (as the card's read holds them) */
  fixes: number;
  /** the voyage reaches the first fix of the card's bounded read: it may have begun earlier */
  fromReadStart: boolean;
}
/** what the ship card keeps from its track read: the voyage and the box around it */
export interface CardVoyageSummary { voyage: CardVoyage | null; bbox: [number, number, number, number] | null }

interface Fix { t?: unknown; la?: unknown; lo?: unknown }
const fin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

export function summarizeCardVoyage(resp: { points?: Fix[] } | null | undefined): CardVoyageSummary {
  const pts = (Array.isArray(resp?.points) ? resp!.points : [])
    .filter((p): p is { t: number; la: number; lo: number } =>
      !!p && fin(p.t) && fin(p.la) && fin(p.lo) && Math.abs(p.la) <= 90 && Math.abs(p.lo) <= 180)
    .sort((a, b) => a.t - b.t);
  if (!pts.length) return { voyage: null, bbox: null };
  let k = pts.length - 1;
  while (k > 0 && pts[k].t - pts[k - 1].t <= VOYAGE_GAP_SEC) k--;
  const leg = pts.slice(k);
  return {
    voyage: { start_t: leg[0].t, end_t: leg[leg.length - 1].t, fixes: leg.length, fromReadStart: k === 0 },
    bbox: fixesBox(leg),
  };
}

export type VoyageReplayAsk =
  | { ok: true; ask: OpenReplayRequest; fixes: number; underway: boolean; fromReadStart: boolean }
  | { ok: false; reason: string };

export function voyageReplayAsk(mmsi: string, card: CardVoyageSummary | null | undefined, nowSec: number): VoyageReplayAsk {
  const v = card?.voyage;
  const id = String(mmsi || "").trim();
  if (!/^\d{9}$/.test(id)) return { ok: false, reason: NO_VOYAGE_REASON };
  if (!v || !(v.fixes > 0) || !fin(v.start_t) || !fin(v.end_t) || v.end_t < v.start_t) return { ok: false, reason: NO_VOYAGE_REASON };
  const now = Math.floor(nowSec);
  // the replay archive keeps 30 days of raw positions: start no earlier than that
  const from = Math.max(Math.floor(v.start_t), now - OPEN_REPLAY_RETENTION_SEC + 60);
  const underway = now - v.end_t <= VOYAGE_LIVE_SEC;
  const to = underway ? now : Math.min(now, Math.ceil(v.end_t) + VOYAGE_END_PAD_SEC);
  if (!(to > from)) return { ok: false, reason: NO_VOYAGE_REASON };
  const ask: OpenReplayRequest = { kind: "vessels", id, from, to };
  if (card?.bbox) ask.bbox = card.bbox;
  return { ok: true, ask, fixes: v.fixes, underway, fromReadStart: v.fromReadStart };
}

/** the control's tooltip: what will be replayed, in plain words */
export function voyageReplayTitle(a: Extract<VoyageReplayAsk, { ok: true }>): string {
  const hours = (a.ask.to - a.ask.from) / 3600;
  const span = hours < 1 ? `${Math.max(1, Math.round(hours * 60))} min` : `${hours < 10 ? hours.toFixed(1) : Math.round(hours)} h`;
  return `Open the Time Machine on this voyage: ${a.fixes} archived positions over ${span}` +
    `${a.underway ? ", still reporting" : ""}` +
    `${a.fromReadStart ? " (the card's read starts here; the voyage may have begun earlier)" : ""}`;
}
