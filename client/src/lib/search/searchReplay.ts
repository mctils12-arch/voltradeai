// searchReplay.ts — the "Replay" entry in the map search sheet (2026-12-11;
// owner: "Replay is reached from a plane's or ship's card … and from a
// 'Replay' entry in the search sheet").
//
// SAME ASK AS THE CARDS: the track read is the card's own read (GET
// /api/data/track/aircraft|vessels/<id>, no range — datamap showTrail), and
// the decision is the cards' own modules (flightReplayAsk on
// summarizeCardTrack; voyageReplayAsk on summarizeCardVoyage). The search
// can therefore never offer a replay the card would refuse: a refusal comes
// back with the card's own reason ("No archived flight to replay").
//
// ONE READ, ON THE USER'S ACTION: the entry is shown only when the results
// hold exactly one plane (one in view, with its hex) or exactly one ship;
// the track is read once when the user presses it, never while typing.

import { flightReplayAsk, summarizeCardTrack } from "../replay/flightReplay";
import { summarizeCardVoyage, voyageReplayAsk, NO_VOYAGE_REASON } from "../replay/voyageReplay";
import type { OpenReplayRequest } from "../replay/openReplay";

export type ReplayTarget = { kind: "plane"; hex: string; label: string } | { kind: "ship"; mmsi: string; label: string };

export type SearchReplayAsk = { ok: true; ask: OpenReplayRequest } | { ok: false; reason: string };

/** The card's track read for this target. */
export function replayTrackUrl(t: ReplayTarget): string {
  return t.kind === "plane"
    ? `/api/data/track/aircraft/${encodeURIComponent(t.hex.toLowerCase())}`
    : `/api/data/track/vessels/${encodeURIComponent(t.mmsi)}`;
}

/** Pure: the cards' decision on what the card's read returned. */
export function replayAskFromTrack(t: ReplayTarget, resp: unknown, nowSec: number): SearchReplayAsk {
  if (t.kind === "plane") {
    const a = flightReplayAsk(t.hex, summarizeCardTrack(resp as Parameters<typeof summarizeCardTrack>[0]), nowSec);
    return a.ok ? { ok: true, ask: a.ask } : { ok: false, reason: a.reason };
  }
  const a = voyageReplayAsk(t.mmsi, summarizeCardVoyage(resp as Parameters<typeof summarizeCardVoyage>[0]), nowSec);
  return a.ok ? { ok: true, ask: a.ask } : { ok: false, reason: a.reason };
}

/** One read on the user's press; never throws. */
export async function askSearchReplay(
  t: ReplayTarget, opts: { fetchImpl?: typeof fetch; signal?: AbortSignal; nowSec?: number } = {},
): Promise<SearchReplayAsk> {
  const f = opts.fetchImpl ?? ((...a: Parameters<typeof fetch>) => fetch(...a));
  try {
    const r = await f(replayTrackUrl(t), { signal: opts.signal });
    if (!r.ok) return { ok: false, reason: t.kind === "plane" ? "No archived flight to replay" : NO_VOYAGE_REASON };
    return replayAskFromTrack(t, await r.json(), opts.nowSec ?? Date.now() / 1000);
  } catch (e) {
    if ((e as { name?: string })?.name === "AbortError") return { ok: false, reason: "cancelled" };
    return { ok: false, reason: "The archive could not be read just now" };
  }
}

/** Exactly one plane (in view, with a hex) or exactly one ship among the
 *  results: that one gets the Replay entry; anything else gets none. */
export function replayTargetOf(results: ReadonlyArray<{ kind: string; scope?: string; replay?: ReplayTarget | null }>): ReplayTarget | null {
  const candidates = results.filter((r) => (r.kind === "plane" && r.scope === "in view") || r.kind === "ship");
  if (candidates.length !== 1) return null;
  return candidates[0].replay ?? null;
}

// ── "Replay this view": the sheet's standing way into the Time Machine ──────
// (lead addition 2026-12-11: the owner's target layout drops the rail's Time
// Machine button, so the sheet must open a replay of the view by itself).
// Shown with the field focused and nothing typed, and for text that starts
// "replay" or "time machine" (3+ letters).

/** The view replay's span: the last 6 hours. Up to 6 h the Time Machine
 *  steps 1 minute (openReplay.stepForSpan), its finest step, so this is the
 *  longest span that keeps full detail; the archive holds 30 days. */
export const VIEW_REPLAY_SPAN_SEC = 6 * 3600;

export function isReplayViewQuery(text: string): boolean {
  const q = text.trim().toLowerCase().replace(/\s+/g, " ");
  if (!q) return true;
  if (q.length < 3) return false;
  return "replay".startsWith(q) || q.startsWith("replay") || "time machine".startsWith(q) || q.startsWith("time machine");
}

/** The ask for the current view: kind "world" over the view's box, the last
 *  VIEW_REPLAY_SPAN_SEC. A box openReplay would not take (across the
 *  antimeridian, or the whole globe) is left out: the replay then covers the
 *  world, which the Time Machine reads by the camera anyway. */
export function viewReplayAsk(bbox: readonly number[] | null, nowSec: number): OpenReplayRequest {
  const to = Math.floor(nowSec);
  const ask: OpenReplayRequest = { kind: "world", from: to - VIEW_REPLAY_SPAN_SEC, to };
  if (bbox && bbox.length === 4) {
    const [w, s, e, n] = bbox.map((x) => Math.round(x * 1e4) / 1e4);
    if (w >= -180 && e <= 180 && s >= -90 && n <= 90 && w < e && s < n) ask.bbox = [w, s, e, n];
  }
  return ask;
}
