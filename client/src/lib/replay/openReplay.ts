// OPEN REPLAY — the one entry point that opens the Time Machine on a given
// time range (GridVision Map Overhaul, 2026-12-06: the Time Machine's rail
// button leaves the main view; replay is reached from a plane's or ship's
// card, "Replay this flight", and from a "Replay" entry in the search sheet).
//
// Callers (the UI agent's card and search sheet) call:
//   openReplay({ kind, id?, from, to, bbox? })
// It checks the request, keeps it as the pending replay, and tells every
// subscriber. The page (datamap.tsx) subscribes to open the lazy panel; the
// panel (TimeScrubber.tsx) takes the pending request when it mounts, and
// applies later ones while open, so a request made before the panel's code
// has loaded is never lost and is applied exactly once.
//
// A window event is accepted as the same request, for code that cannot
// import this module (the visual harness, another bundle):
//   window.dispatchEvent(new CustomEvent("vt:open-replay", { detail: {...} }))
//
// Pure module: no React, no map, no fetch.

export type OpenReplayKind = "aircraft" | "vessels" | "world";
export interface OpenReplayRequest {
  kind: OpenReplayKind;
  /** aircraft: icao24 hex; vessels: MMSI. Not allowed with "world". */
  id?: string;
  /** unix seconds */
  from: number;
  to: number;
  /** [west, south, east, north] to frame */
  bbox?: [number, number, number, number];
}
export interface PendingReplay {
  kind: OpenReplayKind;
  id: string | null;
  fromSec: number;
  toSec: number;
  bbox: [number, number, number, number] | null;
  /** the replay step that suits the span (one of the panel's step options) */
  stepSec: number;
  /** bumps per request, so applying the same range twice is still a new request */
  seq: number;
}
export type OpenReplayResult = { ok: true; replay: PendingReplay } | { ok: false; error: string };

export const OPEN_REPLAY_EVENT = "vt:open-replay";
/** the raw archives' replay retention and the window read's widest span */
export const OPEN_REPLAY_MAX_SPAN_SEC = 30 * 86400;
export const OPEN_REPLAY_RETENTION_SEC = 30 * 86400;
const FUTURE_SLACK_SEC = 60;

/** The step the panel would pick for a span: fine for short replays, coarse for long ones. */
export function stepForSpan(spanSec: number): number {
  if (spanSec <= 6 * 3600) return 60;
  if (spanSec <= 24 * 3600) return 300;
  if (spanSec <= 7 * 86400) return 900;
  return 3600;
}

let seq = 0;
export function normalizeReplayRequest(req: unknown, nowSec: number): OpenReplayResult {
  if (!req || typeof req !== "object") return { ok: false, error: "a replay request is an object" };
  const r = req as Partial<OpenReplayRequest>;
  if (r.kind !== "aircraft" && r.kind !== "vessels" && r.kind !== "world") return { ok: false, error: "kind must be aircraft, vessels or world" };
  if (typeof r.from !== "number" || typeof r.to !== "number" || !Number.isFinite(r.from) || !Number.isFinite(r.to)) {
    return { ok: false, error: "from and to are unix seconds" };
  }
  const fromSec = Math.floor(r.from);
  let toSec = Math.floor(r.to);
  if (toSec > nowSec + FUTURE_SLACK_SEC) return { ok: false, error: "to is in the future" };
  toSec = Math.min(toSec, nowSec);
  if (fromSec >= toSec) return { ok: false, error: "from must be before to" };
  if (toSec - fromSec > OPEN_REPLAY_MAX_SPAN_SEC) return { ok: false, error: "a replay spans at most 30 days" };
  if (fromSec < nowSec - OPEN_REPLAY_RETENTION_SEC) return { ok: false, error: "from is past the replay retention (30 days of raw positions)" };
  let id: string | null = null;
  if (r.id !== undefined && r.id !== null && r.id !== "") {
    const s = String(r.id).trim().toLowerCase();
    if (r.kind === "world") return { ok: false, error: "an id needs kind aircraft or vessels" };
    if (r.kind === "aircraft" && !/^~?[0-9a-f]{6}$/.test(s)) return { ok: false, error: "an aircraft id is a 6-digit icao24 hex" };
    if (r.kind === "vessels" && !/^\d{9}$/.test(s)) return { ok: false, error: "a vessel id is a 9-digit MMSI" };
    id = s;
  }
  let bbox: [number, number, number, number] | null = null;
  if (r.bbox !== undefined) {
    const b = r.bbox;
    const valid = Array.isArray(b) && b.length === 4 && b.every((x) => typeof x === "number" && Number.isFinite(x)) &&
      b[0] >= -180 && b[2] <= 180 && b[1] >= -90 && b[3] <= 90 && b[0] < b[2] && b[1] < b[3];
    if (!valid) return { ok: false, error: "bbox is [west, south, east, north] in degrees" };
    bbox = [b[0], b[1], b[2], b[3]];
  }
  return { ok: true, replay: { kind: r.kind, id, fromSec, toSec, bbox, stepSec: stepForSpan(toSec - fromSec), seq: ++seq } };
}

let pending: PendingReplay | null = null;
const listeners = new Set<(r: PendingReplay) => void>();

/** Open the Time Machine on a range. Returns the checked request, or why it was refused. */
export function openReplay(req: OpenReplayRequest, opts: { nowSec?: number } = {}): OpenReplayResult {
  const out = normalizeReplayRequest(req, opts.nowSec ?? Math.floor(Date.now() / 1000));
  if (!out.ok) return out;
  pending = out.replay;
  for (const l of Array.from(listeners)) {
    try { l(out.replay); } catch (e: unknown) { console.error("[openReplay] listener:", e instanceof Error ? e.message : e); }
  }
  return out;
}

/** Called on every accepted request (the page opens the panel; an open panel applies it). */
export function subscribeOpenReplay(cb: (r: PendingReplay) => void): () => void {
  listeners.add(cb);
  return () => { listeners.delete(cb); };
}

/** The panel takes the pending request once: on mount, and when it applies one. */
export function takePendingReplay(): PendingReplay | null {
  const p = pending;
  pending = null;
  return p;
}

/** tests */
export function _resetOpenReplay(): void { pending = null; listeners.clear(); }

// the window event: the same request from code that cannot import this module
let windowHooked = false;
export function hookOpenReplayEvent(target: { addEventListener: (t: string, l: (e: Event) => void) => void } | undefined =
  typeof window !== "undefined" ? window : undefined): boolean {
  if (windowHooked || !target) return false;
  target.addEventListener(OPEN_REPLAY_EVENT, (e: Event) => {
    const res = openReplay((e as CustomEvent).detail as OpenReplayRequest);
    if (!res.ok) console.warn(`[openReplay] refused: ${res.error}`);
  });
  windowHooked = true;
  return true;
}
hookOpenReplayEvent();

/** Plain words for the panel's line: what is being replayed. */
export function replayLine(p: PendingReplay): string {
  const fmt = (s: number) => new Date(s * 1000).toISOString().slice(0, 16).replace("T", " ");
  const what = p.kind === "world" ? "planes and ships" : p.kind === "aircraft" ? (p.id ? `aircraft ${p.id.toUpperCase()}` : "aircraft") : (p.id ? `vessel ${p.id}` : "ships");
  return `Replaying ${what}, ${fmt(p.fromSec)} to ${fmt(p.toSec)} UTC`;
}

/** Plain words for the focused track, after the replay line: how many of OUR
 *  archived positions the panel draws for the plane or ship it was asked for
 *  (2026-12-08 plane; 2026-12-10 ship). "" when there is nothing to say. */
export function focusTrackLine(kind: OpenReplayKind, s: { focusFullRes: "loading" | "ok" | "failed" | null; focusTrackFixes?: number | null; focusTrackCapped?: boolean }): string {
  const ship = kind === "vessels";
  const whole = ship ? "whole voyage" : "whole flight";
  if (s.focusFullRes === "loading") return ` · loading the ${whole} from our archive…`;
  if (s.focusFullRes === "ok") {
    const n = s.focusTrackFixes ?? 0;
    if (ship && s.focusTrackCapped) return ` · voyage shown: the newest ${n} archived positions (the read's limit), gaps where our archive has none, other ships dimmed`;
    return ship
      ? ` · whole voyage shown: ${n} archived positions, gaps where our archive has none, other ships dimmed`
      : ` · whole flight shown: ${n} archived positions, other aircraft dimmed`;
  }
  if (s.focusFullRes === "failed") {
    return s.focusTrackFixes === 0
      ? ` · no archived positions for this ${ship ? "ship" : "plane"} in the range`
      : ` · the ${whole} could not be read — showing what the view's read holds`;
  }
  return "";
}
