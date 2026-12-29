// Single source of truth for whether the AIS vessel layer is enabled, and
// for the boot-time connect decision. Extracted out of routes.ts so both are
// unit-testable without dragging in registerRoutes' heavy deps (auth.ts opens
// a real sqlite handle at import time).
//
// KNOWN BROKEN #9: the aisstream websocket used to connect lazily, only when
// the first /api/data/vessels request called ensureVesselStream(). Every
// deploy therefore left the vessels layer (and its archive recording) cold
// until a visitor opened the map. bootVesselStream() closes that gap by
// invoking the same connect function once at server startup.

export function vesselStreamEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(env.AISSTREAM_KEY);
}

export function bootVesselStream(env: NodeJS.ProcessEnv, connect: () => void): void {
  if (vesselStreamEnabled(env)) connect();
}

/** Health of the AIS websocket feed (repair 2026-08-06, full-code-review
 *  findings, adversarially verified): (1) the socket never redialed after a
 *  close without visitor traffic — permanent, unrefillable archive gaps;
 *  (2) a half-open socket keeps readyState 1 forever with no keepalive, so
 *  connection state alone cannot detect a dead feed. aisstream's global
 *  subscription is a firehose — minutes of total silence IS an outage.
 *  Pure function: the watchdog, the layers status override, and the route's
 *  honesty fields all consume this one verdict. */
export interface VesselFeedHealth {
  connected: boolean;
  /** ms since the last frame, null before the first frame ever */
  silentMs: number | null;
  /** connected but silent past the threshold — terminate + redial */
  zombie: boolean;
  /** the feed cannot be called live: disconnected, or a zombie */
  down: boolean;
}

export const VESSEL_SILENT_THRESHOLD_MS = 3 * 60_000;

export function vesselFeedHealth(
  readyState: number | null,
  lastMsgAtMs: number,
  nowMs: number,
  silentThresholdMs: number = VESSEL_SILENT_THRESHOLD_MS,
  connectedAtMs: number = 0,
): VesselFeedHealth {
  const connected = readyState === 1;
  // [repair 2026-08-11] the 08-06 version could not flag a socket that
  // connected but NEVER delivered a frame (no timestamp -> no zombie
  // verdict -> "healthy" forever). That exact state ran in prod for days:
  // open socket, valid key (aisstream provably closes bad keys within
  // seconds), zero frames ever — most plausibly aisstream's one-connection
  // -per-key rule starving us, invisible to a lastMsg-only check. Fix: with
  // no frame ever, the CONNECT time is the silence clock — a firehose
  // subscription that delivers nothing for the whole threshold is down.
  const sinceMs = lastMsgAtMs > 0 ? lastMsgAtMs : connectedAtMs > 0 ? connectedAtMs : 0;
  const silentMs = sinceMs > 0 ? Math.max(0, nowMs - sinceMs) : null;
  const zombie = connected && silentMs !== null && silentMs > silentThresholdMs;
  const down = !connected || zombie;
  return { connected, silentMs, zombie, down };
}

/** Pure layer-panel status for the vessels registry entry — extracted so the
 *  live/awaiting_key/down decision is unit-testable (the 08-06 rewrite's
 *  healthy branch returned the STATIC registry entry unchanged, and the
 *  static value is "awaiting_key" — so a healthy feed with a key present
 *  showed "needs API key" in the panel and misled a whole outage diagnosis).
 */
export function vesselLayerStatus(
  enabled: boolean,
  vh: VesselFeedHealth | null,
  neverFramed?: boolean,
): { status: string; status_note?: string } {
  if (!enabled) return { status: "awaiting_key" };
  // [repair 2026-08-11 round 2, caught by a live check-in] the watchdog
  // redials every ~3 min, and each redial RESET the silence clock — so a
  // feed that has never delivered a single frame read "live" for 179 of
  // every 180 seconds. That is the exact "dead feed advertising live"
  // failure mode the trains override exists to prevent. Frames-ever is
  // process-scoped and immune to the redial cycle, so it decides first.
  if (neverFramed)
    return {
      status: "down",
      status_note: "connected to aisstream but ZERO frames received since startup — key is valid (bad keys are closed in seconds); upstream is accepting and not sending. Reconnect watchdog active.",
    };
  if (vh && vh.down)
    return { status: "down", status_note: "AIS socket down/silent — reconnect watchdog active; auto-recovers" };
  return { status: "live" };
}

/** True when the process has received NO aisstream frame at all and the
 *  silence threshold has passed since its FIRST connect — deliberately not
 *  the latest redial, which resets every few minutes. */
export function vesselNeverFramed(
  framesEver: number,
  firstConnectAtMs: number,
  nowMs: number,
  silentThresholdMs: number = VESSEL_SILENT_THRESHOLD_MS,
): boolean {
  if (framesEver > 0) return false;
  if (firstConnectAtMs <= 0) return false; // never connected yet — not a verdict
  return nowMs - firstConnectAtMs > silentThresholdMs;
}

// ── aisstream.io is closing (2026-12-27) ────────────────────────────────────
// Its own page: "The free WebSocket stream at stream.aisstream.io ends on
// 31 December 2026. After that date, existing API keys will stop working."
/** first instant after the announced end */
export const AISSTREAM_ENDS_MS = Date.UTC(2027, 0, 1);
/** after the end the watchdog still tries once an hour, not once a minute, so
 *  an extension by the operator is picked up without 1,440 failed dials a day */
export const AISSTREAM_AFTER_END_REDIAL_MS = 60 * 60_000;
export function aisstreamDialDue(nowMs: number, lastDialMs: number): boolean {
  return nowMs < AISSTREAM_ENDS_MS || nowMs - lastDialMs >= AISSTREAM_AFTER_END_REDIAL_MS;
}
/** why the worldwide source is dark, for the route's `sources` list */
export function aisstreamNote(framesEver: number, down: boolean, nowMs: number): string | undefined {
  if (!down && framesEver > 0) return undefined;
  return nowMs >= AISSTREAM_ENDS_MS
    ? "closed by its operator on 31 December 2026"
    : "worldwide source not delivering; reconnecting";
}

export interface RegionalSource { coverage: string; ok: boolean }
/** The layer's status once more than one source feeds it: with the worldwide
 *  source down, ships in the regions that still deliver are live, and the
 *  note says that only those regions are covered. Any other verdict (healthy,
 *  awaiting key, everything down) is returned as it was. */
export function withRegionalSources<T extends { status: string; status_note?: string }>(
  base: T, regional: readonly RegionalSource[],
): T | { status: string; status_note: string } {
  const up = regional.filter((r) => r.ok).map((r) => r.coverage);
  if (base.status !== "down" || !up.length) return base;
  return { status: "live", status_note: `Worldwide ship feed is down. Showing ships only in: ${up.join("; ")}.` };
}

const REACH_FRESH_MS = 20 * 60_000;
/** Why a view has no ships while the feeds deliver: every ship heard in the last 20 minutes is off northern Europe
 *  (measured 2026-12-28: the worldwide source was sending ships there and nowhere else). undefined when ships are
 *  heard elsewhere too, or none at all: then an empty view is just an empty view, or the feed's own status says it. */
export function vesselReachNote(positions: ReadonlyMap<string, { lat: number; lon: number; at: number }>, nowMs: number): string | undefined {
  let north = 0;
  for (const v of Array.from(positions.values())) {
    if (nowMs - v.at > REACH_FRESH_MS) continue;
    if (v.lat < 50 || v.lon < -20 || v.lon > 45) return undefined;
    north++;
  }
  return north ? "Live ships reach us only from northern Europe right now." : undefined;
}
