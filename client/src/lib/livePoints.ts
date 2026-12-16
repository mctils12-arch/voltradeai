// Live-points tick helpers — PERF session #2 (user-reported lag/freezes).
// Pure + tested; datamap's wireLivePoints consumes them. Each function
// encodes one profiled waste source in the aircraft/vessels poll pipeline:
//
//  (a) velocity vectors were BUILT and setData'd (~a second full pass over
//      up to 10k records + a second structured-clone to the map worker)
//      on every tick even though their layer is invisible below minzoom 6;
//  (b) any fresh snapshot's count (jiggling ±20 per tick on thousands)
//      defeated setStatus's no-op render bail, re-rendering the whole
//      5,800-line page component every 15-30s;
//  (c) every pan settle refetched the SAME server-side 250nm circle under
//      a new 0.1°-rounded cache key — full download + parse + rebuild for
//      a viewport that barely moved.
//  (d) 2026-12-09: at wide zooms every poll rewrote the whole source to move
//      icons by less than a pixel. Measured on production 2026-12-08 at z4.2:
//      13 writes of 10,586 features (2.8 MB) in 120 s, each taking 0.7-1.9 s
//      to load (worker parse, re-tile, symbol layout). The write cadence now
//      follows what can be SEEN (liveWriteHoldMs / shouldWriteLivePoints).

/** The velocity-vector layer's minzoom (see wireLivePoints addLayer). */
export const VEC_MIN_ZOOM = 6;
/** Build slightly BEFORE visibility so crossing the boundary shows vectors
 *  immediately (the zoomend rebuild covers the between-ticks gap). */
export const VEC_BUILD_ZOOM = VEC_MIN_ZOOM - 0.5;

/** Vectors are invisible below their layer minzoom — building/shipping them
 *  there is pure waste (profiled cause (a)). */
export function shouldBuildVectors(zoom: number): boolean {
  return Number.isFinite(zoom) && zoom >= VEC_BUILD_ZOOM;
}

/**
 * Quantize a live count so identical-payload render bails actually engage
 * (profiled cause (b)): exact below 500 (small counts are information),
 * nearest-25 above (display staleness ≤ 24 on counts in the thousands —
 * the count is a rolling live estimate either way). NEVER used for data
 * decisions — display/status only.
 */
export function quantizeLiveCount(count: number): number {
  if (!Number.isFinite(count) || count < 0) return 0;
  return count <= 500 ? Math.round(count) : Math.round(count / 25) * 25;
}

/** What one successful fetch covered (camera at fetch time). */
export interface FetchFootprint {
  lat: number;
  lng: number;
  zoom: number;
  /** half of the viewport's larger span, in degrees latitude-equivalent —
   *  a proxy for the server's clamped 50-250nm serve radius. */
  halfSpanDeg: number;
}

const NM_PER_DEG_LAT = 60;
const SERVE_RADIUS_MIN_DEG = 50 / NM_PER_DEG_LAT; // server clamp floor (50nm)
const SERVE_RADIUS_MAX_DEG = 250 / NM_PER_DEG_LAT; // server clamp ceiling (250nm)

/** Build a footprint from map state (pure; caller passes bounds numbers). */
export function fetchFootprint(
  lat: number, lng: number, zoom: number,
  north: number, south: number, east: number, west: number,
): FetchFootprint {
  const latSpan = Math.abs(north - south);
  const lngSpan = Math.abs(east - west) * Math.cos((lat * Math.PI) / 180);
  return { lat, lng, zoom, halfSpanDeg: Math.max(latSpan, lngSpan) / 2 };
}

/**
 * Should a moveend trigger a refetch? (profiled cause (c)). Yes when the
 * camera left ~20% of the last fetch's served radius or changed zoom band;
 * no for jitter pans inside coverage. CONSERVATIVE by design: the 15-30s
 * interval still polls regardless (cheap `unchanged` answers), so skipping
 * a redundant moveend fetch never lets data age beyond one interval.
 */
export function needsRefetch(prev: FetchFootprint | null, next: FetchFootprint): boolean {
  if (!prev) return true;
  if (Math.abs(next.zoom - prev.zoom) >= 0.5) return true;
  const servedRadiusDeg = Math.min(
    SERVE_RADIUS_MAX_DEG,
    Math.max(SERVE_RADIUS_MIN_DEG, prev.halfSpanDeg),
  );
  const dLat = Math.abs(next.lat - prev.lat);
  const dLng = Math.abs(next.lng - prev.lng) * Math.cos(((prev.lat + next.lat) / 2) * Math.PI / 180);
  const movedDeg = Math.sqrt(dLat * dLat + dLng * dLng);
  return movedDeg > 0.2 * servedRadiusDeg;
}

/**
 * Is a settled camera a NEW QUESTION for the feed? ([REPAIR] 2026-12-16)
 * Yes only when the view is covered by NEITHER the last good answer NOR the
 * last ask that failed. Asking again for a view the feed has just failed to
 * answer is not a new question: it is the same one, and the back-off timer
 * already owns its retry.
 *
 * Why the second half exists: while the feed is down `lastGood` cannot move,
 * so every settle away from it used to count as new. A camera that keeps
 * moving (the follow camera riding a selected plane) then asked on every
 * settle, held only by the one-per-5-s limit: read in the harness as an ask
 * every ~8 s for the rest of an outage, where the back-off allows one per
 * ~120 s (bisected to v1.0.1712, which changed when follow lets go).
 */
export function isNewQuestion(lastGood: FetchFootprint | null, lastFailedAsk: FetchFootprint | null, next: FetchFootprint): boolean {
  if (!needsRefetch(lastGood, next)) return false;
  if (lastFailedAsk && !needsRefetch(lastFailedAsk, next)) return false;
  return true;
}

// ── (d) screen-space write cadence ─────────────────────────────────────────
// A write is skipped only while the fastest thing the layer can hold could
// not have moved LIVE_WRITE_MAX_LAG_PX on screen since the positions now
// drawn were received. Nothing is thinned: the poll still runs, the newest
// payload is kept, and it is written the moment the rule stops holding (the
// next poll, or the camera settling on a closer view).

/** the most a drawn icon may trail its newest polled position, in CSS pixels */
export const LIVE_WRITE_MAX_LAG_PX = 2;
/** never hold a write longer than this, however wide the view: aircraft that
 *  appeared or left must show within a minute */
export const LIVE_WRITE_MAX_HOLD_MS = 60_000;
/** Fastest ground speed the aircraft layer plans for: 350 m/s (680 kt), above
 *  an airliner in a strong jet stream. A faster aircraft can trail by more
 *  than the pixel limit at wide zooms; nothing about it is hidden or guessed. */
export const AIR_MAX_GROUND_SPEED_MPS = 350;

const EARTH_CIRCUMFERENCE_M = 40_075_016.686;

/** ground metres per CSS pixel at a zoom and latitude (MapLibre's 512 px world tile) */
export function metersPerPixel(zoom: number, latDeg: number): number {
  const lat = Math.min(85, Math.abs(Number.isFinite(latDeg) ? latDeg : 0));
  return (EARTH_CIRCUMFERENCE_M * Math.cos((lat * Math.PI) / 180)) / (512 * 2 ** zoom);
}

/** How long drawn positions may stand before the fastest feature could be
 *  maxLagPx behind. 0 = no holding (unknown speed, or a bad zoom). */
export function liveWriteHoldMs(zoom: number, latDeg: number, maxSpeedMps: number | undefined, maxLagPx = LIVE_WRITE_MAX_LAG_PX): number {
  if (!(maxSpeedMps != null && maxSpeedMps > 0) || !Number.isFinite(zoom)) return 0;
  return Math.min(LIVE_WRITE_MAX_HOLD_MS, ((maxLagPx * metersPerPixel(zoom, latDeg)) / maxSpeedMps) * 1000);
}

/** What the source holds: when those positions were received, for which view,
 *  how many, and in which feed state (ok / partial / stale / filtered ...). */
export interface LiveWriteMark { at: number; view: string; count: number; state: string }

/** a count change above this fraction is drawn at once (a provider dropping out, a filter) */
export const LIVE_WRITE_COUNT_JUMP = 0.05;

/**
 * Must this poll's features be written to the source?
 * Yes when nothing is drawn yet, the view or the feed state changed, the count
 * jumped, or waiting for the NEXT poll (nextPollMs away) would let the drawn
 * positions stand longer than holdMs. So the pixel limit holds at every poll,
 * not only on average.
 */
export function shouldWriteLivePoints(prev: LiveWriteMark | null, next: LiveWriteMark, holdMs: number, nextPollMs: number): boolean {
  if (!prev) return true;
  if (!(holdMs > 0)) return true;
  if (prev.view !== next.view || prev.state !== next.state) return true;
  if (Math.abs(next.count - prev.count) > LIVE_WRITE_COUNT_JUMP * Math.max(prev.count, 1)) return true;
  return next.at - prev.at + Math.max(0, nextPollMs) > holdMs;
}

/** At a camera settle: a newer payload is being held and the view now shows
 *  its motion (the hold for THIS zoom has run out), so it is written now. */
export function heldWriteIsDue(drawn: LiveWriteMark | null, hasNewer: boolean, holdMs: number, now: number): boolean {
  return !!drawn && hasNewer && now - drawn.at >= holdMs;
}
