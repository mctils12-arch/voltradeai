// DETAIL CARD — the one card every /data feature opens (owner, 2026-12-15, by
// voice on his Galaxy S24): "the details UI needs to be one full card with all
// the information that you just scroll up and down, instead of the dropdowns
// ... mobile takes up the entire screen anyway ... have a show-the-map button",
// "when you click X I can't see where the airplane is", and "the tracked logs
// from the past — no little plus button ... a section of tracked logs, with a
// way to expand and scroll through all of them".
//
// The card itself is rendered once in pages/datamap.tsx for every layer kind
// (aircraft, vessels, satellites, power lines, cables, pipelines, sites …);
// this module holds the parts of its contract that are logic rather than
// markup, so they are tested without a browser:
//
//   - CARD_FULL_QUERY: at phone width (< 768 px, the card's own breakpoint,
//     the same one panelLayout uses for dragging) the card is FULL-SCREEN —
//     one page, every section open, no DETAILS expander;
//   - MIN_HIT_PX: the finger-sized floor every control in the card meets on a
//     phone (DESIGN.md requirement 4; the harness measures it);
//   - the flight-log rows: newest first, the first TRIPS_PREVIEW shown, "Show
//     all" expands in place.

import { useSyncExternalStore } from "react";

/** The card's phone layout: full-screen, every section open. Matches the
 *  .vt-site-card phone media block in index.css (max-width: 767px). */
export const CARD_FULL_QUERY = "(max-width: 767px)";

/** Smallest tappable box (CSS px) for any control in the card on a phone. */
export const MIN_HIT_PX = 44;

/** Flight-log rows shown before "Show all". */
export const TRIPS_PREVIEW = 5;

function mql(): MediaQueryList | null {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return null;
  return window.matchMedia(CARD_FULL_QUERY);
}

function subscribe(cb: () => void): () => void {
  const m = mql();
  if (!m) return () => {};
  m.addEventListener?.("change", cb);
  return () => m.removeEventListener?.("change", cb);
}

/** true at phone width: the detail card is a full-screen page. */
export function isCardFull(): boolean {
  return !!mql()?.matches;
}

/** React hook form of isCardFull — re-renders when the width crosses 768. */
export function useCardFull(): boolean {
  return useSyncExternalStore(subscribe, isCardFull, () => false);
}

/** The card always opens with its body shown on a phone; on a wider screen a
 *  card with a chip row opens compact and its DETAILS expander opens the rest
 *  (owner 2026-12-08, unchanged on desktop). */
export function bodyShown(full: boolean, detailsOpen: boolean): boolean {
  return full || detailsOpen;
}

/** One archived trip as the trips endpoint returns it (server/aircraftTrips.ts). */
export interface TripLike {
  start_t: number;
  end_t?: number;
  duration_s: number;
  is_flight?: boolean;
  quality?: string | null;
  from_airport?: { id?: string | null } | null;
  to_airport?: { id?: string | null } | null;
  verified?: boolean;
  max_alt_m?: number | null;
}

/** Flights only (ground logs are counted, never listed), newest first. */
export function flightsOf<T extends TripLike>(trips: T[]): T[] {
  return trips.filter((t) => t.is_flight !== false).slice().sort((a, b) => b.start_t - a.start_t);
}

/** The rows on screen: the newest TRIPS_PREVIEW, or every flight once "Show all" is on. */
export function visibleTrips<T>(flights: T[], showAll: boolean): T[] {
  return showAll ? flights : flights.slice(0, TRIPS_PREVIEW);
}

/** "1h05" / "42m" — durations are lower bounds (thinned sampling). */
export function fmtTripDuration(durationS: number): string {
  const m = Math.max(0, Math.round(durationS / 60));
  return m >= 60 ? `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}` : `${m}m`;
}

/** "KSEA → KAUS ✓" when both airports are known, else null. */
export function tripRoute(t: TripLike): string | null {
  const a = t.from_airport?.id, b = t.to_airport?.id;
  if (!a || !b) return null;
  return `${a} → ${b}${t.verified ? " ✓" : ""}`;
}

/** "Show all 23 flights" / "Show fewer" — null when there is nothing more. */
export function showAllLabel(total: number, showAll: boolean): string | null {
  if (total <= TRIPS_PREVIEW) return null;
  return showAll ? "Show fewer" : `Show all ${total} flights`;
}
