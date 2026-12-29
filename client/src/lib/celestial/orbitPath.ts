// orbitPath — which orbits the space frame draws as lines, and the switch for them (celestial v2 B3, 2026-07-18).
//
// THE LINE IS THE EPHEMERIS (charter: never invent a second one): the locus of the body's real positions over one orbital
// period, planets around the Sun, satellites as offsets from their parent, with the same perturbations the positions
// have. orbitCurve.ts works the points out and draws them, as fine as the zoom shows.
//
// SCALE PASS-THROUGH: scaleModel compresses a parentless body's distance from the Sun (direction kept) and hangs a
// satellite on its compressed parent at the true offset. The lines obey the same two rules, and the slider only moves
// points that are already worked out.

/** Coarse points per planet loop (1.875° of mean motion per piece). */
export const ORBIT_SAMPLES_PLANET = 192;
/** Coarse points per moon loop. */
export const ORBIT_SAMPLES_MOON = 96;

// ── persisted preference (the scaleModel/localStorage pattern) ──────────────

export const ORBIT_PATHS_PREF_KEY = "vt-celestial-orbits";

/** Default ON: the computed real orbits are part of the premium default
 *  view (they are RAW computed geometry with a stated source, not a
 *  prediction — no ladder gate applies). */
export function readOrbitPathsPref(): boolean {
  try {
    const raw = globalThis.localStorage?.getItem(ORBIT_PATHS_PREF_KEY);
    if (raw === "0") return false;
    if (raw === "1") return true;
  } catch { /* no storage — default */ }
  return true;
}

let orbitsOn: boolean = readOrbitPathsPref();
const listeners = new Set<() => void>();

export function getOrbitPathsPref(): boolean {
  return orbitsOn;
}

export function setOrbitPathsPref(on: boolean): void {
  if (on === orbitsOn) return;
  orbitsOn = on;
  try {
    globalThis.localStorage?.setItem(ORBIT_PATHS_PREF_KEY, on ? "1" : "0");
  } catch { /* best-effort */ }
  for (const fn of Array.from(listeners)) {
    try { fn(); } catch { /* listener owns its errors */ }
  }
}

export function subscribeOrbitPathsPref(fn: () => void): () => void {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}
