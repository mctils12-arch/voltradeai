// FLIGHT TRACK MODEL — the data core of the 3D flight-track visualization
// (design_handoff_flight_track_3d, human-approved prototype, installed
// 2026-07-20). Pure math, no GL, no React — unit-testable with `npx tsx
// --test` like every lib in this directory.
//
// One model feeds four consumers (the prototype's "State Management"
// contract: samples {t, lon, lat, altM, terrainM, gsKt, vsFpm} shared by
// the curtain, the altitude line, the profile chart and the flight-card
// readouts — terrain sampled ONCE per point, reused everywhere):
//
// - buildTrackSamples: archived fixes (1–5 min apart at cruise) densified
//   to ~TRACK_DENSIFY_M meter spacing by LINEAR interpolation between real
//   fixes. HONESTY: linear only — straight segments join real recorded
//   fixes, never smoothed into invented curves (the existing card promise;
//   the prototype's Catmull-Rom smoothing is for its synthetic demo track,
//   not for real ADS-B data). Fixes without a broadcast altitude become
//   honest GAPS (gap: true) — the curtain and 3D line break there.
// - altRampColor: the handoff's altitude ramp — low teal #38d1c1 → mid
//   blue #4da3ff → high violet #a06bff, linear in two halves, mapped
//   min→max across the visible track.
// - sampleAt: time-interpolated sample for playback/scrub (the profile
//   playhead and the 3D replay marker are the same position by
//   construction).
// - gs/vs derivation: the archive stores {t, lat, lon, alt} only — ground
//   speed and vertical speed are DERIVED from neighboring fixes exactly
//   like the prototype derives them from its samples (label: derived, not
//   broadcast; the live card prefers the feed's broadcast velocity when
//   present).

/** Archived track point (client/src/lib/air/breadcrumbs.ts TrackPoint):
 *  t epoch seconds, la/lo degrees, al meters MSL (null/undefined = the
 *  altitude wasn't broadcast — an honest gap, never invented). t is
 *  optional to match the wire type; fixes without a time are dropped. */
export interface RawTrackPoint {
  t?: number;
  la: number;
  lo: number;
  al?: number | null;
  /** true = breadcrumbs.ts's ALTITUDE HOLD carried this altitude forward
   *  from the last real broadcast (mergeTrackWithCrumbs output only —
   *  never set on archived fixes). Passed through so downstream consumers
   *  (the profile chart) can mark the reading, never display it as fresh. */
  held?: boolean;
  /** a past flight's record says it stood on the ground here (al is null) */
  ground?: boolean;
  /** the edge of a hole in a past flight's record, not a position (lib/air/pastFlight) */
  silent?: boolean;
}

/** One densified sample — everything downstream consumers need. */
export interface TrackSample {
  /** epoch seconds */
  t: number;
  lon: number;
  lat: number;
  /** meters MSL (REAL, unexaggerated). NaN when inside an altitude gap. */
  altM: number;
  /** true = this sample sits in a no-altitude gap (curtain/line break). */
  gap: boolean;
  /** true = the altitude reading here is carried forward from the last
   *  real broadcast (breadcrumbs.ts ALTITUDE HOLD), not a fresh fix —
   *  interpolated samples inherit it from either bracketing fix. Never
   *  set from the archive; only mergeTrackWithCrumbs's live merge sets
   *  it. Consumers must not draw held spans identically to real data. */
  held: boolean;
  /** on the ground here: its height is the field's own */
  ground?: boolean;
  /** derived ground speed, knots (from neighboring fixes). */
  gsKt: number;
  /** derived vertical speed, feet per minute (from neighboring fixes). */
  vsFpm: number;
}

/** ~meter spacing the terrain under the track is re-sampled at (the
 *  handoff's "every ~120 m" — the drape rule that keeps ridges from
 *  opening gaps under the curtain). */
export const TRACK_DENSIFY_M = 120;

/** Hard cap on densified samples per track (a 500-fix archive track can
 *  span >1000 km; spacing degrades gracefully instead of unbounded
 *  geometry). 6000 samples ≈ 720 km at full 120 m fidelity. */
export const TRACK_MAX_SAMPLES = 6000;

const R_EARTH_M = 6371008.8;
const D2R = Math.PI / 180;

// ── current-flight trim (human 2026-07-20: the ALTITUDE/TIME chart "doesn't
// have that data" — the archive serves up to 48h, so a plane that flew,
// PARKED for hours (no broadcast altitude on the ground), then flew again
// rendered as two slivers around a giant honest gap. The display track —
// chart AND 3D trail — shows the CURRENT flight; the archive keeps
// everything.) ────────────────────────────────────────────────────────────

/** a fix-to-fix hole longer than this = out of coverage / a different
 *  flight — the newest contiguous block wins. */
export const FLIGHT_SPLIT_GAP_SEC = 45 * 60;
/** a sustained no-altitude dwell this long (parked at the gate — ground
 *  fixes rarely carry baro altitude) splits flights when airborne fixes
 *  exist after it. */
export const FLIGHT_GROUND_DWELL_SEC = 15 * 60;
/** an entirely ground-dwelling track (never airborne in the window) keeps
 *  only this trailing slice — 48h of parked dots is noise, not a flight. */
export const FLIGHT_PARKED_KEEP_SEC = 60 * 60;

/**
 * Trim raw archived fixes to the CURRENT flight. Pure; returns the input
 * array when nothing needs trimming. Boundaries, newest wins:
 *  1. a time hole > FLIGHT_SPLIT_GAP_SEC;
 *  2. a no-altitude dwell ≥ FLIGHT_GROUND_DWELL_SEC with airborne fixes
 *     after it (the dwell's last fix is KEPT — one ground point leads into
 *     the takeoff);
 *  3. never airborne at all → the trailing FLIGHT_PARKED_KEEP_SEC.
 */

/** In the air: high up, or moving at flying speed with a height sent. A height alone does not say it: many planes go
 *  on sending one, 0 ft or the field's, at the gate, and heard again there after a silence one stood on the card as
 *  a flight of its own (seen live 2026-12-28: a landed A321 whose track shrank to the last 40 seconds). */
function flew(pts: readonly RawTrackPoint[]): boolean {
  return pts.some((p, i) => p.al != null && (p.al > 3000 || (i > 0 && pts[i - 1].al != null && (p.t as number) > (pts[i - 1].t as number)
    && distMeters(pts[i - 1].la, pts[i - 1].lo, p.la, p.lo) / ((p.t as number) - (pts[i - 1].t as number)) > 40)));
}

/** CURTAIN TRUTH (repro-proven 2026-08-11, recon run 6): for a plane that
 *  LANDED hours ago, trimToCurrentFlight's newest block is the post-landing
 *  taxi/parked sliver — the altitude chart showed the flight while the map
 *  curtain got 253 ground samples (sub-pixel beyond ~z11), reading as "the
 *  curtain disappeared". When the newest block never flew, re-trim from the
 *  newest AIRBORNE fix so the last flight draws, and keep the trailing
 *  ground fixes for continuity to the parked position. A track with no
 *  airborne fix anywhere (pure ground log) keeps the old behavior. */
export function trimToCurrentFlightWithAirborne(raw: RawTrackPoint[]): RawTrackPoint[] {
  const cur = trimToCurrentFlight(raw);
  if (flew(cur)) return cur;
  // the newest fix in the air before this block on the ground
  let k = -1;
  for (let i = raw.length - 1; i > 0; i--) {
    if (raw[i].al != null && raw[i - 1].al != null && flew([raw[i - 1], raw[i]])) { k = i; break; }
  }
  if (k < 0) return cur;
  const flight = trimToCurrentFlight(raw.slice(0, k + 1));
  return flight.concat(raw.slice(k + 1));
}

export function trimToCurrentFlight(raw: RawTrackPoint[]): RawTrackPoint[] {
  const pts = raw.filter((p) => p != null && Number.isFinite(p.t));
  if (pts.length < 2) return raw;
  let start = 0;
  // newest hard time hole
  for (let i = pts.length - 1; i > 0; i--) {
    if ((pts[i].t as number) - (pts[i - 1].t as number) > FLIGHT_SPLIT_GAP_SEC) { start = i; break; }
  }
  // newest sustained ground dwell with flight after it
  let runEnd = -1; // newest index of the current no-altitude run
  for (let i = pts.length - 1; i >= start; i--) {
    if (pts[i].al == null) {
      if (runEnd < 0) runEnd = i;
    } else if (runEnd >= 0) {
      const span = (pts[runEnd].t as number) - (pts[i + 1].t as number);
      if (span >= FLIGHT_GROUND_DWELL_SEC && runEnd < pts.length - 1) {
        start = Math.max(start, runEnd); // keep the dwell's LAST fix
        break;
      }
      runEnd = -1;
    }
  }
  let out = start > 0 ? pts.slice(start) : pts;
  // never airborne → trailing slice only
  if (!out.some((p) => p.al != null)) {
    const tEnd = out[out.length - 1].t as number;
    const cut = out.findIndex((p) => (p.t as number) >= tEnd - FLIGHT_PARKED_KEEP_SEC);
    if (cut > 0) out = out.slice(cut);
  }
  return out.length === raw.length ? raw : out;
}

/** Great-circle meters between two fixes (haversine — the spacing ruler). */
export function distMeters(la1: number, lo1: number, la2: number, lo2: number): number {
  const phi1 = la1 * D2R, phi2 = la2 * D2R;
  const dphi = (la2 - la1) * D2R, dlam = (lo2 - lo1) * D2R;
  const a = Math.sin(dphi / 2) ** 2 + Math.cos(phi1) * Math.cos(phi2) * Math.sin(dlam / 2) ** 2;
  return 2 * R_EARTH_M * Math.asin(Math.min(1, Math.sqrt(a)));
}

const MS_TO_KT = 1.94384;
const M_TO_FT = 3.28084;

/** Pure: a longitude part of the way from one to the next, the short way over the date line. The long way drew a flight
 *  to Tokyo a second line around the whole earth, and a replay flew along it. */
export function lonBetween(a: number, b: number, u: number): number {
  const d = b - a, lon = a + (d > 180 ? d - 360 : d < -180 ? d + 360 : d) * u;
  return lon > 180 ? lon - 360 : lon < -180 ? lon + 360 : lon;
}

/**
 * Densify raw archived fixes to ~TRACK_DENSIFY_M spacing (linear lat/lon/alt
 * interpolation between consecutive REAL fixes; per-fix sample count comes
 * from great-circle distance) and derive gs (kt) / vs (fpm) per sample from
 * a ±2-fix window over the RAW fixes (the prototype's derivation, applied
 * to real data). Consecutive-fix pairs where either end lacks altitude
 * produce gap samples: position/time still present (the profile chart's
 * terrain floor continues) but altM = NaN and gap = true.
 *
 * Returns samples plus the altitude range over non-gap samples (the ramp's
 * min→max mapping domain).
 */
export function buildTrackSamples(raw: RawTrackPoint[]): {
  samples: TrackSample[];
  altMin: number;
  altMax: number;
} {
  const fixes = raw
    .filter((p) => p != null && Number.isFinite(p.la) && Number.isFinite(p.lo) && Number.isFinite(p.t))
    .map((p) => ({ t: p.t as number, la: p.la, lo: p.lo, al: p.al ?? null, held: !!p.held, ground: !!p.ground || p.al === 0 })); // 0 is how a fix on the ground is stored
  if (fixes.length === 0) return { samples: [], altMin: 0, altMax: 0 };

  // derived rates at each RAW fix (±2 window like the prototype)
  const gs: number[] = new Array(fixes.length).fill(0);
  const vs: number[] = new Array(fixes.length).fill(0);
  for (let i = 0; i < fixes.length; i++) {
    const a = fixes[Math.max(0, i - 2)];
    const b = fixes[Math.min(fixes.length - 1, i + 2)];
    const dt = b.t - a.t;
    // the rate is a plane's in the air: none on the ground, and the last seconds of a flight are not measured down to
    // the runway's own height, which is no height the plane sent
    let va = i, vb = i;
    while (va > 0 && i - va < 2 && !fixes[va - 1].ground) va--;
    while (vb < fixes.length - 1 && vb - i < 2 && !fixes[vb + 1].ground) vb++;
    if (dt > 0) {
      gs[i] = (distMeters(a.la, a.lo, b.la, b.lo) / dt) * MS_TO_KT;
    }
    const p = fixes[va], q = fixes[vb];
    if (!fixes[i].ground && q.t > p.t && p.al != null && q.al != null) vs[i] = ((q.al - p.al) / (q.t - p.t)) * M_TO_FT * 60;
  }

  // total distance → adaptive spacing under the sample cap
  let total = 0;
  for (let i = 1; i < fixes.length; i++) {
    total += distMeters(fixes[i - 1].la, fixes[i - 1].lo, fixes[i].la, fixes[i].lo);
  }
  const spacing = Math.max(TRACK_DENSIFY_M, total / Math.max(1, TRACK_MAX_SAMPLES - fixes.length));

  const out: TrackSample[] = [];
  const push = (t: number, lon: number, lat: number, altM: number | null, g: number, v: number, held: boolean, ground: boolean) => {
    out.push({
      t, lon, lat,
      altM: altM == null ? NaN : altM,
      gap: altM == null,
      held,
      gsKt: g, vsFpm: v,
      ...(ground ? { ground } : {}),
    });
  };

  for (let i = 0; i < fixes.length; i++) {
    const f = fixes[i];
    push(f.t, f.lo, f.la, f.al ?? null, gs[i], vs[i], f.held, f.ground);
    if (i + 1 >= fixes.length) break;
    const n = fixes[i + 1];
    const segM = distMeters(f.la, f.lo, n.la, n.lo);
    const steps = Math.min(512, Math.floor(segM / spacing));
    const segGap = f.al == null || n.al == null; // either end silent → gap
    // interpolated points inherit HELD from either bracketing fix — an
    // interior point between a held reading and a real one is itself not
    // a fresh broadcast, so it must not render as solid data either.
    const segHeld = f.held || n.held;
    for (let s = 1; s <= steps; s++) {
      const u = s / (steps + 1);
      push(
        f.t + (n.t - f.t) * u,
        lonBetween(f.lo, n.lo, u),
        f.la + (n.la - f.la) * u,
        segGap ? null : (f.al as number) + ((n.al as number) - (f.al as number)) * u,
        gs[i] + (gs[i + 1] - gs[i]) * u,
        segGap ? 0 : vs[i] + (vs[i + 1] - vs[i]) * u,
        segHeld, f.ground && n.ground,
      );
    }
  }

  let altMin = Infinity, altMax = -Infinity;
  for (const s of out) {
    if (s.gap) continue;
    if (s.altM < altMin) altMin = s.altM;
    if (s.altM > altMax) altMax = s.altM;
  }
  if (!Number.isFinite(altMin)) { altMin = 0; altMax = 0; }
  return { samples: out, altMin, altMax };
}

// ── altitude color ramp (the handoff's exact stops) ─────────────────────────
/** low teal #38d1c1 */
export const RAMP_LO: [number, number, number] = [0x38 / 255, 0xd1 / 255, 0xc1 / 255];
/** mid blue #4da3ff */
export const RAMP_MID: [number, number, number] = [0x4d / 255, 0xa3 / 255, 0xff / 255];
/** high violet #a06bff */
export const RAMP_HI: [number, number, number] = [0xa0 / 255, 0x6b / 255, 0xff / 255];

/** Curtain fill opacity (handoff: "same color at 34% opacity"). */
export const CURTAIN_ALPHA = 0.34;

/** Curtain bottom-vertex color multiplier (handoff: top × [0.25, 0.28, 0.45]
 *  — darkens toward the ground so the wall reads as a shaded curtain). */
export const CURTAIN_BOTTOM_MUL: [number, number, number] = [0.25, 0.28, 0.45];

/** Ground trace color #1e5fd6 (the draped topo-following line). */
export const TRACE_RGBA: [number, number, number, number] =
  [0x1e / 255, 0x5f / 255, 0xd6 / 255, 1];

/** meters the curtain's foot goes below the ground, and the ground line stays above it. Both 0 since 2026-12-28: they
 *  were 40 and 16, to keep hills from cutting through, but nothing here is hidden by the ground (flightTrackLayer
 *  selectedTrackDepthTest). So close up a plane on the runway had a wall under it going 40 m into the ground and its
 *  ground line 16 m up, over its own roof. */
export const CURTAIN_BELOW_TERRAIN_M = 0;
export const TRACE_ABOVE_TERRAIN_M = 0;

/** altitude line ribbon width, px (handoff: "~4 px"). */
export const ALT_LINE_WIDTH_PX = 4;

/** ground trace ribbon width, px (handoff: "width ~3 px"). */
export const TRACE_WIDTH_PX = 3;

/** TIME-ZONE CROSSING mark (human 2026-08-11: "display it on the slider and
 *  the curtain as a different color line"): amber #ffcc66 — off the
 *  teal→violet altitude ramp AND off the tz map-line palette's context, so
 *  the vertical mark reads as an event, not track data. */
export const TZ_MARK_RGBA: [number, number, number, number] =
  [0xff / 255, 0xcc / 255, 0x66 / 255, 0.9];

/** tz crossing mark ribbon width, px. */
export const TZ_MARK_WIDTH_PX = 2.5;

/** THE altitude scale of every drawn flight track, metres MSL (0 to about
 *  41,000 ft): one colour is one altitude, on every flight and for as long as
 *  the track grows. The selected flight's curtain normalized over its own
 *  min..max until 2026-12-27, so level cruise showed the full ramp for a few
 *  feet of wobble and recoloured itself with each new extreme. */
export const TRACK_ALT_DOMAIN_M: [number, number] = [0, 12500];

/**
 * Altitude (m MSL) → [r,g,b] on the handoff ramp, min→max normalized over the
 * given domain (callers pass TRACK_ALT_DOMAIN_M), linear in two halves
 * (lo→mid then mid→hi).
 */
export function altRampColor(altM: number, altMin: number, altMax: number): [number, number, number] {
  const span = altMax - altMin;
  const t = span > 0 ? Math.min(1, Math.max(0, (altM - altMin) / span)) : 0.5;
  const lerp = (a: [number, number, number], b: [number, number, number], u: number):
      [number, number, number] =>
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
  return t < 0.5 ? lerp(RAMP_LO, RAMP_MID, t * 2) : lerp(RAMP_MID, RAMP_HI, (t - 0.5) * 2);
}

/**
 * GEOMETRY DECIMATION (rendering_motion_overhaul.md "Remaining queue" item
 * 2, PR8b's own reserved NEXT step): `buildTrackVertices` (flightTrackLayer.ts)
 * has a hard GPU feature cap (FT_MAX_FEATURES) it only REPORTS when exceeded
 * — decimating there was ruled out because `tzMarkIdx` indexes directly into
 * the geometry-input arrays, and dropping samples inside the vertex builder
 * would desync the v1.0.671 timezone marks. This is the correct home instead
 * — TRACK ASSEMBLY, one level up, pure and index-safe: `decimateForCap`
 * chooses which samples survive, `remapIndices` carries any index computed
 * against the FULL sample array (tz crossings) onto the decimated one.
 *
 * Callers keep the full-resolution `samples`/derived arrays for anything
 * that isn't GPU-bounded (the profile chart, scrub/tail continuity, which
 * index by `samples.length` and must stay full-resolution) and only apply
 * `decimateForCap` to the subset actually handed to the 3D layer.
 */

/**
 * Ascending indices into `samples` to keep so the count fits `maxPoints`,
 * preserving the first and last sample and any GAP-STATE TRANSITION (a
 * dropped altitude gap boundary would visibly move where the curtain
 * breaks) regardless of spacing. Spacing between kept points is DERIVED
 * from the track's own total great-circle length — `total / (maxPoints-1)`
 * — rather than a fixed constant, so the result is never more aggressive
 * than the cap actually requires and a track already under `maxPoints`
 * decimates to nothing (identity). A gap-dense track can still end up over
 * `maxPoints` (every transition is kept unconditionally); the caller's
 * existing `reportTrackPointCap` surfaces that residual honestly rather
 * than this function silently dropping a real gap boundary to force an
 * exact count.
 */
export function decimateForCap(samples: TrackSample[], maxPoints: number): number[] {
  const n = samples.length;
  const identity = () => Array.from({ length: n }, (_, i) => i);
  if (n <= maxPoints || maxPoints < 2) return identity();
  let total = 0;
  for (let i = 1; i < n; i++) {
    total += distMeters(samples[i - 1].lat, samples[i - 1].lon, samples[i].lat, samples[i].lon);
  }
  const targetSpacingM = total / (maxPoints - 1);
  if (targetSpacingM <= 0) return identity();
  const kept: number[] = [0];
  let lastLat = samples[0].lat, lastLon = samples[0].lon, lastGap = samples[0].gap;
  for (let i = 1; i < n - 1; i++) {
    const s = samples[i];
    const d = distMeters(lastLat, lastLon, s.lat, s.lon);
    if (d >= targetSpacingM || s.gap !== lastGap) {
      kept.push(i);
      lastLat = s.lat; lastLon = s.lon; lastGap = s.gap;
    }
  }
  kept.push(n - 1);
  return kept;
}

/**
 * Remaps indices computed against the FULL sample array (e.g. tz-crossing
 * `idx`) onto a decimated array, by nearest surviving index. `kept` must be
 * ascending (as `decimateForCap` returns). Pure; a mark whose exact sample
 * was dropped lands on whichever neighbor — kept-before or kept-after — is
 * numerically closer, so the amber line still sits within one decimation
 * step of the true crossing rather than being lost.
 */
export function remapIndices(idx: number[], kept: number[]): number[] {
  const m = kept.length;
  return idx.map((v) => {
    if (m === 0) return 0;
    if (v <= kept[0]) return 0;
    if (v >= kept[m - 1]) return m - 1;
    let lo = 0, hi = m - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (kept[mid] <= v) lo = mid; else hi = mid;
    }
    return (v - kept[lo] <= kept[hi] - v) ? lo : hi;
  });
}

/**
 * Time-interpolated sample for playback/scrub. Clamps to the track's time
 * range. Interpolating INTO or OUT OF a gap keeps position but reports
 * gap=true (readouts show "—", the marker keeps moving — position is real,
 * altitude honestly unknown).
 */
export function sampleAt(samples: TrackSample[], t: number): TrackSample | null {
  const n = samples.length;
  if (n === 0) return null;
  if (t <= samples[0].t) return samples[0];
  if (t >= samples[n - 1].t) return samples[n - 1];
  // binary search for the bracketing pair
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = samples[lo], b = samples[hi];
  const dt = b.t - a.t;
  const u = dt > 0 ? (t - a.t) / dt : 0;
  const gap = a.gap || b.gap;
  return {
    t,
    lon: lonBetween(a.lon, b.lon, u),
    lat: a.lat + (b.lat - a.lat) * u,
    altM: gap ? NaN : a.altM + (b.altM - a.altM) * u,
    gap,
    held: a.held || b.held,
    ...(a.ground && b.ground ? { ground: true } : {}),
    gsKt: a.gsKt + (b.gsKt - a.gsKt) * u,
    vsFpm: gap ? 0 : a.vsFpm + (b.vsFpm - a.vsFpm) * u,
  };
}

/** Track heading (deg, 0=N clockwise) at time t — the tangent direction the
 *  replay marker's nose points along (handoff §4: "nose along track
 *  tangent"). Looks a few seconds ahead like the prototype. */
export function headingAt(samples: TrackSample[], t: number, aheadSec = 4): number | null {
  const a = sampleAt(samples, t);
  const b = sampleAt(samples, t + aheadSec);
  if (!a || !b) return null;
  const dLon = (b.lon - a.lon) * Math.cos(((a.lat + b.lat) / 2) * D2R);
  const dLat = b.lat - a.lat;
  if (dLon === 0 && dLat === 0) return null;
  return (Math.atan2(dLon, dLat) / D2R + 360) % 360;
}
