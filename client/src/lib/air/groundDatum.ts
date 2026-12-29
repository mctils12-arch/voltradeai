/** Curtain/ground-trace display-datum resolver (repair 2026-08-07, field
 *  report with phone screenshots: "the line for the terrain doesn't follow
 *  sometimes when it's over terrain").
 *
 *  The ground trace is drawn by the custom GL layer at a precomputed
 *  groundZ — it is NOT draped by MapLibre's terrain RTT — so it hugs the
 *  on-screen surface only as well as groundZ matches the RENDERED mesh.
 *  The old build preferred our own fixed-zoom DEM decode (lib/elevation,
 *  ~150 m/px) and used the mesh query only as a fallback: at far camera
 *  distances the rendered mesh is coarser LOD than that sample, so the
 *  trace visibly floated above valleys and cut through ridges. Meanwhile
 *  the moving tail used the OPPOSITE preference (mesh only), so the base
 *  datum jumped at the tail seam.
 *
 *  Resolution order, one rule for track AND tail:
 *   1. mesh query ≠ 0  → trust it: it IS the displayed surface.
 *   2. mesh query = 0 (tile not loaded — or genuinely sea level) → our own
 *      DEM sample × exaggeration. At true sea level the DEM is ≈0 too, so
 *      the ambiguity collapses; off-viewport (no mesh tiles ever) this is
 *      the only real reading — the round-17 sea-level-plunge fix survives.
 *   3. DEM tile still in flight → 0 now, pending=true so the caller's
 *      retry repaint refines it (established behavior).
 *  Below-sea-level terrain (negative mesh reading) is ≠ 0 and correctly
 *  taken from the mesh in step 1. */
export function resolveGroundDisplayZ(
  gMesh: number,
  gDem: number | null,
  altScale: number,
): { g: number; source: "mesh" | "dem" | "pending" } {
  if (gMesh !== 0 && Number.isFinite(gMesh)) return { g: gMesh, source: "mesh" };
  if (gDem != null && Number.isFinite(gDem)) return { g: gDem * altScale, source: "dem" };
  return { g: 0, source: "pending" };
}

/**
 * Hold the last-known-good ground rather than rendering a fabricated zero.
 *
 * `resolveGroundDisplayZ` has THREE outcomes and the third is the one that
 * bites: `pending` means neither the rendered mesh nor our own DEM has
 * answered for this position yet, and it carries `g: 0`. Using that 0 as if
 * it were a measurement renders "unknown ground" as "sea level".
 *
 * That matters because the mesh half is CAMERA-COUPLED —
 * map.queryTerrainElevation() only answers where mesh tiles are currently
 * loaded, and which tiles are loaded depends on camera position, angle and
 * zoom. So a pure camera move can flip a position from mesh-known to
 * pending, snapping its ground anchor from real terrain height to 0. For the
 * flight tail that degenerates the quad and the aircraft at the end of the
 * track disappears until the camera stops and tiles reload.
 *
 * Law V: render last-known state, swap when the real value lands. Never
 * substitute a fabricated zero for a value that has not arrived.
 */
export function holdGroundZ(
  resolved: { g: number; source: "mesh" | "dem" | "pending" },
  fallbackG?: number | null,
): { g: number; held: boolean } {
  if (resolved.source === "pending" && fallbackG != null && Number.isFinite(fallbackG)) {
    return { g: fallbackG, held: true };
  }
  return { g: resolved.g, held: false };
}

/** How far from the last known ground height it still stands in (degrees). */
export const GROUND_HOLD_DEG = 0.5;

/** THE GROUND UNDER A MOVING POINT, HELD ACROSS A TILE EDGE. On the flat map a
 *  plane is drawn at its height above the ground, and that ground comes from
 *  elevation tiles. Each time the selected plane crossed into a tile still on
 *  its way the ground read as 0, so the plane, the end of its curtain and the
 *  camera on it stepped up by the terrain's height (1,600 m over Denver) and
 *  back down when the tile landed. The last known height stands in instead
 *  while it is near; with none, 0 as before. One instance per moving thing. */
export class GroundHold {
  private last: { lon: number; lat: number; g: number } | null = null;
  read(lon: number, lat: number, g: number | null): number {
    if (g != null && Number.isFinite(g)) { this.last = { lon, lat, g }; return g; }
    const l = this.last;
    return l && Math.abs(l.lat - lat) <= GROUND_HOLD_DEG && Math.abs(l.lon - lon) <= GROUND_HOLD_DEG ? l.g : 0;
  }
}

/** the lift ends this high above the ground, m */
export const LIFT_ENDS_M = 3000;

/** WHERE A HEIGHT STANDS OVER GROUND THAT IS DRAWN TALLER THAN IT IS (2026-12-28). The 3D ground is stretched (1.3
 *  times unless changed) and planes are not, since a jet at cruise must not shoot up when the slider moves. So a plane
 *  low over high ground was inside the ground, and was put on it: at Denver, 5,400 ft up, everything below 1,600 ft
 *  above the airport slid along the ground, and a landing ended 5 miles before the runway. Near the ground a height now
 *  counts from the ground as drawn; that lift shrinks with the height above it and is gone at LIFT_ENDS_M.
 *  Never below the ground drawn, and a higher plane is always drawn higher. `groundZ` is as drawn. */
export function overStretchedGround(altM: number, groundZ: number, scale: number): number {
  const real = groundZ / (scale > 0 ? scale : 1), lift = groundZ - real, h = altM - real;
  if (h <= 0) return groundZ;
  const ends = Math.max(LIFT_ENDS_M, 2 * lift);
  return h >= ends ? altM : altM + lift * (1 - h / ends);
}
