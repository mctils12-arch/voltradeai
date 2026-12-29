// terrainCamera — keeps the camera above the ground while 3D terrain is on.
//
// THE BUG (measured on the live site 2026-12-27, v1.0.1793, Grand Canyon at
// zoom 13.2, pitch 72): the camera sat inside the canyon rim and the screen
// filled with vertical stripes and black holes. The auto-tilt's old 58° cap
// ("steeper landings clip the camera INTO terrain — a smeared wall") was a
// way around it. maplibre-gl 5.24 has a guard for this
// (Camera._elevateCameraIfInsideTerrain), but on the globe projection, this
// site's default, it can never fire. Four separate causes, each read in the
// installed source and seen on the live page:
//   1. TransformHelper.getCameraAltitude divides by _pixelPerMeter, which only
//      MercatorTransform sets, on its OWN helper. On a GlobeTransform it is
//      undefined, the altitude is NaN, and `NaN < ground` is false;
//   2. the guard looks the ground up at the fractional zoom, which names no
//      tile, so the answer is usually 0;
//   3. it raises the camera to exactly the ground height, which still clips
//      into the mesh: there is no clearance;
//   4. easeTo and flyTo set _elevationFreeze and clear it only when the caller
//      asked for freezeElevation, so after one ordinary ease the centre's
//      height is never followed again and the next jump lands at the old
//      height (Rainier's slope at 2,431 m was drawn from sea level).
// And one more on the same path: GlobeTransform.recalculateZoomAndCenter
// updates its two inner transforms but not itself, so on release of a drag
// over relief the view jumped by the height difference of the old and the new
// centre.
//
// A CENTRE THAT IS NOT ON THE GROUND (2026-12-29). The satellite camera holds the centre at the craft's height and goes
// under it. This guard took that centre for a spot on the ground: past the horizon it found the camera "underground" and
// jumped the map to a flat view at sea level, the satellite camera put its own back on the next frame, and the jump's
// 'moveend' called the guard again. A wrong picture every 120 ms, all its tiles loaded and thrown away each time, for as
// long as the view stayed there: the owner saw flicker, then a page that no longer answered. So while the globe's centre
// is raised the guard stands aside (the satellite camera has its own floor, craftPose.rangeUnderKm), and a centre someone
// holds at a height of their own (a followed plane, ship or helicopter) is judged, and jumped, at that height.
//
// HOW IT ATTACHES. One instance method on this map is replaced (the guard
// above, called once per camera update by MapLibre itself, so this adds no
// map-event camera work), 'moveend' releases the stuck freeze, and the
// arrival of an elevation tile under a resting camera re-checks once,
// debounced. dispose() puts everything back. If a MapLibre upgrade moves any
// of the internals, install returns null and the map behaves as stock;
// terrainCamera.test.ts pins them against the installed build.

import { isGlobeCenterElevationActive } from "./orbital/globeCenterElevation";

export interface LngLatLike { lng: number; lat: number }

/** The camera as this module needs it. Distances in metres, angles in degrees. */
export interface CameraPose {
  center: LngLatLike;
  zoom: number;
  pitch: number;
  bearing: number;
  /** distance from the camera to the centre, in screen pixels */
  distPx: number;
  /** world size at zoom 0, in pixels (512 in MapLibre) */
  tileSize: number;
}

export const CLEARANCE = {
  /** share of the camera's distance to what it looks at */
  RATIO: 0.09,
  MIN_M: 25,
  /** beside a craft the camera holds, on an airfield's flat ground */
  HELD_MIN_M: 2,
  MAX_M: 900,
} as const;

const EARTH_CIRCUMFERENCE_M = 40_075_016.686;
const RAD = Math.PI / 180;

/** How high above the ground the camera must stay at this viewing distance. `minM`: at the least. */
export function clearanceM(distM: number, minM: number = CLEARANCE.MIN_M): number {
  return Math.min(CLEARANCE.MAX_M, Math.max(minM, distM * CLEARANCE.RATIO));
}

/** Metres from the camera to the centre it looks at. */
export function cameraDistanceM(p: CameraPose): number {
  return (p.distPx * EARTH_CIRCUMFERENCE_M * Math.cos(p.center.lat * RAD)) / (p.tileSize * Math.pow(2, p.zoom));
}

/** The point on the map straight under the camera. */
export function underCamera(p: CameraPose): LngLatLike {
  const back = Math.sin(p.pitch * RAD) * cameraDistanceM(p);
  const mPerDegLat = EARTH_CIRCUMFERENCE_M / 360;
  const lat = Math.max(-85, Math.min(85, p.center.lat - (back * Math.cos(p.bearing * RAD)) / mPerDegLat));
  const lng = p.center.lng - (back * Math.sin(p.bearing * RAD)) / (mPerDegLat * Math.cos(p.center.lat * RAD));
  return { lng, lat };
}

/** The pitch and zoom that lift the camera straight up to its clearance while
 *  it keeps looking at the same spot, or null when it is high enough. */
export function liftCamera(p: CameraPose, centerElevM: number, groundM: number, minM?: number): { pitch: number; zoom: number } | null {
  const dist = cameraDistanceM(p);
  if (!Number.isFinite(dist) || !Number.isFinite(centerElevM) || !Number.isFinite(groundM)) return null;
  const alt = Math.cos(p.pitch * RAD) * dist + centerElevM;
  const need = groundM + clearanceM(dist, minM);
  if (alt >= need) return null;
  const back = Math.sin(p.pitch * RAD) * dist;
  const up = need - centerElevM; // > 0: alt < need and alt >= centerElev at pitch <= 90
  const newDist = Math.hypot(back, up);
  if (!(newDist > 0) || !(up > 0)) return null;
  return { pitch: Math.atan2(back, up) / RAD, zoom: p.zoom + Math.log2(dist / newDist) };
}

// ── attaching to MapLibre ──────────────────────────────────────────────────

interface TransformLike {
  center: LngLatLike;
  zoom: number;
  pitch: number;
  bearing: number;
  elevation: number;
  tileZoom: number;
  tileSize: number;
  cameraToCenterDistance: number;
  _globeness?: number;
  _mercatorTransform?: { recalculateZoomAndCenter(terrain?: unknown): void };
  apply?(that: unknown, constrain: boolean): void;
  recalculateZoomAndCenter?(terrain?: unknown): void;
}
interface TerrainLike { getElevationForLngLatZoom(p: unknown, zoom: number): number }
type Guard = (tr: TransformLike) => { pitch?: number; zoom?: number };

export interface CameraMapLike {
  terrain?: TerrainLike | null;
  transform: TransformLike;
  _elevationFreeze?: boolean;
  /** false: whoever follows a craft sets the centre's height */
  _centerClampedToGround?: boolean;
  _elevateCameraIfInsideTerrain?: Guard;
  handlers?: { isActive?: () => boolean };
  getTerrain?(): { source?: string } | null;
  isMoving(): boolean;
  jumpTo(o: object): unknown;
  on(type: string, fn: (e: never) => void): unknown;
  off(type: string, fn: (e: never) => void): unknown;
}

const PATCHED = Symbol.for("vt.recalculateZoomAndCenter");

/** Fix GlobeTransform.recalculateZoomAndCenter on the class of `tr` (camera
 *  updates run on clones, so an instance patch would not reach them). */
function patchRecalculate(tr: TransformLike): void {
  if (!tr._mercatorTransform || typeof tr.apply !== "function") return;
  const proto = Object.getPrototypeOf(tr) as TransformLike & { [PATCHED]?: boolean };
  if (proto[PATCHED] || typeof proto.recalculateZoomAndCenter !== "function") return;
  const stock = proto.recalculateZoomAndCenter;
  proto.recalculateZoomAndCenter = function (this: TransformLike, terrain?: unknown) {
    const flat = this._mercatorTransform;
    if (!flat || (this._globeness ?? 1) > 0) { stock.call(this, terrain); return; }
    flat.recalculateZoomAndCenter(terrain);
    this.apply?.(flat, false);
  };
  proto[PATCHED] = true;
}

type FarPlane = (seaPx: number, pitchRad: number, offset: { x: number; y: number }) => void;
const FAR = Symbol.for("vt.farPlane");

/**
 * How far the flat map is drawn, when the middle of the view stands above the middle of the window (the time bar is
 * open). MapLibre 5.24 scales the angle up to the horizon by that shift (_calculateNearFarZIfNeeded), so at a steep tilt
 * the far plane stood 3 to 9 times nearer than with the bar closed: the ground was cut short of the horizon, and the
 * haze, which is measured on the far plane, painted it white or in stripes of black, blue and white (the owner's Chrome,
 * Charlotte and Denver, tilt 70 to 84, 2026-12-28). A shift upward now counts as none: the far plane is where it is with the bar closed. A shift
 * down is MapLibre's own.
 */
export function patchFarPlane(tr: unknown): boolean {
  const flat = (tr as TransformLike | null)?._mercatorTransform ?? tr;
  const proto = flat ? (Object.getPrototypeOf(flat) as { _calculateNearFarZIfNeeded?: FarPlane; [FAR]?: boolean }) : null;
  if (!proto || typeof proto._calculateNearFarZIfNeeded !== "function") return false;
  if (proto[FAR]) return true;
  const stock = proto._calculateNearFarZIfNeeded;
  proto._calculateNearFarZIfNeeded = function (this: unknown, seaPx, pitchRad, offset) {
    stock.call(this, seaPx, pitchRad, offset.y < 0 ? { x: offset.x, y: 0 } : offset);
  };
  proto[FAR] = true;
  return true;
}

function poseOf(tr: TransformLike): CameraPose {
  return { center: tr.center, zoom: tr.zoom, pitch: tr.pitch, bearing: tr.bearing, distPx: tr.cameraToCenterDistance, tileSize: tr.tileSize };
}

/** Install on a live map. Returns a disposer, or null when this MapLibre does
 *  not have the internals (the map then behaves as stock). */
export function installTerrainCamera(map: CameraMapLike, settleMs = 120): (() => void) | null {
  if (typeof map._elevateCameraIfInsideTerrain !== "function" || !map.transform) return null;

  patchFarPlane(map.transform);

  const lift = (tr: TransformLike): { pitch?: number; zoom?: number } => {
    const terrain = map.terrain;
    if (!terrain || isGlobeCenterElevationActive()) return {};
    patchRecalculate(tr);
    const LngLat = tr.center.constructor as new (lng: number, lat: number) => LngLatLike;
    const pose = poseOf(tr);
    const under = underCamera(pose);
    // Mid-gesture, or following a craft, the centre height is held on purpose; otherwise MapLibre
    // sets it to the ground on the next frame, so judge with that value.
    const held = map._centerClampedToGround === false;
    const centerElev = held || map._elevationFreeze ? tr.elevation : terrain.getElevationForLngLatZoom(tr.center, tr.tileZoom);
    const ground = terrain.getElevationForLngLatZoom(new LngLat(under.lng, under.lat), tr.tileZoom);
    return liftCamera(pose, centerElev, ground, held ? CLEARANCE.HELD_MIN_M : undefined) ?? {};
  };
  const hadOwn = Object.prototype.hasOwnProperty.call(map, "_elevateCameraIfInsideTerrain");
  const stock = map._elevateCameraIfInsideTerrain;
  map._elevateCameraIfInsideTerrain = lift;

  let timer: ReturnType<typeof setTimeout> | null = null;
  const atRest = () => !map.isMoving() && !map.handlers?.isActive?.();
  const settle = () => {
    if (timer != null) return;
    timer = setTimeout(() => {
      timer = null;
      if (!map.terrain || !atRest() || isGlobeCenterElevationActive()) return;
      map._elevationFreeze = false;
      // runs the guard above; a jump without a height puts the centre on the ground
      if (lift(map.transform).zoom !== undefined) map.jumpTo(map._centerClampedToGround === false ? { elevation: map.transform.elevation } : {});
    }, settleMs);
  };
  const onMoveEnd = () => { if (map.terrain) settle(); };
  const onData = (e: { sourceId?: string; tile?: unknown }) => {
    if (e.tile && map.terrain && e.sourceId === map.getTerrain?.()?.source) settle();
  };
  map.on("moveend", onMoveEnd);
  map.on("data", onData as (e: never) => void);
  return () => {
    if (timer != null) clearTimeout(timer);
    map.off("moveend", onMoveEnd);
    map.off("data", onData as (e: never) => void);
    if (map._elevateCameraIfInsideTerrain === lift) {
      if (hadOwn) map._elevateCameraIfInsideTerrain = stock;
      else delete map._elevateCameraIfInsideTerrain;
    }
  };
}
