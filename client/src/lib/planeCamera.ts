// CRAFT CAMERA — keep a followed aircraft in the middle of the view at any
// zoom, tilt and heading, on the globe and on the flat map alike.
//
// WHY (reproduced on production 2026-12-27, v1.0.1794): with Follow on, a
// plane at 35,000 ft with the map tilted 55 deg sat at the centre at z8, 230 px
// above it at z10 and off the top of the screen at z10.8. The rig centred the
// map on the plane's lng/lat and passed its height as the centre's
// `elevation`; MapLibre uses that on the flat map only. The globe's matrices
// (vertical_perspective_transform `_calcMatrices`) never read it, so on the
// globe the camera orbited the plane's shadow on the ground. The closer the
// zoom, the more pixels the height is worth.
//
// HOW: no elevation at all. The view axis is made to pass THROUGH the craft
// and the map's centre is the ground point that axis reaches behind it:
//
//      camera ── D ──> craft ── s ──> ground point = map centre
//
// D (camera to craft) is what the user zooms; s follows from the height and
// the tilt. The map's zoom is then the one whose camera distance is D + s.
// This is sphere geometry, exact on the globe. On the flat map the ground under
// a plane 18 km away along the view lies elsewhere by 30 m, which is nothing
// from afar and half the screen from 70 m (Mike, 2026-12-28: "the plane too it
// moved around on when you zoomed way in"). So the flat map has its own, exact
// too, and while MapLibre blends the two the centre is blended the same way.
//
// The flat map draws from a centre at any height, and there the centre is put on
// the ground as it stands (`groundM`). A centre at sea level is the same view,
// but its distance is what MapLibre picks the photos by and cuts off the nearest
// ground by: a plane held 60 m away at Denver, 1,600 m up, stood over ground
// photographed for 3 km, with everything nearer than 60 m cut away, and at
// Charlotte (220 m) the cut showed at a low tilt (Mike's Chrome, 2026-12-28).
//
// A side effect that is the point: zooming in can never fly the camera past
// the plane. D shrinks toward the craft, the ground stays s behind it.
//
// Pure: no map, no DOM, no clock.

import { WEB_MERCATOR_CIRCUMFERENCE_M as EARTH_CIRCUM_M } from "./lod";
import { GLOBE_RADIUS_M } from "./orbital/occlusion";

/** the sphere MapLibre's zoom is defined on (circumference / 2 pi) */
export const CRAFT_EARTH_R_M = EARTH_CIRCUM_M / (2 * Math.PI);
const D2R = Math.PI / 180;
const TILE_PX = 512;

/** the offset left when Follow engages, or after a jump in the replay,
 *  closes at this rate (1/s): the rig's own damping (RIG_DAMPING_PER_S) */
export const FOLLOW_SETTLE_PER_S = 7;

/** camera → centre distance in metres for a map zoom (inverse below).
 *  `camPx` is the camera's distance in CSS pixels (1.5 x the view height at
 *  MapLibre's default field of view). */
export function camMetersAtZoom(zoom: number, latDeg: number, camPx: number): number {
  return (camPx * Math.cos(latDeg * D2R) * EARTH_CIRCUM_M) / (TILE_PX * Math.pow(2, zoom));
}

export function zoomAtCamMeters(meters: number, latDeg: number, camPx: number): number {
  return Math.log2((camPx * Math.cos(latDeg * D2R) * EARTH_CIRCUM_M) / (TILE_PX * Math.max(1e-3, meters)));
}

/** Along the view axis from the craft down to the ground: the slant distance
 *  (m) and the angle at the earth's centre between the two ground points. */
export function axisToGround(altM: number, pitchDeg: number): { slantM: number; arcRad: number } {
  const h = Number.isFinite(altM) && altM > 0 ? altM : 0;
  if (h === 0) return { slantM: 0, arcRad: 0 };
  const R = CRAFT_EARTH_R_M;
  const p = Math.min(89, Math.max(0, pitchDeg)) * D2R;
  const cos = Math.cos(p), sin = Math.sin(p);
  // distance from the surface point C to the sphere of radius R + h along a
  // ray leaving C at angle p from its vertical; written without the
  // difference of two near-equal numbers
  const slantM = (h * (2 * R + h)) / (Math.sqrt(R * R * cos * cos + h * (2 * R + h)) + R * cos);
  return { slantM, arcRad: Math.atan2(slantM * sin, R + slantM * cos) };
}

/** great-circle destination: from lng/lat, `arcRad` along `azDeg` */
function destination(lng: number, lat: number, azDeg: number, arcRad: number): { lng: number; lat: number } {
  const p1 = lat * D2R, az = azDeg * D2R;
  const s2 = Math.sin(p1) * Math.cos(arcRad) + Math.cos(p1) * Math.sin(arcRad) * Math.cos(az);
  const p2 = Math.asin(Math.min(1, Math.max(-1, s2)));
  const dl = Math.atan2(Math.sin(az) * Math.sin(arcRad) * Math.cos(p1), Math.cos(arcRad) - Math.sin(p1) * s2);
  return { lng: lng + dl / D2R, lat: p2 / D2R };
}

function azimuth(lng1: number, lat1: number, lng2: number, lat2: number): number {
  const p1 = lat1 * D2R, p2 = lat2 * D2R, dl = (lng2 - lng1) * D2R;
  return Math.atan2(Math.sin(dl) * Math.cos(p2), Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl)) / D2R;
}

const wrap180 = (d: number): number => ((((d + 180) % 360) + 360) % 360) - 180;

export interface CraftView {
  /** the craft: ground position and drawn height (display metres) */
  lng: number;
  lat: number;
  altM: number;
  bearing: number;
  pitch: number;
  /** the user's zoom, measured TO THE CRAFT (equal to the map zoom for a
   *  craft on the ground) */
  craftZoom: number;
  /** camera distance in CSS px (map.transform.cameraToCenterDistance) */
  camPx: number;
  /** how much of a globe the map is at a map zoom (globenessOf); absent = all globe */
  globeAt?: (mapZoom: number) => number;
  /** the ground under the craft as it is drawn (display metres); absent = sea level */
  groundM?: number | null;
}

/** where the map's camera goes. `elevM`: the height of its centre */
export interface CraftCam { lng: number; lat: number; zoom: number; elevM: number }

/** How much of the ground's height the centre takes: none while the map is any
 *  part a globe, which draws from a centre at sea level, all of it a level further in. */
export function groundShare(globeAt: ((mapZoom: number) => number) | undefined, mapZoom: number): number {
  return globeAt ? 1 - globeAt(mapZoom - 1) : 0;
}
const heightOf = (m: number | null | undefined): number => (Number.isFinite(m) && m! > 0 ? m! : 0);

/** From the map's projection: 1 = globe, 0 = flat, between them while
 *  MapLibre turns one into the other as you zoom. "globe" is its own name for
 *  a blend from zoom 11 to 12. */
export function globenessOf(type: unknown): (mapZoom: number) => number {
  if (type === "vertical-perspective") return () => 1;
  const blend = (from: number, to: number) => (z: number): number => Math.min(1, Math.max(0, (to - z) / (to - from)));
  if (type === "globe") return blend(11, 12);
  if (Array.isArray(type) && type[0] === "interpolate" && type[4] === "vertical-perspective" && type[6] === "mercator" && type[5] > type[3]) return blend(type[3], type[5]);
  return () => 0;
}

/** The map camera (centre on the ground, its height, map zoom) that puts the
 *  craft at the middle of the view, `craftZoom` close. */
export function planeCamera(v: CraftView): CraftCam {
  if (!(v.altM > 0)) return { lng: v.lng, lat: v.lat, zoom: v.craftZoom, elevM: 0 };
  const ground = Math.min(heightOf(v.groundM), v.altM);
  if (ground > 0 && v.globeAt) {
    // how far in is asked from the ground: from sea level a camera at arm's length in Tibet never gets there
    const share = groundShare(v.globeAt, flatCamera(v, ground).zoom), c = share > 0 ? flatCamera(v, ground * share) : null;
    if (c && v.globeAt(c.zoom) <= 0) return c;
  }
  const g = globeCamera(v);
  let t = v.globeAt ? v.globeAt(g.zoom) : 1;
  if (t >= 1) return { ...g, elevM: 0 };
  const f = flatCamera(v, 0);
  const at = (k: number) => f.zoom + (g.zoom - f.zoom) * k;
  for (let i = 0; i < 3; i++) t = v.globeAt!(at(t)); // the blend goes by the zoom that comes out
  return { lng: f.lng + wrap180(g.lng - f.lng) * t, lat: f.lat + (g.lat - f.lat) * t, zoom: at(t), elevM: 0 };
}

/** On the flat map: everything in one plane of mercator units, height included, from a centre `elevM` up. */
function flatCamera(v: CraftView, elevM: number): CraftCam {
  const y = (1 - Math.asinh(Math.tan(v.lat * D2R)) / Math.PI) / 2;
  const perM = 1 / (2 * Math.PI * GLOBE_RADIUS_M * Math.cos(v.lat * D2R));
  const p = Math.min(89, Math.max(0, v.pitch)) * D2R, up = Math.cos(v.bearing * D2R) * Math.tan(p);
  let h = (v.altM - elevM) * perM, cy = y - h * up;
  // MapLibre counts the centre's height in the scale of the centre's own latitude, a craft's in the craft's
  for (let i = 0; i < 3 && elevM > 0; i++) {
    h = v.altM * perM - (elevM * Math.cosh(Math.PI * (1 - 2 * cy))) / (2 * Math.PI * GLOBE_RADIUS_M);
    cy = y - h * up;
  }
  const D = camMetersAtZoom(v.craftZoom, v.lat, v.camPx) * perM;
  return {
    lng: v.lng + h * Math.tan(p) * Math.sin(v.bearing * D2R) * 360,
    lat: Math.atan(Math.sinh(Math.PI * (1 - 2 * cy))) / D2R,
    zoom: Math.log2(v.camPx / (TILE_PX * (D + h / Math.cos(p)))),
    elevM,
  };
}

function globeCamera(v: CraftView): { lng: number; lat: number; zoom: number } {
  // MapLibre lifts by altitude / 6371008.8 m but zooms on a sphere of 6378137 m: heights in the second one's metres
  const { slantM, arcRad } = axisToGround(v.altM * (CRAFT_EARTH_R_M / GLOBE_RADIUS_M), v.pitch);
  // the map's bearing is the azimuth AT THE CENTRE; meridians converge, so
  // the azimuth leaving the craft is corrected until the centre sees it
  // straight ahead (each round leaves about a fortieth of the error)
  let az = v.bearing;
  let c = destination(v.lng, v.lat, az, arcRad);
  for (let i = 0; i < 6 && arcRad > 1e-9; i++) {
    az += wrap180(v.bearing + 180 - azimuth(c.lng, c.lat, v.lng, v.lat));
    c = destination(v.lng, v.lat, az, arcRad);
  }
  const D = camMetersAtZoom(v.craftZoom, v.lat, v.camPx);
  return { lng: c.lng, lat: c.lat, zoom: zoomAtCamMeters(D + slantM, c.lat, v.camPx) };
}

/** The zoom to write while the camera rides with a craft. The exact one drifts
 *  by a millionth of a level a frame as the craft changes latitude, and for
 *  MapLibre any change is a zoom: it works out the paint of every layer again
 *  and announces the start, the step and the end of a zoom, on every frame.
 *  `live` stands while the exact one is within FOLLOW_ZOOM_HOLD of it: under a
 *  tenth of a pixel at the edge of a 4K view, nothing at the craft, since the
 *  centre is the craft's own whatever the zoom. */
export const FOLLOW_ZOOM_HOLD = 5e-5;
export function rideZoom(live: number, exact: number): number {
  return Math.abs(exact - live) < FOLLOW_ZOOM_HOLD ? live : exact;
}

// ── how close ───────────────────────────────────────────────────────────────

/** at the closest the plane is this many times as long as the shorter side of
 *  the view: it fills the screen, and the camera is still outside it (Mike,
 *  2026-12-28: "It should stop you at some point on the Zoom on lock, but you
 *  should be able to go way far in") */
export const CLOSEST_FILL = 1.2;
/** a plane whose type is not known stops where one of this length would */
export const CLOSEST_LENGTH_M = 35;

/** The craft zoom where zooming in on a held plane stops: at the plane, or,
 *  for one near the ground, where the map itself ends (`mapMax`). */
export function closestPlaneZoom(v: { lat: number; altM: number; pitch: number; camPx: number; lengthM?: number | null; shortSidePx: number; mapMax: number }): number {
  const stop = zoomAtCamMeters(((v.lengthM || CLOSEST_LENGTH_M) * v.camPx) / (CLOSEST_FILL * Math.max(1, v.shortSidePx)), v.lat, v.camPx);
  const above = camMetersAtZoom(v.mapMax, v.lat, v.camPx) - axisToGround(v.altM, v.pitch).slantM;
  return above > 0 ? Math.min(stop, zoomAtCamMeters(above, v.lat, v.camPx)) : stop;
}

/** The craft zoom where a craft this long is `px` long on screen: how close Inspect goes. */
export function zoomAtLength(lengthM: number, px: number, latDeg: number, camPx: number): number {
  return zoomAtCamMeters((lengthM * camPx) / Math.max(1, px), latDeg, camPx);
}

/** A glide of the held craft's camera to a new distance and tilt: Inspect, and standing back from it. The rig carries
 *  it out, so the craft stays in the middle all the way, however fast it flies. */
export interface HeldGlide {
  /** this much of the view's shorter side for the craft at the end, or the craft zoom to go to */
  fill?: number;
  zoom?: number;
  pitch?: number;
  ms: number;
  /** set by the rig: when it began, and from where */
  t0?: number;
  from?: { zoom: number; pitch: number };
  done?: (g: HeldGlide) => void;
}
export const glideEase = (k: number): number => { const t = Math.min(1, Math.max(0, k)); return t * t * (3 - 2 * t); };

/** The map's centre with the craft in the middle of the view: the ground point
 *  behind it. Height, tilt and heading decide it; the zoom does not. For
 *  whatever moves the camera to a plane without the rig. `centreM`: the height
 *  the map draws from (centreHeight); a centre at 1,600 m is 1,600 m nearer. */
export function groundBehind(t: { lng: number; lat: number; elevM?: number | null }, bearing: number, pitch: number, centreM = 0): { lng: number; lat: number } {
  const c = planeCamera({ lng: t.lng, lat: t.lat, altM: (t.elevM ?? 0) - centreM, bearing, pitch, craftZoom: 10, camPx: 1000 });
  return { lng: c.lng, lat: c.lat };
}

/** The craft zoom a map zoom stands for right now (Follow engaging). A map
 *  already zoomed in closer than the craft's own height (the camera is below
 *  or beside the plane) gives a view of the craft from a third of that
 *  distance instead of an impossible one. */
export function planeZoomFromMap(mapZoom: number, latDeg: number, altM: number, pitchDeg: number, camPx: number): number {
  const total = camMetersAtZoom(mapZoom, latDeg, camPx);
  const { slantM } = axisToGround(altM, pitchDeg);
  return zoomAtCamMeters(Math.max(total - slantM, total / 3), latDeg, camPx);
}

interface CentreMap { getProjection?(): unknown; getZoom(): number; transform?: { elevation?: number } }
/** The height the map draws its centre at now, or would at `mapZoom` with the
 *  ground there at `groundM`: none while it is any part a globe. */
export function centreHeight(map: CentreMap, mapZoom = map.getZoom(), groundM: number | null | undefined = map.transform?.elevation): number {
  return globenessOf((map.getProjection?.() as { type?: unknown } | undefined)?.type)(mapZoom) > 0 ? 0 : heightOf(groundM);
}

/** The ground's height to hold the centre at. Another height is the same view
 *  but a new zoom for MapLibre (see rideZoom), so a plane that taxies or flies
 *  over hills keeps the last one until it is off by a few parts in a hundred
 *  of the way to the camera. */
export function holdGround(held: number, groundM: number | null | undefined, camM: number): number {
  const g = heightOf(groundM);
  return Math.abs(g - held) > Math.max(2, camM * 0.03) || (g === 0 && held < 2) ? g : held;
}

// ── the lock ────────────────────────────────────────────────────────────────

/** What is left between the camera and its place on the craft. LOCKED means
 *  zero: the camera moves WITH the plane. The rig used to chase the moving
 *  plane with its damping instead, which trails a jet by ground speed / 7
 *  (36 m) and, because the trail changes with every frame's length, shook the
 *  plane by several pixels at close zoom. */
export interface FollowLock {
  /** camera minus target, degrees / zoom levels; decays to 0 */
  dLng: number;
  dLat: number;
  dZoom: number;
  /** metres of the centre's height */
  dElev: number;
  /** last target, to see a jump */
  lng: number;
  lat: number;
}

export function engageLock(
  live: { lng: number; lat: number; zoom: number; elevM?: number },
  want: { lng: number; lat: number; zoom: number; elevM?: number },
  target: { lng: number; lat: number },
): FollowLock {
  return {
    dLng: wrap180(live.lng - want.lng), dLat: live.lat - want.lat, dZoom: live.zoom - want.zoom, dElev: (live.elevM ?? 0) - (want.elevM ?? 0),
    lng: target.lng, lat: target.lat,
  };
}

/** One frame: the remaining offset closes; a REPLAY jump longer than
 *  `maxJumpDeg` (a press far along the timeline) becomes offset, so the view
 *  glides there. A live jump (the first fix after a gap) is taken at once:
 *  the plane is where it is now. Mutates and returns true while settling. */
export function stepLock(l: FollowLock, target: { lng: number; lat: number }, dtSec: number, replayMaxJumpDeg: number | null): boolean {
  const jLng = wrap180(l.lng - target.lng), jLat = l.lat - target.lat;
  if (replayMaxJumpDeg != null && Math.hypot(jLng * Math.cos(target.lat * D2R), jLat) > replayMaxJumpDeg) {
    l.dLng = wrap180(l.dLng + jLng);
    l.dLat += jLat;
  }
  l.lng = target.lng;
  l.lat = target.lat;
  const keep = Math.exp(-FOLLOW_SETTLE_PER_S * Math.max(0, dtSec));
  l.dLng *= keep; l.dLat *= keep; l.dZoom *= keep; l.dElev *= keep;
  if (Math.abs(l.dLng) < 1e-7) l.dLng = 0;
  if (Math.abs(l.dLat) < 1e-7) l.dLat = 0;
  if (Math.abs(l.dZoom) < 5e-4) l.dZoom = 0;
  if (Math.abs(l.dElev) < 0.01) l.dElev = 0;
  return l.dLng !== 0 || l.dLat !== 0 || l.dZoom !== 0 || l.dElev !== 0;
}
