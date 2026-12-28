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
// Everything is sphere geometry, exact on the globe; on the flat map the two
// differ by metres at the distances where MapLibre is flat (z12 and closer).
//
// A side effect that is the point: zooming in can never fly the camera past
// the plane. D shrinks toward the craft, the ground stays s behind it.
//
// Pure: no map, no DOM, no clock.

import { WEB_MERCATOR_CIRCUMFERENCE_M as EARTH_CIRCUM_M } from "./lod";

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
}

/** The map camera (centre on the ground, map zoom) that puts the craft at the
 *  middle of the view, `craftZoom` close. Pass no elevation with it (0). */
export function planeCamera(v: CraftView): { lng: number; lat: number; zoom: number } {
  const { slantM, arcRad } = axisToGround(v.altM, v.pitch);
  if (arcRad === 0 && slantM === 0) return { lng: v.lng, lat: v.lat, zoom: v.craftZoom };
  // the map's bearing is the azimuth AT THE CENTRE; meridians converge, so
  // the azimuth leaving the craft is corrected until the centre sees it
  // straight ahead (each round leaves about a fortieth of the error)
  let az = v.bearing;
  let c = destination(v.lng, v.lat, az, arcRad);
  for (let i = 0; i < 4 && arcRad > 1e-9; i++) {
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

/** The map's centre with the craft in the middle of the view: the ground point
 *  behind it. Height, tilt and heading decide it; the zoom does not. For
 *  whatever moves the camera to a plane without the rig. */
export function groundBehind(t: { lng: number; lat: number; elevM?: number | null }, bearing: number, pitch: number): { lng: number; lat: number } {
  const c = planeCamera({ lng: t.lng, lat: t.lat, altM: t.elevM ?? 0, bearing, pitch, craftZoom: 10, camPx: 1000 });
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
  /** last target, to see a jump */
  lng: number;
  lat: number;
}

export function engageLock(
  live: { lng: number; lat: number; zoom: number },
  want: { lng: number; lat: number; zoom: number },
  target: { lng: number; lat: number },
): FollowLock {
  return {
    dLng: wrap180(live.lng - want.lng), dLat: live.lat - want.lat, dZoom: live.zoom - want.zoom,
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
  l.dLng *= keep; l.dLat *= keep; l.dZoom *= keep;
  if (Math.abs(l.dLng) < 1e-7) l.dLng = 0;
  if (Math.abs(l.dLat) < 1e-7) l.dLat = 0;
  if (Math.abs(l.dZoom) < 5e-4) l.dZoom = 0;
  return l.dLng !== 0 || l.dLat !== 0 || l.dZoom !== 0;
}
