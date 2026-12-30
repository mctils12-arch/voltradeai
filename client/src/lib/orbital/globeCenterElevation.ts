// CAMERA CENTRE HEIGHT ON THE GLOBE — the piece MapLibre does not have.
//
// WHY THIS EXISTS (2026-12-27, the root cause behind every satellite-follow
// report since July). The follow aims the camera at the CRAFT by handing
// MapLibre the craft's height as the centre elevation. MapLibre 5.24 honours
// that on the flat map only: its globe transform
// (geo/projection/vertical_perspective_transform.ts, _calcMatrices and
// _computeClippingPlane) stores the number, reports it back, and then builds
// the picture around the ground point under the craft. So on the globe, where
// satellites are watched, "lock on the craft" locked on the ground below it,
// and any tilt pushed the craft up the screen and off it. Measured with the
// library's own maths at 1440x900: the ISS at zoom 6.5, tilt 45 drew 609 px
// above centre; at the old Inspect framing (zoom 9, tilt 65) the camera sat
// BELOW the station. Nothing caught it because every check read the camera's
// numbers back, never where the craft was drawn.
//
// WHAT IT DOES: while a craft lock is on, the globe transform is rebuilt with
// its centre raised to the transform's own elevation. Same camera model, same
// matrices, one extra term; everything downstream (tiles, custom layers,
// far-side cull, clicks) reads the same fields and so agrees with it. Off a
// lock every function is MapLibre's own, untouched.
//
// It reaches into MapLibre's internals by name, so it is pinned two ways:
// globeCenterElevation.test.ts runs it against the installed library's real
// transform, and installGlobeCenterElevation() returns false (the caller then
// keeps the camera top-down over the craft) if any name is gone.

import { GLOBE_RADIUS_M } from "./occlusion";

type M16 = Float64Array;
type V3 = [number, number, number];

/** One switch per page: the page has one MapLibre map, and MapLibre clones its
 *  transform several times per camera write, so the switch cannot live on one
 *  transform instance. */
let active = false;

/** Raise the globe camera's centre to the transform's elevation (craft lock on), or stop doing so. */
export function setGlobeCenterElevationActive(on: boolean): void { active = on; }
export function isGlobeCenterElevationActive(): boolean { return active; }

const D2R = Math.PI / 180;

/** The surface normal at a point, in MapLibre's globe frame (y = north pole, z = lon 0). */
export function surfaceNormal(lonDeg: number, latDeg: number): V3 {
  const lo = lonDeg * D2R, la = latDeg * D2R, c = Math.cos(la);
  return [Math.sin(lo) * c, Math.sin(la), Math.cos(lo) * c];
}

/** m * T(v), column-major. */
export function translateRight(m: ArrayLike<number>, v: V3): M16 {
  const o = Float64Array.from(m as ArrayLike<number>);
  for (let r = 0; r < 4; r++) o[12 + r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r];
  return o;
}

/** T(v) * m, column-major. */
function translateLeft(m: ArrayLike<number>, v: V3): M16 {
  const o = Float64Array.from(m as ArrayLike<number>);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 3; r++) o[c * 4 + r] = m[c * 4 + r] + v[r] * m[c * 4 + 3];
  return o;
}

interface Vpt {
  _helper: { _nearZ: number; _farZ: number; autoCalculateNearFarZ: boolean };
  _globeLatitudeErrorCorrectionRadians: number;
  _globeViewProjMatrixNoCorrection: ArrayLike<number>;
  _globeViewProjMatrixNoCorrectionInverted: ArrayLike<number>;
  _globeViewProjMatrix32f: Float32Array;
  _projectionMatrix: ArrayLike<number>;
  _globeProjMatrixInverted: ArrayLike<number>;
  _cameraPosition: Float64Array | number[];
  _cachedClippingPlane: number[];
  _cachedFrustum: unknown;
  elevation: number;
  center: { lng: number; lat: number };
  cameraToCenterDistance: number;
  worldSize: number;
  pitchInRadians: number;
  fov: number;
  zoom: number;
}

/** Everything the patch needs to find on the transform. A missing name = do not patch. */
export const REQUIRED_INTERNALS = [
  "_helper", "_globeViewProjMatrixNoCorrection", "_globeViewProjMatrixNoCorrectionInverted",
  "_globeViewProjMatrix32f", "_projectionMatrix", "_globeProjMatrixInverted", "_cameraPosition",
  "_cachedClippingPlane", "_cachedFrustum",
] as const;

/** Raised height above the unit sphere, or 0 when the patch must do nothing. */
function raise(t: { elevation: number }): number {
  const e = active ? t.elevation / GLOBE_RADIUS_M : 0;
  return Number.isFinite(e) && e > 0 ? e : 0;
}

/**
 * Rebuild what _calcMatrices just produced, around the raised centre. The
 * centre moves out along its own surface normal n by e, which in the globe
 * frame is one translation by -e*n in front of the existing matrices; the
 * inverse and the camera position move by the same vector.
 */
function raiseCenter(t: Vpt, e: number): void {
  const { lng, lat } = t.center;
  const n = surfaceNormal(lng, lat);
  const back: V3 = [-e * n[0], -e * n[1], -e * n[2]];
  // FAR PLANE: MapLibre's is "camera distance + one globe diameter", measured
  // from a centre on the ground. From a raised centre the far side of the
  // Earth is e further, and a custom layer's own geometry (the orbit ribbon)
  // would be cut off by it. Only two entries of a perspective matrix hold it.
  const h = t._helper;
  let mvp: ArrayLike<number> = t._globeViewProjMatrixNoCorrection;
  let mvp32: ArrayLike<number> = t._globeViewProjMatrix32f;
  let inv: ArrayLike<number> = t._globeViewProjMatrixNoCorrectionInverted;
  if (h.autoCalculateNearFarZ) {
    const radiusPx = t.worldSize / (2 * Math.PI) / Math.cos(lat * D2R);
    const near = h._nearZ, far0 = h._farZ, far1 = far0 + e * radiusPx;
    // clip z row = a*zv + b*(-1)... : z' = z*k1 + w*k2 maps the old depth range onto the new one
    const a0 = (near + far0) / (near - far0), b0 = (2 * near * far0) / (near - far0);
    const a1 = (near + far1) / (near - far1), b1 = (2 * near * far1) / (near - far1);
    const k1 = b1 / b0, k2 = k1 * a0 - a1; // z1 = k1*z0 + k2*w (w = -zv)
    const depth = (m: ArrayLike<number>): M16 => {
      const o = Float64Array.from(m as ArrayLike<number>);
      for (let c = 0; c < 4; c++) o[c * 4 + 2] = k1 * m[c * 4 + 2] + k2 * m[c * 4 + 3];
      return o;
    };
    const undepth = (m: ArrayLike<number>): M16 => { // inverse of `depth`, applied on the right of an inverse
      const o = Float64Array.from(m as ArrayLike<number>);
      for (let r = 0; r < 4; r++) {
        o[8 + r] = m[8 + r] / k1;
        o[12 + r] = m[12 + r] - (k2 / k1) * m[8 + r];
      }
      return o;
    };
    mvp = depth(mvp); mvp32 = depth(mvp32); inv = undepth(inv);
    t._projectionMatrix = depth(t._projectionMatrix);
    t._globeProjMatrixInverted = undepth(t._globeProjMatrixInverted);
    h._farZ = far1;
  }
  t._globeViewProjMatrixNoCorrection = translateRight(mvp, back);
  const nc = surfaceNormal(lng, lat - (t._globeLatitudeErrorCorrectionRadians || 0) / D2R);
  t._globeViewProjMatrix32f = new Float32Array(translateRight(mvp32, [-e * nc[0], -e * nc[1], -e * nc[2]]));
  const up: V3 = [e * n[0], e * n[1], e * n[2]];
  t._globeViewProjMatrixNoCorrectionInverted = translateLeft(inv, up);
  const cam = t._cameraPosition;
  cam[0] += up[0]; cam[1] += up[1]; cam[2] += up[2];
}

/** The plane through the horizon circle seen from `cam` (unit sphere): MapLibre's clipping plane. */
export function horizonPlane(cam: ArrayLike<number>): [number, number, number, number] {
  const d = Math.hypot(cam[0], cam[1], cam[2]);
  return [cam[0] / d, cam[1] / d, cam[2] / d, -1 / d];
}

// ── tiles ───────────────────────────────────────────────────────────────────
// MapLibre picks each tile's zoom from "distance to the centre / distance to
// the tile", reckoning the camera's height from the centre and its place from
// the screen point the vertical runs to. A raised centre is not on the ground:
// 200 km from the station the ground is 600 km away, and the stock numbers ask
// for imagery about 8 levels^2 too fine (hundreds of tiles a frame, moving at
// orbital speed). And past 90 degrees that screen point is the sky overhead.
// So during a lock the same rule is worked out from where the camera really is.

/** createCalculateTileZoomFunction's pitch weight for a field of view (covering_tiles.ts, defaults 9.314). */
function pitchWeight(fovDeg: number): number {
  const H = 89.25 * D2R;
  return 2 * ((9.314 - 1) / Math.log2(Math.cos(H - fovDeg * D2R) / Math.cos(H)) - 1);
}
/** its measure of how many tiles a tilted view takes: the integral of cos(x)^p, ten steps */
function tileSum(p: number, a: number, b: number): number {
  const n = 10, dx = (b - a) / n;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += Math.pow(Math.cos(a + ((i + 0.5) / n) * (b - a)), p);
  return sum * dx;
}

interface TileOptions { calculateTileZoom?: (centerZoom: number, lateral: number) => number }
interface Provider {
  distanceToTile2d: (x: number, y: number, id: unknown, bv: unknown) => number;
  getTileBoundingVolume: (id: unknown, wrap: number, elevation: number, options: unknown) => unknown;
  allowVariableZoom: (t: unknown, o: TileOptions) => boolean;
}

function raisedProvider(base: Provider, t: Vpt): Provider {
  const unit = 1 / (2 * Math.PI * Math.max(0.05, Math.cos(t.center.lat * D2R))); // Earth radii -> mercator units at the centre
  const c = t._cameraPosition, r = Math.hypot(c[0], c[1], c[2]);
  const camX = Math.atan2(c[0], c[2]) / (2 * Math.PI) + 0.5;
  const lat = Math.max(-85, Math.min(85, Math.asin(c[1] / r) / D2R)) * D2R;
  const camY = 0.5 - Math.log(Math.tan(Math.PI / 4 + lat / 2)) / (2 * Math.PI);
  const high = Math.max(1e-9, (r - 1) * unit), range = t.cameraToCenterDistance / t.worldSize;
  const b = pitchWeight(t.fov), half = (t.fov * D2R) / 2, top = 89.25 * D2R;
  const hi = Math.min(top, t.pitchInRadians + half), lo = Math.min(hi, t.pitchInRadians - half);
  const fewer = Math.log2(Math.max(1, tileSum(b - 1, lo, hi) / (2 * tileSum(b - 1, 0, half)) / 3)) / 2;
  const zoomAt = (centerZoom: number, lateral: number) => {
    const d = Math.hypot(lateral, high);
    return centerZoom + Math.log2(range / d / Math.max(0.5, Math.cos(half))) + (b / 2) * Math.log2(high / d) - fewer;
  };
  const p = Object.create(base) as Provider;
  p.distanceToTile2d = (_x, _y, id, bv) => base.distanceToTile2d(camX, camY, id, bv);
  // With 3D ground on, a tile whose heights have not arrived is taken to reach up to the centre's height: right for a
  // centre on a mountain, but around a craft it made every such tile a tower into space, in view with only stars on the
  // screen. They were loaded, found flat, dropped, forgotten and loaded again. Ground not known yet is at sea level.
  p.getTileBoundingVolume = (id, wrap, _elevation, o) => base.getTileBoundingVolume(id, wrap, 0, o);
  // asked once per source, before its tiles are walked, with the options that walk reads its rule from
  p.allowVariableZoom = (_t, o) => { o.calculateTileZoom = zoomAt; return true; };
  return p;
}

// ── install ─────────────────────────────────────────────────────────────────

interface PatchedProto {
  _computeClippingPlane: (this: Vpt, r: number) => number[];
  getCoveringTilesDetailsProvider: (this: Vpt) => Provider;
  __vtRaised?: boolean;
}

/** The globe half of a MapLibre transform, or null on the flat map / an unknown build. */
export function globeHalf(transform: unknown): Vpt | null {
  const t = transform as { _verticalPerspectiveTransform?: Vpt; _globeViewProjMatrix32f?: unknown } | null;
  if (!t) return null;
  if (t._verticalPerspectiveTransform) return t._verticalPerspectiveTransform;
  return t._globeViewProjMatrix32f ? (t as unknown as Vpt) : null;
}

/**
 * Teach this map's globe transform about a raised centre. Idempotent. True
 * when the globe honours it (or the map is flat, where MapLibre already does);
 * false when this MapLibre build does not have the parts the patch needs.
 */
export function installGlobeCenterElevation(transform: unknown): boolean {
  const vpt = globeHalf(transform);
  if (!vpt) return !!transform; // flat map: native support
  const proto = Object.getPrototypeOf(vpt) as PatchedProto;
  if (proto.__vtRaised) return true;
  if (typeof proto._computeClippingPlane !== "function"
    || typeof proto.getCoveringTilesDetailsProvider !== "function") return false;
  if (REQUIRED_INTERNALS.some((k) => (vpt as unknown as Record<string, unknown>)[k] === undefined)) return false;

  const plane = proto._computeClippingPlane, provider = proto.getCoveringTilesDetailsProvider;
  // _calcMatrices ends with clipping plane -> frustum (from the inverse
  // matrix). The plane call is the last thing before the frustum is cut, so
  // raising the centre THERE means MapLibre builds its own frustum from the
  // raised matrices; no frustum code is copied here.
  proto._computeClippingPlane = function (r) {
    const e = raise(this);
    if (!e) return plane.call(this, r);
    raiseCenter(this, e);
    return horizonPlane(this._cameraPosition);
  };
  proto.getCoveringTilesDetailsProvider = function () {
    const base = provider.call(this);
    return raise(this) ? raisedProvider(base, this) : base;
  };
  proto.__vtRaised = true;
  return true;
}

/**
 * Where a point at an altitude is drawn, in CSS px of the map, with the
 * camera's distance to it; null when it is behind the camera or the transform
 * is not a globe. `hidden` = the Earth is in front of it.
 */
export function projectOnGlobe(
  transform: unknown, lonDeg: number, latDeg: number, altM: number,
): { x: number; y: number; hidden: boolean } | null {
  const t = globeHalf(transform) as (Vpt & { width: number; height: number }) | null;
  if (!t?._globeViewProjMatrixNoCorrection) return null;
  const n = surfaceNormal(lonDeg, latDeg), k = 1 + altM / GLOBE_RADIUS_M;
  const p: V3 = [n[0] * k, n[1] * k, n[2] * k];
  const m = t._globeViewProjMatrixNoCorrection;
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  if (!(w > 0)) return null;
  const x = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w;
  const y = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w;
  const c = t._cameraPosition;
  const v: V3 = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
  const vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const s = vv ? -(c[0] * v[0] + c[1] * v[1] + c[2] * v[2]) / vv : 0;
  const q: V3 = [c[0] + s * v[0], c[1] + s * v[1], c[2] + s * v[2]];
  const hidden = s > 0 && s < 1 && q[0] * q[0] + q[1] * q[1] + q[2] * q[2] < 0.998001;
  return { x: (x * 0.5 + 0.5) * t.width, y: (-y * 0.5 + 0.5) * t.height, hidden };
}
