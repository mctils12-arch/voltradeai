// Which satellites stand on the map as 3D forms without a click — EARTH TWIN
// O6-2 (human directive: "zoom in and see them like this WITHOUT clicking …
// zoom past them, they go away").
//
// FROM ANY ANGLE (owner, 2026-12-29, on a phone and a computer: "you tilt it
// even more and then you can see the renders, but you can't really see it from
// just straight down"). Three things kept them away from straight above:
//  1. the rule was the camera's HEIGHT, and tilting lowers the camera: at one
//     and the same distance the forms came with the tilt. The rule is now the
//     distance from the camera to the satellite itself.
//  2. that height came out twice too large on a phone (lod.ts counts the
//     canvas's own pixels when MapLibre gives no height, which it never does on
//     the globe), so from straight above a phone never got there.
//  3. they were chosen by the ground under them, nearest the map's centre. Up
//     close most of those are off the screen or behind the camera. They are now
//     chosen by where they are drawn, with the matrix they are drawn with.
//
// HONESTY: only objects with a SATCAT row qualify — an unidentified object
// stays a dot at every zoom (never dressed as a spacecraft). The cap bounds
// draw calls.

import { SAT_STRIDE } from './satBuffer.js';
import { classFormNamed, type FormKind } from './model3d.js';
import { earthOccludes, mercatorToSphere, type Vec3 } from './occlusion.js';
import { metersPerPixel } from '../lod.js';
import { type FrameProjection, projectFrameClip } from '../glElev.js';
import type { GpRecord, SatcatRecord } from './tle.js';

/** A satellite nearer to the camera than this can stand as its 3D form. */
export const FORM_NEAR_KM = 4500;
/** From here on in, a form has its full size; further out it shrinks towards its mark. */
export const FORM_FULL_KM = 1800;
/** its size where it first shows: little more than the mark it takes over from */
const FORM_FAR_SHARE = 0.45;
/** Most forms at once (each is one small draw), and on a weak device. */
export const MINI_CAP = 24;
export const MINI_CAP_WEAK = 12;

/** a form already drawn counts as this share of its rank: neighbors do not trade places every second */
const KEEP_SHARE = 0.4;
/** and it goes only this much beyond the distance it came at */
const KEEP_NEAR = 1.06;
/** forms closer together than this on the screen lie on top of each other: the first one stays */
const APART_PX = 34, KEEP_APART_PX = 20;
/** how much of a satellite's rank is its distance; the rest is how far from the middle of the screen it is */
const DEPTH_WEIGHT = 1.5;
/** what is about to show: this much further away, or this far (in half screens) from the middle */
const AHEAD_NEAR = 1.4, AHEAD_EDGE = 1.4;
/** most satellites whose models are asked for ahead of time (a few designs between them) */
const AHEAD_MAX = 24;
/** the places on the sphere, for the first rough look, are worked out this often: nothing goes further than SLACK_KM in it */
const ROUGH_MS = 4000, SLACK_KM = 60;

export interface MiniSat {
  index: number;
  mercX: number;
  mercY: number;
  altMeters: number;
  /** per second, from the same pass: the form glides with its dot between passes */
  velX: number;
  velY: number;
  velAlt: number;
  form: FormKind;
}

/** Per-index form lookup (null = uncatalogued → stays a dot). Computed once
 *  when SATCAT lands, index-aligned with the gp array/worker buffer. */
export function formsFromSatcat(
  gp: GpRecord[],
  byNorad: Map<number, SatcatRecord>,
): (FormKind | null)[] {
  return gp.map((g) => {
    const sc = byNorad.get(g.noradId);
    return sc ? classFormNamed(sc.objectType, sc.rcsSize, g.name ?? sc.name) : null;
  });
}

/** Pure: a form's size at this distance, as a share of its full size. */
export function formShare(depthKm: number): number {
  const u = Math.min(1, Math.max(0, (FORM_NEAR_KM - depthKm) / (FORM_NEAR_KM - FORM_FULL_KM)));
  return FORM_FAR_SHARE + (1 - FORM_FAR_SHARE) * u * u * (3 - 2 * u);
}

/** What the last frame was drawn with. */
export interface FormView {
  frame: FrameProjection;
  /** the camera on the unit sphere, null on the flat map: then nothing is behind the Earth */
  camera: Vec3 | null;
  /** page pixels */
  width: number;
  height: number;
  /** km per page pixel at the map's centre: turns the matrix's depth into a distance */
  kmPerPx: number;
}

/** Km per page pixel at the map's centre, on the globe and on the flat map alike. */
export const viewKmPerPx = (map: { getCenter(): { lat: number }; getZoom(): number }): number =>
  metersPerPixel(map.getCenter().lat, map.getZoom()) / 1000;

export function formView(
  map: { getCanvas(): { clientWidth: number; clientHeight: number }; getCenter(): { lat: number }; getZoom(): number },
  layer: { getFrame(): FrameProjection | null; getGlobeCamera(): Vec3 | null },
): FormView | null {
  const frame = layer.getFrame(), c = map.getCanvas();
  if (!frame || !(c.clientWidth > 0) || !(c.clientHeight > 0)) return null;
  return { frame, camera: layer.getGlobeCamera(), width: c.clientWidth, height: c.clientHeight, kmPerPx: viewKmPerPx(map) };
}

export interface PickOptions {
  cap?: number;
  /** the followed craft: it has the big model, and its place on the screen is its own */
  exclude?: number;
  /** the ones drawn now: they keep their place until another is clearly before them */
  keep?: ReadonlySet<number> | null;
  nowMs?: number;
  /** false while time runs fast: then every place is worked out anew */
  steady?: boolean;
}

interface Candidate { i: number; x: number; y: number; rank: number; inside: boolean }
const _c = new Float64Array(3);

export class FormPicker {
  private rough = new Float32Array(0);
  private roughAt = -Infinity;

  /**
   * `show`: the forms to draw, first the ones nearest to the camera and to the
   * middle of the screen. `ahead`: buffer indices of those about to show, so
   * their models can be on hand.
   */
  pick(buffer: ArrayLike<number> | null, forms: (FormKind | null)[] | null, view: FormView | null, o: PickOptions = {}): { show: MiniSat[]; ahead: number[] } {
    const show: MiniSat[] = [], ahead: number[] = [];
    if (!buffer || !forms || !view || !(view.kmPerPx > 0)) return { show, ahead };
    const n = Math.min(Math.floor(buffer.length / SAT_STRIDE), forms.length);
    const { frame, camera, width, height, kmPerPx } = view, { cap = MINI_CAP, exclude = -1, keep = null, nowMs = 0, steady = true } = o;
    // a first look at the depth alone, from places a few seconds old: it leaves a few hundred of 16,000
    const globe = frame.t > 0;
    if (globe && (this.rough.length !== n * 3 || !steady || !(nowMs - this.roughAt < ROUGH_MS) || nowMs < this.roughAt)) {
      if (this.rough.length !== n * 3) this.rough = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) this.rough.set(mercatorToSphere(buffer[i * SAT_STRIDE], buffer[i * SAT_STRIDE + 1], buffer[i * SAT_STRIDE + 2]), i * 3);
      this.roughAt = nowMs;
    }
    const M = frame.main, r = this.rough;
    // between globe and flat map the two depths differ a little: look wider there
    const slack = frame.t > 0.999 ? SLACK_KM : 6 * SLACK_KM, most = (FORM_NEAR_KM * AHEAD_NEAR + slack) / kmPerPx, least = -slack / kmPerPx;
    const found: Candidate[] = [], diag2 = (width * width + height * height) / 4;
    for (let i = 0; i < n; i++) {
      if (!forms[i] || i === exclude) continue; // uncatalogued: honest dot, never a guessed form
      const b = i * SAT_STRIDE;
      if (buffer[b + 3] < 0) continue; // sentinel slot (invalid / filtered out)
      if (globe) {
        const w = M[3] * r[i * 3] + M[7] * r[i * 3 + 1] + M[11] * r[i * 3 + 2] + M[15];
        if (w > most || w < least) continue;
      }
      projectFrameClip(frame, buffer[b], buffer[b + 1], buffer[b + 2], _c);
      const w = _c[2], depth = w * kmPerPx, kept = keep?.has(i) ?? false;
      if (!(w > 0) || depth > FORM_NEAR_KM * AHEAD_NEAR) continue; // behind the camera, or far off
      const nx = _c[0] / w, ny = _c[1] / w;
      if (Math.abs(nx) > AHEAD_EDGE || Math.abs(ny) > AHEAD_EDGE) continue;
      if (camera && earthOccludes(camera, mercatorToSphere(buffer[b], buffer[b + 1], buffer[b + 2]))) continue;
      const x = (nx * width) / 2, y = (-ny * height) / 2;
      const inside = depth <= FORM_NEAR_KM * (kept ? KEEP_NEAR : 1) && Math.abs(x) <= width / 2 + APART_PX && Math.abs(y) <= height / 2 + APART_PX;
      found.push({ i, x, y, inside, rank: ((x * x + y * y) / diag2 + DEPTH_WEIGHT * (depth / FORM_NEAR_KM) ** 2) * (kept ? KEEP_SHARE : 1) });
    }
    found.sort((a, b) => a.rank - b.rank);
    const taken: { x: number; y: number; own: boolean }[] = [];
    if (exclude >= 0 && exclude < n && buffer[exclude * SAT_STRIDE + 3] >= 0) {
      // docked craft are catalogued on their own and fly AT the station: no small form on the big model
      projectFrameClip(frame, buffer[exclude * SAT_STRIDE], buffer[exclude * SAT_STRIDE + 1], buffer[exclude * SAT_STRIDE + 2], _c);
      if (_c[2] > 0) taken.push({ x: (_c[0] / _c[2]) * width / 2, y: (-_c[1] / _c[2]) * height / 2, own: false });
    }
    for (const c of found) {
      if (show.length >= cap && ahead.length >= AHEAD_MAX) break;
      if (!c.inside || show.length >= cap) { if (ahead.length < AHEAD_MAX) ahead.push(c.i); continue; }
      const own = keep?.has(c.i) ?? false;
      if (taken.some((t) => { const gap = own && t.own ? KEEP_APART_PX : APART_PX; return (t.x - c.x) ** 2 + (t.y - c.y) ** 2 < gap * gap; })) continue;
      taken.push({ x: c.x, y: c.y, own });
      const b = c.i * SAT_STRIDE;
      show.push({ index: c.i, mercX: buffer[b], mercY: buffer[b + 1], altMeters: buffer[b + 2], velX: buffer[b + 4] || 0, velY: buffer[b + 5] || 0, velAlt: buffer[b + 6] || 0, form: forms[c.i]! });
    }
    return { show, ahead };
  }
}
