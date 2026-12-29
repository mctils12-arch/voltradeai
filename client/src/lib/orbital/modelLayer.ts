// On-map 3D spacecraft layer — EARTH TWIN / ORBITAL O5-2b (human directive:
// the 3D rendering shows ON THE WORLD MAP at the satellite's position, not
// in a side viewer). A MapLibre CustomLayerInterface (satLayer.ts is the
// template: same projection prelude, same variant caching, same failure
// latch, same far-side cull) that draws ONE class-representative mesh
// (lib/orbital/model3d) anchored at the FOLLOWED satellite's live
// SGP4-projected position — lit, slowly tumbling, riding the orbit.
//
// SCALE HONESTY: a real satellite is meters long — invisible at true scale
// from any map camera — so the form renders at a CONSTANT SCREEN SIZE
// (clip-space offsets scaled by anchor.w hold ~pixel size at any zoom),
// the standard focused-object treatment. The detail card carries the
// "representative form — derived, not imagery of this unit" caption.
//
// COST: draws ONLY while a satellite is followed (no anchor → render is a
// no-op and requests no repaint). While drawing it self-requests repaint
// for the tumble — bounded by the follow mode itself, which the user exits
// by dragging (and which LOD exits when the layer hides).

import type {
  CustomLayerInterface,
  CustomRenderMethodInput,
  Map as MapLibreMap,
} from 'maplibre-gl';
import { beginGlobeProgram, craftShaderKind, takeProgram } from "../models/programCache.js";
import { buildFormMesh, rotationMat3, type FormKind, type Mesh } from './model3d.js';
import { modelRotation } from './craftPose.js';
import { cssPixelRatio } from '../models/craftField.js';
import { DRAW_WHOLE, satSizeShare } from '../models/satDesigns.js';
import { SatMeshes, noseForward, satViewElevation, satViewYaw } from '../models/satMesh.js';
import { formShare, viewKmPerPx } from './miniSelect.js';
import { FrameProjection, NearFrame, VT_NEAR_GLSL, VT_PROJ_ELEV_GLSL, VT_PROJECT_3D_GLSL, bindNear, customLayerTransition, inDoubles, nearUniforms, projectFrameClip, type NearUniforms } from '../glElev.js';
import { SmoothPass } from '../models/smoothPass.js';

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

export interface ModelAnchor {
  mercX: number;
  mercY: number;
  altMeters: number;
}

/** Exported for modelLayer.test.ts — pins the projection/cull contract the
 *  same way satLayer.test.ts pins its shader (GLSL can't import TS). */
export const MODEL_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
${VT_NEAR_GLSL}
in vec3 a_pos;             // model space, ~[-1.2, 1.2]
in vec3 a_normal;
in vec3 a_color;
uniform vec3 u_anchor;     // mercX (0..1), mercY (0..1), altMeters
uniform mat3 u_rot;        // tumble rotation
uniform float u_scaleClip; // clip units per model unit at w=1 (pixel-constant via *w)
uniform float u_aspect;    // drawingBufferWidth / drawingBufferHeight
out vec3 v_color;
out vec3 v_normal;
void main() {
#ifdef GLOBE
  // FAR-SIDE CULL on the anchor — identical test to satLayer.ts (mirrors
  // ./occlusion; 0.998001 = OCCLUSION_RADIUS²): a model whose satellite is
  // behind the earth must vanish with it. Runs through the whole
  // globe↔mercator transition, matching satLayer (2026-07-31).
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 satPos = projectToSphere(u_anchor.xy) * (1.0 + u_anchor.z / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = satPos - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) {
      vec3 closest = cam + t * v;
      if (dot(closest, closest) < 0.998001) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec3(0.0);
        v_normal = vec3(0.0, 0.0, 1.0);
        return;
      }
    }
  }
#endif
  vec4 anchor = vtNear3D(vec2(0.0), u_vtRef.z); // the anchor, worked out in doubles (glElev)
  vec3 p = u_rot * a_pos;
  // constant-pixel-size: clip-space offset scaled by w cancels perspective
  gl_Position = anchor + vec4(p.x * u_scaleClip / u_aspect, p.y * u_scaleClip, 0.0, 0.0) * anchor.w;
  // tiny self-depth bias so the mesh's own triangles sort against each other
  gl_Position.z -= p.z * 0.0002 * anchor.w;
  v_color = a_color;
  v_normal = u_rot * a_normal;
}`;

const MODEL_FRAG_SRC = `#version 300 es
precision mediump float;
in vec3 v_color;
in vec3 v_normal;
out vec4 o;
void main() {
  vec3 light = normalize(vec3(0.45, 0.65, 0.62)); // fixed key light
  float diff = max(dot(normalize(v_normal), light), 0.0);
  o = vec4(v_color * (0.35 + 0.75 * diff), 1.0);
}`;

/** Base on-screen model height in pixels (the focused-object size). */
export const MODEL_PIXELS = 72;
/** Zoom-to-inspect ceiling — the model grows past the focus zoom (2^Δzoom)
 *  up to this, so "get really close" actually gets close. */
export const MODEL_MAX_PIXELS = 1600;
/** A form grows out of its mark, and back into it, in this long: one that comes or goes never blinks. */
export const FORM_GROW_MS = 220;
/** How long a mark waits for its satellite's own model before the general shape stands in for it: on all but a very slow line the two never swap in plain sight. */
export const FORM_WAIT_MS = 1500;
/** On-screen size of an O6-2 auto-3D mini (browse-zoom form, not focused). */
export const MINI_PIXELS = 34;
/** Same for a mini drawn as its own design: solar wings take most of the
 *  width, so it needs a little more room to read. */
export const DESIGN_MINI_PIXELS = 58;
/** A design's px is its whole wing span, a class form's roughly its body:
 *  this evens the two out, so the real shape never looks smaller. */
const DESIGN_SPAN = 1.9;
/** Focused size up to which the light mesh is enough. */
const LIGHT_MESH_PX = 60;
/** GPU memory for the designed models; the least recently drawn go first. */
const MESH_BUDGET_MB = 16;
/** Focus ring RADIUS in px — drawn at the anchor's rendered altitude. */
export const RING_PIXELS = 17;
/** Model-space half-extent the meshes are built to (model3d contract). */
export const MODEL_HALF_EXTENT = 1.2;

/** One O6-2 mini: a class form at a live buffer position (see miniSelect). */
export interface MiniModel {
  mercX: number;
  mercY: number;
  altMeters: number;
  /** per second, for the glide between passes */
  velX?: number;
  velY?: number;
  velAlt?: number;
  form: FormKind;
  /** model id under /models (lib/models/satDesigns); drawn instead of the
   *  class form once it has loaded. */
  design?: string | null;
  /** stable per-object index → deterministic static orientation. */
  index: number;
}

/** Where a mini is `dt` seconds after its fix, moved as the dots' shader moves the dots. */
export function glideMini(m: MiniModel, dt: number): { mercX: number; mercY: number; altMeters: number } {
  const x = m.mercX + (m.velX ?? 0) * dt;
  return { mercX: x - Math.floor(x), mercY: Math.min(1, Math.max(0, m.mercY + (m.velY ?? 0) * dt)), altMeters: m.altMeters + (m.velAlt ?? 0) * dt };
}

/** Pure: a followed design's longest side in px. `focusPx` is the focus size the camera gives any craft. From afar the
 *  real sizes show in how large each is drawn; moving in, that fades, so a CubeSat fills the view as the station does. */
export function designPixels(focusPx: number, model: string): number {
  const u = Math.min(1, Math.max(0, Math.log2(focusPx / MODEL_PIXELS) / Math.log2(5))), near = u * u * (3 - 2 * u);
  return focusPx * DESIGN_SPAN * satSizeShare(model) ** (1 - near);
}

export class SatModelLayer implements CustomLayerInterface {
  readonly id: string;
  readonly type = 'custom' as const;
  readonly renderingMode = '3d' as const; // depth buffer for mesh self-occlusion

  private map: MapLibreMap | null = null;
  private program: WebGLProgram | null = null;
  private cachedVariant: string | null = null;
  private bufPos: WebGLBuffer | null = null;
  private bufNor: WebGLBuffer | null = null;
  private bufCol: WebGLBuffer | null = null;
  private aPos = -1;
  private aNor = -1;
  private aCol = -1;
  private uAnchor: WebGLUniformLocation | null = null;
  private uNear: NearUniforms | null = null;
  private readonly near = new NearFrame();
  private uRot: WebGLUniformLocation | null = null;
  private uScale: WebGLUniformLocation | null = null;
  private uAspect: WebGLUniformLocation | null = null;
  private uProjMatrix: WebGLUniformLocation | null = null;
  private uProjTile: WebGLUniformLocation | null = null;
  private uProjClip: WebGLUniformLocation | null = null;
  private uProjTrans: WebGLUniformLocation | null = null;
  private uProjFallback: WebGLUniformLocation | null = null;

  private mesh: Mesh | null = null;
  private meshDirty = false;
  private form: FormKind | null = null;
  private sizeZoom: number | null = null;
  private anchor: ModelAnchor | null = null;
  private course: number | null = null;
  /** the followed craft's design, null = class form only */
  private design: string | null = null;
  private readonly designs = new SatMeshes(MESH_BUDGET_MB);
  private readonly smooth = new SmoothPass();
  private readonly frame = new FrameProjection();
  private readonly wake = (): void => { this.map?.triggerRepaint(); };
  // SELF-HEALING failures (stability audit 2026-07-20; the flightTrackLayer
  // pattern — see satLayer for the full rationale): drop GL objects on a
  // throw, count a streak, re-arm on fresh anchors/minis from the worker.
  private failStreak = 0;
  private static readonly MAX_FAIL_STREAK = 5;

  // O6-2 minis: class forms drawn at browse zoom without a click. Static
  // per-form GPU buffers (uploaded once), one small uniform-anchored draw
  // per mini, NO self-repaint: they glide with the dots they stand on, in the
  // frames the point layer asks for (static orientation, no tumble animation).
  private minis: MiniModel[] = [];
  private miniGlideSec: () => number = () => 0;
  /** per satellite: when it was picked, how far it has grown (0 to 1), and its share of the full size in the last frame */
  private grown = new Map<number, { since: number; u: number; share: number }>();
  /** forms no longer picked, shrinking where they were last drawn */
  private leaving: MiniModel[] = [];
  private lastFrameMs = 0;
  private lastGlideSec = 0;
  private readonly clip = new Float64Array(3);
  private formBuffers = new Map<FormKind, { pos: WebGLBuffer; nor: WebGLBuffer; col: WebGLBuffer; count: number }>();
  // O6 ring fix: the focus ring is drawn HERE, at the anchor's rendered
  // (altitude-projected) position — the old geojson circle sat at the
  // GROUND point, so it visibly detached from the satellite whenever the
  // camera tilted or panned away (parallax between nadir and object).
  private ringBuffer: WebGLBuffer | null = null;

  private readonly now: () => number;

  constructor(opts: { id?: string; now?: () => number } = {}) {
    this.id = opts.id ?? 'orbital-sat-model';
    this.now = opts.now ?? (() => performance.now());
  }

  /** Cached GL context so `dispose()` needs no arguments (Law IV). */
  private glRef: AnyGl | null = null;

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map;
    // Law IV: cache the context so dispose() can free GL objects without the
    // caller holding a `gl`. MapLibre only hands one to onAdd/onRemove/render,
    // so a no-arg teardown is impossible without this.
    this.glRef = gl;
    // only the wide map shows it: begun now, it is there when the first zoom out needs it
    beginGlobeProgram(gl, map, MODEL_VERT_SRC, MODEL_FRAG_SRC);
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    if (this.program) gl.deleteProgram(this.program);
    for (const b of [this.bufPos, this.bufNor, this.bufCol]) if (b) gl.deleteBuffer(b);
    for (const fb of Array.from(this.formBuffers.values())) {
      gl.deleteBuffer(fb.pos); gl.deleteBuffer(fb.nor); gl.deleteBuffer(fb.col);
    }
    this.formBuffers.clear();
    this.designs.dropGl(gl); this.smooth.dropGl(gl);
    this.warmed = false; this.leaving = []; this.grown.clear();
    for (const m of this.minis) this.grown.set(m.index, { since: this.now(), u: 0, share: 1 });
    if (this.ringBuffer) gl.deleteBuffer(this.ringBuffer);
    this.ringBuffer = null;
    this.program = null;
    this.bufPos = this.bufNor = this.bufCol = null;
    this.cachedVariant = null;
    this.map = null;
  }

  /**
   * Law IV explicit teardown. Delegates to the layer's own onRemove path
   * using the cached context, so a view unmount (or the harness's
   * toggle-on/toggle-off leak assertion) can free everything without
   * holding a `gl`. Idempotent — onRemove nulls every handle, and GL
   * deletes on a lost context are no-ops.
   */
  dispose(): void {
    const gl = this.glRef;
    this.glRef = null;
    if (gl) this.onRemove(null as unknown as MapLibreMap, gl);
    this.map = null;
  }

  /** O6-2: replace the auto-3D minis (empty/null clears). `glideSec` is the point
   *  layer's own clock (SatLayer.getGlideSec): the forms used to move once a second,
   *  when a pass landed, over dots that never stopped. */
  setMinis(minis: MiniModel[] | null, glideSec?: () => number): void {
    const drew = this.minis.length + this.leaving.length > 0, was = this.minis, t = this.now();
    this.minis = minis ?? [];
    const here = new Set(this.minis.map((m) => m.index));
    this.lastFrameMs = Math.max(this.lastFrameMs, t); // growth counts from here, not from the last time the map drew
    for (const i of Array.from(here)) if (!this.grown.has(i)) this.grown.set(i, { since: t, u: 0, share: 1 });
    // a form that is gone shrinks where it stood: its own clock has moved on with the pass it is no longer part of
    this.leaving = [...this.leaving, ...was.map((m) => ({ ...m, ...glideMini(m, this.lastGlideSec), velX: 0, velY: 0, velAlt: 0 }))]
      .filter((m) => !here.has(m.index) && (this.grown.get(m.index)?.u ?? 0) > 0);
    const left = new Set(this.leaving.map((m) => m.index));
    this.grown.forEach((_, i) => { if (!here.has(i) && !left.has(i)) this.grown.delete(i); });
    if (glideSec) this.miniGlideSec = glideSec;
    this.failStreak = 0; // fresh data re-arms rendering after transient GL failures
    if (drew || this.minis.length) this.map?.triggerRepaint(); // none before, none now: the same picture
  }

  getMiniCount(): number {
    return this.minis.length;
  }

  /** Have these models on hand: their satellites are about to show. */
  loadAhead(models: Iterable<string>): void {
    for (const m of Array.from(new Set(models))) this.designs.ready(m, this.quiet);
    this.warm ||= !this.warmed;
  }
  /** the program that draws them is built ahead too, once */
  private warm = false;
  private warmed = false;
  private readonly quiet = (): void => undefined;

  /** The form to draw at focus, or null = draw nothing (unknown class stays
   *  an honest ring-only follow — never a guessed spacecraft). */
  setForm(form: FormKind | null): void {
    if (form === this.form) return;
    this.form = form;
    this.mesh = form ? buildFormMesh(form) : null;
    this.meshDirty = true;
    this.failStreak = 0; // new focus target re-arms after transient GL failures
    this.map?.triggerRepaint();
  }

  getForm(): FormKind | null {
    return this.form;
  }

  /** The followed craft's design (lib/models/satDesigns), a model id under
   *  /models. It takes the class form's place as soon as it has loaded; a
   *  failed download leaves the form. Set on every new follow target, so one
   *  satellite's model can never appear on another. */
  setDesign(model: string | null): void {
    if (model === this.design) return;
    this.design = model;
    this.failStreak = 0;
    this.map?.triggerRepaint();
  }

  getDesign(): string | null {
    return this.design;
  }

  /** The followed satellite's live position (null = not following).
   *  NOTE: called per FRAME by the smooth-follow loop — deliberately does
   *  NOT reset failStreak (a per-frame re-arm would turn a persistent GL
   *  failure into an endless throw/recompile loop; setMinis and setForm,
   *  on tick/user cadence, are the re-arm points). */
  setAnchor(a: ModelAnchor | null): void {
    this.anchor = a;
    this.map?.triggerRepaint();
  }

  /** The way the craft flies (compass degrees): it then stands in the picture
   *  as it does over the Earth, so turning, tilting and going under it show
   *  its other sides. Null = the old three-quarter pose. */
  setCourse(deg: number | null): void {
    this.course = deg;
  }

  getAnchor(): ModelAnchor | null {
    return this.anchor;
  }

  /** The zoom the model is sized from while the satellite camera holds the
   *  view (null = the map's own). MapLibre's zoom carries a cos(latitude)
   *  factor, so at a fixed distance it swings by a whole level as the craft
   *  crosses latitudes and the model would swell and shrink with it. */
  setSizeZoom(z: number | null): void {
    this.sizeZoom = z;
  }

  /** the followed craft's size in the canvas's own pixels, before a design's wing span */
  private focusPixels(): number {
    const zoom = this.sizeZoom ?? this.map?.getZoom() ?? 0;
    return Math.min(MODEL_MAX_PIXELS, Math.max(MODEL_PIXELS, MODEL_PIXELS * Math.pow(2, zoom - 4.3)));
  }

  /** Half of what is drawn of the followed craft, page px: what a finger can hit. 0 = nothing followed. It never claims
   *  the whole view: however close the camera is, there is somewhere to tap off it. */
  focusRadiusPx(): number {
    const c = this.map?.getCanvas();
    if (!this.anchor || !c) return 0;
    if (!this.design && !this.mesh) return RING_PIXELS;
    const w = c.clientWidth || 1, h = c.clientHeight || 1, ratio = (c.width || w) / w;
    return Math.min((this.design ? designPixels(this.focusPixels(), this.design) : this.focusPixels()) / 2 / ratio, 0.35 * Math.min(w, h));
  }

  /** Half the drawn size of a small form, page px; null when this one is drawn as a plain mark. */
  miniRadiusPx(index: number): number | null {
    const m = this.minis.find((x) => x.index === index), g = this.grown.get(index);
    if (!m || !g || g.u === 0) return null;
    return (g.share * (m.design ? DESIGN_MINI_PIXELS * satSizeShare(m.design) : MINI_PIXELS)) / 2;
  }

  getRenderFailed(): boolean {
    return this.failStreak >= SatModelLayer.MAX_FAIL_STREAK;
  }

  /** Forget every GL handle (deletes on a lost context are safe no-ops) so
   *  the next render rebuilds from scratch on the recovered context. */
  private dropGlObjects(gl?: AnyGl): void {
    try {
      if (gl) {
        if (this.program) gl.deleteProgram(this.program);
        for (const b of [this.bufPos, this.bufNor, this.bufCol]) if (b) gl.deleteBuffer(b);
        for (const fb of Array.from(this.formBuffers.values())) {
          gl.deleteBuffer(fb.pos); gl.deleteBuffer(fb.nor); gl.deleteBuffer(fb.col);
        }
        if (this.ringBuffer) gl.deleteBuffer(this.ringBuffer);
      }
    } catch { /* context gone — handles are already invalid */ }
    this.program = null;
    this.cachedVariant = null;
    this.bufPos = this.bufNor = this.bufCol = null;
    this.formBuffers.clear();
    this.ringBuffer = null;
    this.designs.dropGl(gl ?? null); this.smooth.dropGl(gl ?? null);
    this.warmed = false;
    this.meshDirty = this.mesh != null;
  }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.failStreak >= SatModelLayer.MAX_FAIL_STREAK) return;
    const focused = !!(this.anchor && (this.design || this.mesh));
    // an anchor with NO mesh (unknown class) still draws the focus RING
    const idle = !this.anchor && this.minis.length === 0 && this.leaving.length === 0;
    if (idle && !this.warm) return; // nothing to draw → zero cost, no repaint
    try {
      if (this.warm && typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext && this.designs.prepare(gl, args, this.map, this.quiet)) {
        this.warm = false;
        this.warmed = true;
      }
      if (idle) return;
      this.renderInner(gl, args, focused);
      this.failStreak = 0; // a clean frame ends any failure streak
      // NO self-repaint: the attitude is camera-driven (gestures repaint the
      // map themselves) and position updates arrive via setAnchor each tick.
    } catch (e) {
      this.failStreak++;
      this.dropGlObjects(gl); // stale handles from a lost context throw forever
      // eslint-disable-next-line no-console
      console.error(
        `SatModelLayer: render failure ${this.failStreak}/${SatModelLayer.MAX_FAIL_STREAK} ` +
        '(GL objects dropped for a clean retry; map continues):', e);
    }
  }

  private renderInner(gl: AnyGl, args: CustomRenderMethodInput, focused: boolean): void {
    // which craft can be drawn as their own design this frame; the rest keep
    // the class form while a model downloads
    const gl2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext ? gl : null;
    const minis = this.leaving.length ? [...this.minis, ...this.leaving] : this.minis, t = this.now();
    const wanted = !!(this.anchor && this.design) || minis.some((m) => m.design);
    const lit = wanted && gl2 && this.designs.prepare(gl2, args, this.map, this.wake) ? gl2 : null;
    const focusDesign = lit && this.anchor && this.design && this.designs.ready(this.design, this.wake) ? this.design : null;
    const designed = new Set<MiniModel>();
    if (lit) for (const m of minis) if (m.design && this.designs.ready(m.design, this.wake)) designed.add(m);

    const sd = craftShaderKind(gl, this.map, args.shaderData); // one program for globe and flat: a zoom across never waits for a new one
    if (this.program == null || this.cachedVariant !== sd.variantName) {
      this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
      this.meshDirty = true;
    }
    if (this.program == null) return;
    gl.useProgram(this.program);

    const pd = args.defaultProjectionData;
    if (this.uProjMatrix) gl.uniformMatrix4fv(this.uProjMatrix, false, pd.mainMatrix);
    if (this.uProjTile) {
      gl.uniform4f(this.uProjTile,
        pd.tileMercatorCoords[0], pd.tileMercatorCoords[1],
        pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
    }
    if (this.uProjClip) {
      gl.uniform4f(this.uProjClip,
        pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
    }
    // B1: MapLibre's own globeness through the globe→mercator band (glElev)
    if (this.uProjTrans) gl.uniform1f(this.uProjTrans, customLayerTransition(this.map, pd));
    if (this.uProjFallback) gl.uniformMatrix4fv(this.uProjFallback, false, pd.fallbackMatrix);
    const exact = inDoubles(this.map, pd), trans = customLayerTransition(this.map, pd);
    const setAnchor = (p: ModelAnchor) => {
      if (this.uAnchor) gl.uniform3f(this.uAnchor, p.mercX, p.mercY, p.altMeters);
      if (this.uNear) bindNear(gl, this.uNear, this.near.aim(exact, trans, p.mercX, p.mercY, p.altMeters));
    };

    const h = gl.drawingBufferHeight || 1;
    const w = gl.drawingBufferWidth || 1;
    const drawn = minis.length ? this.growForms(minis, designed, exact, trans, t) : minis;
    if (this.uAspect) gl.uniform1f(this.uAspect, w / h);

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.disable(gl.BLEND); // opaque meshes

    const enableAttrs = (loc: number) => {
      if (loc < 0) return;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    };

    // ── the FOCUSED model (dynamic mesh: real > form) — CAMERA-DRIVEN
    // attitude (human directive: "stop the rotating … it's like YOU'RE
    // doing the rotating"): the model holds still in space; rotating/
    // pitching the MAP views it from a different side. No animation, no
    // self-repaint — the map repaints during gestures anyway. ──
    const mesh = this.mesh;
    const anchor = this.anchor;
    const bearingRad = ((this.map?.getBearing?.() ?? 0) * Math.PI) / 180;
    const pitchRad = ((this.map?.getPitch?.() ?? 0) * Math.PI) / 180;
    // Locked on (lib/orbital/craftPose): how a craft flying its course looks
    // from where the camera is, underside included. Otherwise a base 3/4
    // attitude + the camera's own bearing/pitch: drag-rotate orbits the
    // craft, tilt looks over/under it.
    const c = this.course == null ? null : this.map?.getCenter();
    const flown = this.course != null && c && anchor
      ? modelRotation({ lng: c.lng, lat: c.lat, bearing: this.map?.getBearing() ?? 0, pitch: this.map?.getPitch() ?? 0, roll: this.map?.getRoll?.() ?? 0 },
        { lonDeg: anchor.mercX * 360 - 180, latDeg: (2 * Math.atan(Math.exp(Math.PI * (1 - 2 * anchor.mercY))) * 180) / Math.PI - 90 }, this.course)
      : null;
    const attitude = flown ?? rotationMat3(0.6 - bearingRad, 0.3 + pitchRad * 0.7);
    // zoom-to-inspect (human directive: "get really close and see it"):
    // past the focus zoom the model grows with the camera, up to a cap
    const px = this.focusPixels();
    if (focused && mesh && anchor && !focusDesign) {
      setAnchor(anchor);
      if (this.uRot) gl.uniformMatrix3fv(this.uRot, false, attitude);
      if (this.uScale) gl.uniform1f(this.uScale, ((px / (2 * MODEL_HALF_EXTENT)) * 2) / h);
      const bind = (buf: WebGLBuffer | null, loc: number, data: Float32Array) => {
        if (!buf || loc < 0) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        if (this.meshDirty) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      };
      if (!this.bufPos) this.bufPos = gl.createBuffer();
      if (!this.bufNor) this.bufNor = gl.createBuffer();
      if (!this.bufCol) this.bufCol = gl.createBuffer();
      bind(this.bufPos, this.aPos, mesh.positions);
      bind(this.bufNor, this.aNor, mesh.normals);
      bind(this.bufCol, this.aCol, mesh.colors);
      this.meshDirty = false;
      gl.drawArrays(gl.TRIANGLES, 0, mesh.vertexCount);
    }

    // ── O6-2 MINIS: static per-form buffers, one small draw per mini,
    // deterministic per-object orientation (no animation) ──
    if (drawn.length) {
      const dt = this.miniGlideSec(), ratio = typeof this.map?.getCanvas === 'function' ? cssPixelRatio(this.map, w) : 1; // page pixels: a sharp phone screen used to show these at half size
      this.lastGlideSec = dt;
      for (const mini of drawn) {
        if (designed.has(mini)) continue;
        if (this.uScale) gl.uniform1f(this.uScale, ((MINI_PIXELS * ratio * this.grown.get(mini.index)!.share / (2 * MODEL_HALF_EXTENT)) * 2) / h);
        let fb = this.formBuffers.get(mini.form);
        if (!fb) {
          const m = buildFormMesh(mini.form);
          const mk = (data: Float32Array): WebGLBuffer => {
            const b = gl.createBuffer();
            if (!b) throw new Error('SatModelLayer: createBuffer failed');
            gl.bindBuffer(gl.ARRAY_BUFFER, b);
            gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
            return b;
          };
          fb = { pos: mk(m.positions), nor: mk(m.normals), col: mk(m.colors), count: m.vertexCount };
          this.formBuffers.set(mini.form, fb);
        }
        setAnchor(glideMini(mini, dt));
        if (this.uRot) gl.uniformMatrix3fv(this.uRot, false, rotationMat3(mini.index * 2.399, 0.35));
        gl.bindBuffer(gl.ARRAY_BUFFER, fb.pos); enableAttrs(this.aPos);
        gl.bindBuffer(gl.ARRAY_BUFFER, fb.nor); enableAttrs(this.aNor);
        gl.bindBuffer(gl.ARRAY_BUFFER, fb.col); enableAttrs(this.aCol);
        gl.drawArrays(gl.TRIANGLES, 0, fb.count);
      }
    }

    // ── FOCUS RING at the anchor's rendered altitude — ONLY when there is
    // no model to see (unknown class): the human was clear that a circle
    // around a visible spacecraft is clutter ("i don't want a circle
    // around the sat"); with a mesh drawn, the model IS the focus marker ──
    if (this.anchor && !focusDesign && !(focused && mesh)) {
      if (!this.ringBuffer) {
        const segs = 36;
        const ring = new Float32Array(segs * 3);
        for (let i = 0; i < segs; i++) {
          const a = (i / segs) * Math.PI * 2;
          ring[i * 3] = Math.cos(a) * MODEL_HALF_EXTENT;
          ring[i * 3 + 1] = Math.sin(a) * MODEL_HALF_EXTENT;
          ring[i * 3 + 2] = 0;
        }
        this.ringBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, ring, gl.STATIC_DRAW);
      }
      setAnchor(this.anchor);
      if (this.uRot) gl.uniformMatrix3fv(this.uRot, false, new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]));
      if (this.uScale) gl.uniform1f(this.uScale, ((RING_PIXELS / MODEL_HALF_EXTENT) * 2) / h);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuffer);
      if (this.aPos >= 0) {
        gl.enableVertexAttribArray(this.aPos);
        gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, 0, 0);
      }
      // constant-attribute trick (airLayer precedent): flat normal + the
      // focus amber, no per-vertex buffers needed for a chrome ring
      if (this.aNor >= 0) { gl.disableVertexAttribArray(this.aNor); gl.vertexAttrib3f(this.aNor, 0, 0, 1); }
      if (this.aCol >= 0) { gl.disableVertexAttribArray(this.aCol); gl.vertexAttrib3f(this.aCol, 1.0, 0.82, 0.4); }
      gl.drawArrays(gl.LINE_LOOP, 0, 36);
    }

    gl.disable(gl.CULL_FACE);
    for (const loc of [this.aPos, this.aNor, this.aCol]) {
      if (loc >= 0) gl.disableVertexAttribArray(loc);
    }

    // ── the designed models, lit by the real sun (lib/models/satMesh)
    if (gl2 && (focusDesign || designed.size)) {
      const ratio = cssPixelRatio(this.map, w), now = Date.now(), dt = this.miniGlideSec();
      const att = (model: string) => rotationMat3(satViewYaw(model) - bearingRad, satViewElevation(pitchRad, model));
      if (designed.size) this.designs.begin(gl2, args, this.map);
      for (const m of drawn) {
        if (!designed.has(m)) continue;
        this.designs.draw(gl2, m.design as string, { ...glideMini(m, dt), rot: att(m.design as string), px: DESIGN_MINI_PIXELS * satSizeShare(m.design as string) * this.grown.get(m.index)!.share * ratio, hi: DRAW_WHOLE.has(m.design as string) }, now);
      }
      if (designed.size) this.designs.end(gl2);
      if (focusDesign && anchor) {
        const size = designPixels(px, focusDesign);
        this.frame.capture(exact, trans);
        const pose = { mercX: anchor.mercX, mercY: anchor.mercY, altMeters: anchor.altMeters, rot: flown ? noseForward(flown) : att(focusDesign), px: size, hi: px > LIGHT_MESH_PX * ratio || DRAW_WHOLE.has(focusDesign) };
        this.smooth.at(gl2, this.frame, { mercX: anchor.mercX, mercY: anchor.mercY, altZ: anchor.altMeters }, size * 0.9, 0, this.wake, () => {
          this.designs.begin(gl2, args, this.map);
          this.designs.draw(gl2, focusDesign, pose, now);
          this.designs.end(gl2);
        }, this.designs.boxOf(gl2, this.frame, focusDesign, pose));
      }
    }
  }

  /** One step of every form's growth, and its size for this frame: by how far it has grown and how near it is.
   *  Returns the ones to draw; asks for another frame while any is on its way. */
  private growForms(minis: MiniModel[], designed: ReadonlySet<MiniModel>, frame: Parameters<FrameProjection['capture']>[0], trans: number, t: number): MiniModel[] {
    const step = Math.min(1, Math.max(0, t - this.lastFrameMs) / FORM_GROW_MS), leaving = new Set(this.leaving), out: MiniModel[] = [];
    this.lastFrameMs = t;
    const kmPerPx = typeof this.map?.getCenter === 'function' ? viewKmPerPx(this.map) : 0;
    this.frame.capture(frame, trans);
    let moving = false;
    for (const m of minis) {
      const g = this.grown.get(m.index);
      if (!g) continue;
      const going = leaving.has(m);
      if (!going && g.u === 0 && m.design && !designed.has(m) && t - g.since < FORM_WAIT_MS) continue; // its own model is on the way
      g.u = going ? Math.max(0, g.u - step) : Math.min(1, g.u + (g.u === 0 ? Math.min(Math.max(step, 0.02), 0.15) : step)); // the first step is small, however long the map stood still
      if (going ? g.u > 0 : g.u < 1) moving = true;
      if (g.u <= 0) { this.grown.delete(m.index); continue; }
      projectFrameClip(this.frame, m.mercX, m.mercY, m.altMeters, this.clip);
      g.share = formShare(this.clip[2] * kmPerPx) * (1 - (1 - g.u) ** 2);
      out.push(m);
    }
    this.leaving = this.leaving.filter((m) => this.grown.has(m.index));
    if (moving) this.wake();
    return out;
  }

  private compile(gl: AnyGl, prelude: string, define: string, variant: string): void {
    if (this.program) {
      gl.deleteProgram(this.program);
      this.program = null;
    }
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error('SatModelLayer: createShader failed');
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error('SatModelLayer: shader compile failed: ' + log);
      }
      return sh;
    };
    let p = takeProgram(gl, MODEL_VERT_SRC(prelude, define), MODEL_FRAG_SRC);
    if (!p) {
      const vs = mk(gl.VERTEX_SHADER, MODEL_VERT_SRC(prelude, define));
      const fs = mk(gl.FRAGMENT_SHADER, MODEL_FRAG_SRC);
      const fresh = gl.createProgram();
      if (!fresh) throw new Error('SatModelLayer: createProgram failed');
      gl.attachShader(fresh, vs);
      gl.attachShader(fresh, fs);
      gl.linkProgram(fresh);
      if (!gl.getProgramParameter(fresh, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(fresh);
        gl.deleteProgram(fresh);
        throw new Error('SatModelLayer: program link failed: ' + log);
      }
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      p = fresh;
    }
    this.program = p;
    this.cachedVariant = variant;
    this.aPos = gl.getAttribLocation(p, 'a_pos');
    this.aNor = gl.getAttribLocation(p, 'a_normal');
    this.aCol = gl.getAttribLocation(p, 'a_color');
    this.uAnchor = gl.getUniformLocation(p, 'u_anchor');
    this.uNear = nearUniforms(gl, p);
    this.uRot = gl.getUniformLocation(p, 'u_rot');
    this.uScale = gl.getUniformLocation(p, 'u_scaleClip');
    this.uAspect = gl.getUniformLocation(p, 'u_aspect');
    this.uProjMatrix = gl.getUniformLocation(p, 'u_projection_matrix');
    this.uProjTile = gl.getUniformLocation(p, 'u_projection_tile_mercator_coords');
    this.uProjClip = gl.getUniformLocation(p, 'u_projection_clipping_plane');
    this.uProjTrans = gl.getUniformLocation(p, 'u_projection_transition');
    this.uProjFallback = gl.getUniformLocation(p, 'u_projection_fallback_matrix');
  }
}

// ── Law IV budget declaration ───────────────────────────────────────────────
// Per-form mesh buffers (position/normal/colour), one set per distinct
// satellite form rather than per instance. Meshes are the heaviest thing
// this renderer uploads, hence the larger budget against a much smaller
// feature cap.
export const maxFeatures = 64;
export const vramBudget = 8 + MESH_BUDGET_MB; // MB
