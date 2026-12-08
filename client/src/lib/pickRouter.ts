// pickRouter — ONE click arbiter for every pickable thing on the /data map.
//
// Why (human report 2026-12-08, Screenshot_157): clicking just beside a
// fiber cable with the satellite layer on opened "Starlink coverage". Each
// layer decided on its own whether it was hit: MapLibre's layer-scoped
// click tests the EXACT pixel, so a 1–2 px cable missed by 3 px was "empty
// ground", and the satellite handler's coverage fallback took the click.
// Every new layer added another private hit test and another claim flag
// (__vtAirClaim / __vtFeatClaim), so the screen got harder to click as
// layers were added.
//
// The contract (human directive, same day): a click resolves against where
// things are ACTUALLY DRAWN in 3D — real altitude, real position, through
// the current camera — so the same screen spot can resolve differently in a
// side view than in a top-down view.
//
//  - Vector layers: queried in a box around the click; each feature's
//    distance is measured in SCREEN pixels against its geometry projected
//    through the live camera (map.project: globe, pitch, bearing, terrain).
//  - Custom WebGL layers (satellites, 3D aircraft, …) register a PICKER that
//    projects its objects at their real altitude with the same frame matrix
//    its shader drew with, and returns its nearest object + screen distance.
//  - Arbitration: anything effectively UNDER the cursor (≤ ON_TOP_PX) is
//    ordered by what is drawn in front — an elevated object at that pixel
//    lies between the camera and the ground (the ground is opaque; occluded
//    objects never become candidates), so it wins; among ground features a
//    point beats a line beats an area. Otherwise the nearest wins.
//  - Exactly ONE handler runs. Fallbacks (the coverage report) only run when
//    nothing is in range. The claim flags are stamped by the router so the
//    deferred click-off handler keeps working unchanged.
//
// Pure geometry + arbitration are exported for node tests (no maplibre).

export const PICK = {
  /** vector query half-box / custom-picker tolerance, mouse */
  MOUSE_TOL_PX: 8,
  /** same, touch (fingers are ~10 mm) */
  TOUCH_TOL_PX: 14,
  /** within this distance a candidate counts as drawn under the cursor */
  ON_TOP_PX: 4,
  /** point symbols are drawn as icons, not pixels: their hit radius */
  POINT_RADIUS_PX: 6,
} as const;

/** Draw-order rank among ground features (higher wins a tie). */
export const RANK = { fill: 1, line: 2, point: 3, elevated: 4 } as const;

/** Depth of anything drawn ON the ground surface — farther than any
 *  non-occluded elevated object at the same pixel. */
export const GROUND_DEPTH = Number.POSITIVE_INFINITY;

export type Claim = "air" | "feat";

/** The DOM event behind a map click, as the claim protocol and the touch
 *  test read it (MapLibre hands the real MouseEvent/TouchEvent/PointerEvent). */
export interface ClickOrigin {
  pointerType?: string;
  type?: string;
  __vtAirClaim?: boolean;
  __vtFeatClaim?: boolean;
}

/** The slice of a MapLibre MapMouseEvent the router and pickers use. */
export interface ClickEvent {
  point: XY;
  lngLat?: { lng: number; lat: number };
  originalEvent?: ClickOrigin;
  features?: unknown[];
}

export interface PickCandidate {
  /** layer id or picker key — for logs/tests */
  source: string;
  /** screen distance from the click to the drawn object, px */
  distPx: number;
  /** smaller = nearer the camera; GROUND_DEPTH for ground-draped features */
  depth: number;
  rank: number;
  claim: Claim;
  activate: (e: ClickEvent) => void;
}

/** Choose the one candidate a click means, or null for empty ground. */
export function arbitrate(cands: readonly PickCandidate[], onTopPx: number = PICK.ON_TOP_PX): PickCandidate | null {
  const valid = cands.filter((c) => Number.isFinite(c.distPx) && c.distPx >= 0);
  if (!valid.length) return null;
  const onTop = valid.filter((c) => c.distPx <= onTopPx);
  // depth compare that treats two GROUND_DEPTHs (∞ − ∞ = NaN) as a tie
  const byDepth = (a: PickCandidate, b: PickCandidate) => (a.depth === b.depth ? 0 : a.depth - b.depth);
  const sorted = onTop.length
    ? [...onTop].sort((a, b) => byDepth(a, b) || (b.rank - a.rank) || (a.distPx - b.distPx))
    : [...valid].sort((a, b) => (a.distPx - b.distPx) || (b.rank - a.rank) || byDepth(a, b));
  return sorted[0];
}

// ── screen-space geometry ────────────────────────────────────────────────

export interface XY { x: number; y: number }

/** GeoJSON geometry, loosely: coordinates are nested number arrays. */
export interface Geometry {
  type: string;
  coordinates?: unknown;
  geometries?: Geometry[];
}
export type Projector = (lng: number, lat: number) => XY | null;

export function distToSegment(p: XY, a: XY, b: XY): number {
  const vx = b.x - a.x, vy = b.y - a.y;
  const len2 = vx * vx + vy * vy;
  let t = len2 > 0 ? ((p.x - a.x) * vx + (p.y - a.y) * vy) / len2 : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p.x - (a.x + t * vx), p.y - (a.y + t * vy));
}

function projRing(ring: number[][], project: Projector): (XY | null)[] {
  return ring.map((c) => project(c[0], c[1]));
}

function distToPath(p: XY, pts: (XY | null)[]): number {
  let best = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    if (!a) continue;
    best = Math.min(best, Math.hypot(p.x - a.x, p.y - a.y));
    const b = pts[i + 1];
    if (b) best = Math.min(best, distToSegment(p, a, b));
  }
  return best;
}

function insideRing(p: XY, pts: (XY | null)[]): boolean {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const a = pts[i], b = pts[j];
    if (!a || !b) continue;
    if ((a.y > p.y) !== (b.y > p.y) && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

function polygonDist(p: XY, rings: number[][][], project: Projector): number {
  const pr = rings.map((r) => projRing(r, project));
  if (pr.length && insideRing(p, pr[0]) && !pr.slice(1).some((h) => insideRing(p, h))) return 0;
  return pr.reduce((m, r) => Math.min(m, distToPath(p, r)), Infinity);
}

/** Screen distance (px) from p to a GeoJSON geometry drawn through `project`.
 *  Points get POINT_RADIUS_PX of icon allowance. Infinity when unprojectable. */
export function screenDistance(geom: Geometry | null | undefined, p: XY, project: Projector): number {
  if (!geom) return Infinity;
  type Pos = number[];
  const c = geom.coordinates;
  const minOf = (xs: number[]) => xs.reduce((m, v) => Math.min(m, v), Infinity);
  switch (geom.type) {
    case "Point": {
      const pt = c as Pos;
      const q = project(pt[0], pt[1]);
      return q ? Math.max(0, Math.hypot(p.x - q.x, p.y - q.y) - PICK.POINT_RADIUS_PX) : Infinity;
    }
    case "MultiPoint":
      return minOf((c as Pos[]).map((pt) => screenDistance({ type: "Point", coordinates: pt }, p, project)));
    case "LineString":
      return distToPath(p, projRing(c as Pos[], project));
    case "MultiLineString":
      return minOf((c as Pos[][]).map((l) => distToPath(p, projRing(l, project))));
    case "Polygon":
      return polygonDist(p, c as Pos[][], project);
    case "MultiPolygon":
      return minOf((c as Pos[][][]).map((poly) => polygonDist(p, poly, project)));
    case "GeometryCollection":
      return minOf((geom.geometries ?? []).map((g) => screenDistance(g, p, project)));
    default:
      return Infinity;
  }
}

export function rankForLayerType(type: string | undefined, geomType?: string): number {
  if (type === "fill" || type === "fill-extrusion") return RANK.fill;
  if (type === "line") return RANK.line;
  if (type === "symbol" || type === "circle" || type === "heatmap") {
    return geomType && /Line/.test(geomType) ? RANK.line : RANK.point;
  }
  if (geomType && /Polygon/.test(geomType)) return RANK.fill;
  if (geomType && /Line/.test(geomType)) return RANK.line;
  return RANK.point;
}

/** Screen distance of a custom layer's nearest object WITHOUT re-implementing
 *  its projection: its own pure picker (same frame matrix the shader used) is
 *  asked "is anything within tol?" and the tolerance is bisected down. Keeps
 *  each layer's projection the single source of truth. Returns null on miss. */
export function bisectHitDistance(hitWithin: (tolPx: number) => boolean, maxTolPx: number, precisionPx = 0.5): number | null {
  if (!hitWithin(maxTolPx)) return null;
  let lo = 0, hi = maxTolPx;
  while (hi - lo > precisionPx) {
    const mid = (lo + hi) / 2;
    if (hitWithin(mid)) hi = mid; else lo = mid;
  }
  return hi;
}

export function isTouchEvent(e: ClickEvent | null | undefined): boolean {
  const oe = e?.originalEvent;
  if (!oe) return false;
  if (oe.pointerType) return oe.pointerType === "touch" || oe.pointerType === "pen";
  return typeof oe.type === "string" && oe.type.startsWith("touch");
}

export function stampClaim(e: ClickEvent, claim: Claim): void {
  const oe = e?.originalEvent;
  if (!oe) return;
  if (claim === "air") oe.__vtAirClaim = true;
  else oe.__vtFeatClaim = true;
}

// ── the router ───────────────────────────────────────────────────────────

/** The slice of a MapLibre map the router needs (structural: testable). */
export interface RoutableMap {
  on(type: string, handler: (e: ClickEvent) => void): void;
  off(type: string, handler: (e: ClickEvent) => void): void;
  queryRenderedFeatures(geom: [[number, number], [number, number]] | [number, number], opts?: { layers?: string[] }): RenderedFeature[];
  project(lngLat: [number, number]): XY;
  getLayer?(id: string): unknown;
}

/** A rendered vector feature as queryRenderedFeatures returns it. */
export interface RenderedFeature {
  layer?: { id?: string; type?: string };
  geometry?: Geometry;
  properties?: unknown;
}

export interface PickerCtx { e: ClickEvent; point: XY; tolPx: number; touch: boolean }
export type Picker = (ctx: PickerCtx) => PickCandidate | null;
/** returns true when it handled the click (stops further fallbacks) */
export type Fallback = (e: ClickEvent) => boolean | void;

export function isRoutableMap(map: unknown): map is RoutableMap {
  const m = map as Partial<RoutableMap> | null;
  return !!m && typeof m.queryRenderedFeatures === "function" && typeof m.project === "function";
}

export class PickRouter {
  private layers = new Map<string, Set<(e: ClickEvent) => void>>();
  private pickers = new Map<string, Picker>();
  private fallbacks: { key: string; order: number; fn: Fallback }[] = [];
  private installed = false;
  /** last decision, for the perf/debug HUD and tests */
  last: { source: string | null; candidates: number } = { source: null, candidates: 0 };

  constructor(private map: RoutableMap) {}

  private install() {
    if (this.installed) return;
    this.installed = true;
    this.map.on("click", this.onClick);
  }

  registerLayers(ids: string[], onClick: (e: ClickEvent) => void): () => void {
    this.install();
    for (const id of ids) {
      let s = this.layers.get(id);
      if (!s) this.layers.set(id, (s = new Set()));
      s.add(onClick);
    }
    return () => {
      for (const id of ids) {
        const s = this.layers.get(id);
        if (!s) continue;
        s.delete(onClick);
        if (!s.size) this.layers.delete(id);
      }
    };
  }

  registerPicker(key: string, picker: Picker): () => void {
    this.install();
    this.pickers.set(key, picker);
    return () => { if (this.pickers.get(key) === picker) this.pickers.delete(key); };
  }

  registerFallback(key: string, fn: Fallback, order = 0): () => void {
    this.install();
    const entry = { key, order, fn };
    this.fallbacks.push(entry);
    this.fallbacks.sort((a, b) => a.order - b.order);
    return () => { this.fallbacks = this.fallbacks.filter((f) => f !== entry); };
  }

  /** Gather every candidate for a click (exported for tests/HUD). */
  candidates(e: ClickEvent): PickCandidate[] {
    const point: XY = e.point;
    const touch = isTouchEvent(e);
    const tolPx = touch ? PICK.TOUCH_TOL_PX : PICK.MOUSE_TOL_PX;
    const out: PickCandidate[] = [];

    const ids = [...this.layers.keys()].filter((id) => !this.map.getLayer || this.map.getLayer(id));
    if (ids.length) {
      let feats: RenderedFeature[] = [];
      try {
        feats = this.map.queryRenderedFeatures(
          [[point.x - tolPx, point.y - tolPx], [point.x + tolPx, point.y + tolPx]],
          { layers: ids },
        ) ?? [];
      } catch { feats = []; }
      // EXACT-PIXEL HITS (2026-12-08, visual review): MapLibre's own point
      // query knows each feature's DRAWN extent — a 34 px icon, a text
      // label, a 20 px ring, a wide line. Geometry distance alone only knows
      // the anchor/centerline, so a click on an icon's edge or its label
      // measured > tol and fell through to the coverage fallback. Anything
      // drawn under the exact pixel is distance 0 (the legacy layer-scoped
      // hit test, kept as a strict subset of what the router accepts).
      let exact: RenderedFeature[] = [];
      try {
        exact = this.map.queryRenderedFeatures([point.x, point.y], { layers: ids }) ?? [];
      } catch { exact = []; }
      const project: Projector = (lng, lat) => {
        try {
          const q = this.map.project([lng, lat]);
          return q && Number.isFinite(q.x) && Number.isFinite(q.y) ? q : null;
        } catch { return null; }
      };
      // per layer: every feature with its distance, nearest first
      const byLayer = new Map<string, { f: RenderedFeature; d: number }[]>();
      for (const f of exact) {
        const lid = f?.layer?.id;
        if (!lid || !this.layers.has(lid)) continue;
        let arr = byLayer.get(lid);
        if (!arr) byLayer.set(lid, (arr = []));
        arr.push({ f, d: 0 });
      }
      for (const f of feats) {
        const lid = f?.layer?.id;
        if (!lid || !this.layers.has(lid)) continue;
        const d = screenDistance(f.geometry, point, project);
        if (!(d <= tolPx)) continue;
        let arr = byLayer.get(lid);
        if (!arr) byLayer.set(lid, (arr = []));
        arr.push({ f, d });
      }
      for (const [lid, arr] of byLayer) {
        arr.sort((a, b) => a.d - b.d);
        const best = arr[0];
        const handlers = [...(this.layers.get(lid) ?? [])];
        out.push({
          source: lid,
          distPx: best.d,
          depth: GROUND_DEPTH,
          rank: rankForLayerType(best.f.layer?.type, best.f.geometry?.type),
          claim: "feat",
          activate: (ev: ClickEvent) => {
            const evt = Object.assign(Object.create(Object.getPrototypeOf(ev) ?? Object.prototype), ev, {
              features: arr.map((x) => x.f),
            });
            for (const h of handlers) { try { h(evt); } catch (err) { console.error("[pickRouter] layer click", lid, err); } }
          },
        });
      }
    }

    for (const [key, picker] of this.pickers) {
      try {
        const c = picker({ e, point, tolPx, touch });
        if (c) out.push(c);
      } catch (err) { console.error("[pickRouter] picker", key, err); }
    }
    return out;
  }

  readonly onClick = (e: ClickEvent): void => {
    const cands = this.candidates(e);
    const win = arbitrate(cands);
    this.last = { source: win?.source ?? null, candidates: cands.length };
    if (win) {
      stampClaim(e, win.claim);
      win.activate(e);
      return;
    }
    for (const f of this.fallbacks) {
      try { if (f.fn(e)) return; } catch (err) { console.error("[pickRouter] fallback", f.key, err); }
    }
  };
}

const routers = new WeakMap<object, PickRouter>();

/** The one router for this map (created on first use). */
export function getPickRouter(map: RoutableMap): PickRouter {
  let r = routers.get(map);
  if (!r) routers.set(map, (r = new PickRouter(map)));
  return r;
}
