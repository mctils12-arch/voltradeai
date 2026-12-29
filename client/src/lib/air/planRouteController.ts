// PLANNED-ROUTE CONTROLLER — the imperative half of the gray planned-route
// curtain for the ONE selected aircraft: owns the abortable plan fetch
// (select → now, then every PLAN_REFRESH_MS, and immediately when the plane
// is >10 nm off the drawn plan), builds the plan geometry in the live
// curtain's display datum, drives PlanCurtainLayer and the destination
// label, and publishes the card-row state through a tiny external store
// (so a 60 s refresh re-renders only the row, never the 16k-line map page).
//
// Everything the controller touches is injected (map, fetch, frame loop,
// document, timers) — the test drives it headless with fakes, including the
// teardown contract: stop() aborts the in-flight request, clears every
// timer, removes the layer, disposes it and removes the label element.
//
// DATUM (why it is not simply datamap's displayAltReal): the live curtain
// reads our own DEM tiles (lib/elevation, z9, 40-tile LRU) for its ground.
// A trans-oceanic plan would touch hundreds of z9 tiles and evict the live
// track's tiles on every build. So the plan reads the DEM only within
// PLAN_DEM_RADIUS_M of the plane (the stretch the user is actually looking
// at when following, and where the seam must match the live curtain
// exactly), the published field elevation near the two airports, and the
// rendered terrain MESH (no fetch) where terrain is on. Elsewhere the ground
// is unknown and treated as 0 — a cruise-altitude curtain is visually
// unaffected, and the geometry refreshes as the plane advances.

import {
  PLAN_REFRESH_MS,
  fetchFiledRoute,
  fetchFlightPlan,
  labelableFixIndices,
  planDestLabel,
  planVectoringAllowed,
  planDrawable,
  normCallsign,
  planGeometryKey,
  shouldCallsignRefetch,
  shouldDeviationRefetch,
  type FlightPlan,
  type PlanPoint,
  type PlanQuery,
} from './flightPlan.js';
import {
  PlanCurtainLayer,
  reportPlanError,
  buildOriginalLineVertices,
  buildPlanGeometry,
  densifyPlan,
  PLAN_FIX_LABEL_MAX,
  type DensePlan,
  type PlanFix,
  type PlanFixSlot,
  type PlanLocation,
  type PlanSeam,
} from './planCurtainLayer.js';
import { LANDED_START, nextLanded } from './planLanded.js';
import { overStretchedGround, resolveGroundDisplayZ } from './groundDatum.js';
import { CURTAIN_BELOW_TERRAIN_M, distMeters } from './trackModel.js';
import { lonLatToMercator, mercatorToLonLat } from '../orbital/satBuffer.js';
import type { FrameLoop } from '../../render/frameCore.js';
import { currentDeviceTier, trackBudget, type TrackBudget } from './terrainFollow.js';

export const PLAN_LAYER_ID = 'flight-plan-curtain';
/** the live curtain's layer id — the plan draws just beneath it. */
const LIVE_LAYER_ID = 'flight-track-3d';
/** our own DEM is read only this close to the plane (see header). */
export const PLAN_DEM_RADIUS_M = 90_000;
/** airport field elevation stands in for unknown ground this close to an
 *  airport (published data, not a guess). */
export const PLAN_AIRPORT_RADIUS_M = 20_000;
/** bounded DEM fill-in rebuilds (the live track's elevRetry precedent). */
export const PLAN_DEM_RETRIES = 3;
export const PLAN_DEM_RETRY_MS = 2500;
/** no-signal card, first live fix: the ordinary plan is asked for at most this often */
export const PLAN_LIVE_SWITCH_MIN_MS = 1500;
/** how often the frame loop asks whether the plane has landed */
export const PLAN_LANDED_CHECK_MS = 500;

// ── the card-row store ──────────────────────────────────────────────────────

export type PlanRouteStatus = 'idle' | 'loading' | 'ok' | 'none' | 'error';

export interface PlanRouteState {
  status: PlanRouteStatus;
  plan: FlightPlan | null;
  /** client epoch ms the current plan was received (age math). */
  receivedAtMs: number;
  /** the latest refresh failed while an older plan stays drawn (Law V). */
  refreshFailed: boolean;
  /** the plane is on the ground at the plan's destination: nothing ahead is drawn */
  landed: boolean;
}

export interface PlanRouteStore {
  get(): PlanRouteState;
  set(patch: Partial<PlanRouteState>): void;
  reset(): void;
  subscribe(fn: () => void): () => void;
}

const INITIAL: PlanRouteState = { status: 'idle', plan: null, receivedAtMs: 0, refreshFailed: false, landed: false };

export function createPlanRouteStore(): PlanRouteStore {
  let s: PlanRouteState = INITIAL;
  const ls = new Set<() => void>();
  const emit = () => ls.forEach((f) => { try { f(); } catch (e) { reportPlanError('store-listener', e); } });
  return {
    get: () => s,
    set(patch) { s = { ...s, ...patch }; emit(); },
    reset() { if (s !== INITIAL) { s = INITIAL; emit(); } },
    subscribe(fn) { ls.add(fn); return () => { ls.delete(fn); }; },
  };
}

// ── datum (pure given its readers) ──────────────────────────────────────────

export interface PlanDatumReaders {
  terrainOn: boolean;
  /** terrain exaggeration (1 when off). */
  exag: number;
  /** rendered-mesh ground in the display datum, 0 = not loaded (no fetch). */
  meshGround: (lon: number, lat: number) => number;
  /** our own DEM, meters MSL, null = not resident/pending (MAY fetch). */
  demGround: (lon: number, lat: number) => number | null;
}

export interface PlanDatum {
  altDisp: Float32Array;
  groundZ: Float32Array;
  drapeBelowM: number;
  /** DEM reads near the plane that are still in flight (retry trigger). */
  pending: number;
  /** terrain ON: vertices whose RENDERED mesh had no tile yet (0) — the
   *  ground there is the along-route interpolation until the mesh loads;
   *  the controller re-reads them from the frame loop (bounded). */
  meshMissing: number;
}

/**
 * Display-datum altitude + ground for every dense plan vertex — the live
 * curtain's rule (terrain ON: MSL clamped above the displayed ground, base
 * rides the mesh; terrain OFF: height above the flat plane).
 *
 * Ground is KNOWN from our own DEM within PLAN_DEM_RADIUS_M of the plane
 * (exactly the live curtain's reader there, so the seam cannot step) and
 * from the published field elevation near the two airports. Between known
 * stretches it is INTERPOLATED along the route (held flat past the last
 * known value): the ground itself is never drawn with terrain off, it only
 * converts the curtain top to the flat-plane datum — a hard switch from
 * "DEM-corrected" to "uncorrected" at the radius edge would put a
 * kilometre-high step in the curtain over high terrain. With terrain on the
 * rendered mesh wins wherever it is loaded (resolveGroundDisplayZ).
 */
export function computePlanDatum(
  dense: DensePlan,
  r: PlanDatumReaders,
  plane: { lon: number; lat: number } | null,
  airports: { lat: number; lon: number; elevM: number | null }[] = [],
): PlanDatum {
  const n = dense.n;
  const altDisp = new Float32Array(n);
  const groundZ = new Float32Array(n);
  let pending = 0;
  const exag = r.terrainOn && r.exag > 0 ? r.exag : 1;
  // pass 1: known ground (REAL meters MSL), NaN = unknown
  const known = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    const lon = dense.lon[i], lat = dense.lat[i];
    let g: number | null = null;
    if (plane && distMeters(plane.lat, plane.lon, lat, lon) <= PLAN_DEM_RADIUS_M) {
      g = r.demGround(lon, lat);
      if (g == null) pending++;
    }
    if (g == null) {
      for (const a of airports) {
        if (a.elevM != null && distMeters(a.lat, a.lon, lat, lon) <= PLAN_AIRPORT_RADIUS_M) { g = a.elevM; break; }
      }
    }
    if (g != null && Number.isFinite(g)) known[i] = g;
  }
  // pass 2: fill unknown ground along the route (continuous — no steps)
  const est = fillAlongRoute(known, dense.alongM);
  let meshMissing = 0;
  for (let i = 0; i < n; i++) {
    const alt = dense.altM[i];
    const gEst = est[i];
    if (r.terrainOn) {
      const mesh = r.meshGround(dense.lon[i], dense.lat[i]);
      if (!mesh) meshMissing++;
      const g = resolveGroundDisplayZ(mesh, gEst, exag).g;
      groundZ[i] = g;
      altDisp[i] = Number.isNaN(alt) ? NaN : overStretchedGround(alt, g, exag);
    } else {
      groundZ[i] = 0;
      altDisp[i] = Number.isNaN(alt) ? NaN : Math.max(0, alt - gEst);
    }
  }
  return {
    altDisp, groundZ, pending, meshMissing,
    drapeBelowM: r.terrainOn ? CURTAIN_BELOW_TERRAIN_M * exag : 0,
  };
}

/**
 * Pure: should the frame loop re-read the rendered terrain mesh for the plan
 * now? Only with terrain on, only while some vertices still had no mesh
 * tile, at most every `everyMs` and `maxTimes` per plan/datum (tiles that
 * never load — off-screen, far side — must not cost a rebuild forever).
 */
export function shouldMeshRefresh(o: {
  terrainOn: boolean; meshMissing: number; lastMs: number; nowMs: number;
  done: number; everyMs: number; maxTimes: number;
}): boolean {
  if (!o.terrainOn || o.meshMissing <= 0 || o.done >= o.maxTimes) return false;
  return o.nowMs - o.lastMs >= o.everyMs;
}

/** Pure: NaN gaps in `v` filled by linear interpolation over `along`
 *  between the nearest known neighbours, held flat beyond the first/last
 *  known value; all-unknown → 0 (sea level, the flat map's own datum). */
export function fillAlongRoute(v: Float64Array, along: Float64Array): Float64Array {
  const n = v.length;
  const out = new Float64Array(n);
  let prev = -1;
  for (let i = 0; i < n; i++) {
    if (!Number.isNaN(v[i])) { out[i] = v[i]; prev = i; continue; }
    let next = i + 1;
    while (next < n && Number.isNaN(v[next])) next++;
    if (prev < 0 && next >= n) { for (let k = i; k < n; k++) out[k] = 0; break; }
    for (let k = i; k < next && k < n; k++) {
      if (prev < 0) out[k] = v[next];
      else if (next >= n) out[k] = v[prev];
      else {
        const span = along[next] - along[prev];
        const u = span > 0 ? (along[k] - along[prev]) / span : 0;
        out[k] = v[prev] + (v[next] - v[prev]) * u;
      }
    }
    i = next - 1;
  }
  return out;
}

// ── the controller ──────────────────────────────────────────────────────────

/** The subset of maplibre-gl's Map the controller uses. */
export interface PlanMapLike {
  getLayer(id: string): unknown;
  addLayer(layer: unknown, beforeId?: string): unknown;
  removeLayer(id: string): unknown;
  getTerrain?(): { exaggeration?: number } | null | undefined;
  queryTerrainElevation?(lngLat: [number, number]): number | null | undefined;
  getContainer?(): { appendChild(el: unknown): unknown };
  triggerRepaint?(): void;
}

export interface PlanLive {
  lon: number;
  lat: number;
  altM: number | null;
  trkDeg: number | null;
  callsign: string | null;
  /** the fix says the plane is on the ground */
  onGround?: boolean;
}

export interface PlanRouteDeps {
  map: PlanMapLike;
  /** null = the aircraft's address is not known (a flight number nobody hears);
   *  only its filed route can then be asked for */
  hex: string | null;
  /** the tail or flight number a card with NO live signal was opened for. While
   *  getLive() is null its FILED route is asked for and drawn whole; the first
   *  live fix switches back to the ordinary plan at once. */
  getFiledIdent?: () => string | null;
  /** once per start, when a filed route is first drawn (the page frames it) */
  onFiledRoute?: (plan: FlightPlan) => void;
  store: PlanRouteStore;
  /** the plane's latest real fix (query params + DEM radius centre). */
  getLive: () => PlanLive | null;
  /** the selected plane's last known REAL callsign when there is no live
   *  fix (it left the viewport feed, or the card opened from the watch
   *  list) — getLive()'s own callsign wins when present. */
  getCallsign?: () => string | null;
  /** where the live curtain currently ends (the seam). */
  getSeam: () => PlanSeam | null;
  fetchImpl?: typeof fetch;
  loop?: FrameLoop | null;
  /** document for the label + hidden-tab gate; null = no label (tests). */
  doc?: Document | null;
  /** context-restore registry (datamap's customLayerRegistryRef). */
  registry?: Map<string, unknown> | null;
  demGround?: (lon: number, lat: number) => number | null;
  /** device budget (default: the classified tier's terrainFollow budget) */
  budget?: TrackBudget;
  now?: () => number;
  setInterval?: (fn: () => void, ms: number) => unknown;
  clearInterval?: (h: unknown) => void;
  setTimeout?: (fn: () => void, ms: number) => unknown;
  clearTimeout?: (h: unknown) => void;
}

export interface PlanRouteHandle {
  layer: PlanCurtainLayer;
  /** force a fetch now (tests / manual). */
  refetch(reason?: string): void;
  /** the destination label's ETA line (Part 16; null hides it) */
  setEtaText(text: string | null): void;
  stop(): void;
  isStopped(): boolean;
}

/** Build the destination label element (inline theme tokens — no new CSS
 *  file, no hardcoded palette hex). pointer-events none: it annotates the
 *  map, it never covers a control. */
export function createPlanLabelEl(doc: Document): HTMLElement {
  const el = doc.createElement('div');
  el.setAttribute('data-vt-plan-dest', '');
  el.setAttribute('aria-hidden', 'true');
  el.style.cssText = 'position:absolute;left:0;top:0;width:0;height:0;pointer-events:none;'
    + 'z-index:2;display:none;will-change:transform;';
  const pin = doc.createElement('span');
  pin.style.cssText = 'position:absolute;left:-5px;top:-5px;width:8px;height:8px;transform:rotate(45deg);'
    + 'border:1.5px solid var(--text-secondary);background:var(--bg-primary);box-sizing:border-box;';
  const chip = doc.createElement('span');
  chip.setAttribute('data-vt-plan-dest-text', '');
  // the in-scene flight tag's handoff tokens (--flight-panel/-border/-ink)
  chip.style.cssText = 'position:absolute;left:0;bottom:9px;transform:translateX(-50%);white-space:nowrap;'
    + 'font:600 10.5px/1.35 var(--font-mono);letter-spacing:.04em;color:var(--flight-ink);'
    + 'background:var(--flight-panel);border:1px solid var(--flight-panel-border);border-radius:6px;'
    + 'padding:2px 7px;';
  // ETA line under the chip (Part 16, 2026-12-15) — written by the card's
  // 1 Hz ETA tick through handle.setEtaText, empty = hidden
  const eta = doc.createElement('span');
  eta.setAttribute('data-vt-plan-dest-eta', '');
  eta.style.cssText = 'position:absolute;left:0;top:7px;transform:translateX(-50%);white-space:nowrap;'
    + 'font:500 10px/1.3 var(--font-mono);color:var(--flight-ink);'
    + 'background:var(--flight-panel);border:1px solid var(--flight-panel-border);border-radius:6px;'
    + 'padding:1px 6px;display:none;';
  el.appendChild(pin);
  el.appendChild(chip);
  el.appendChild(eta);
  return el;
}

/** One pooled waypoint label: a tiny tick at the fix vertex + the fix name
 *  (DESIGN.md tokens, no palette hex). pointer-events none: it annotates the
 *  map, it never covers a control. */
export function createPlanFixLabelEl(doc: Document): { el: HTMLElement; slot: PlanFixSlot } {
  const el = doc.createElement('div');
  el.setAttribute('data-vt-plan-fix', '');
  el.setAttribute('aria-hidden', 'true');
  el.style.cssText = 'position:absolute;left:0;top:0;width:0;height:0;pointer-events:none;'
    + 'z-index:2;display:none;will-change:transform;';
  const tick = doc.createElement('span');
  tick.style.cssText = 'position:absolute;left:-1px;top:-3px;width:2px;height:6px;border-radius:1px;'
    + 'background:var(--text-secondary);';
  const text = doc.createElement('span');
  text.setAttribute('data-vt-plan-fix-text', '');
  text.style.cssText = 'position:absolute;left:4px;bottom:3px;white-space:nowrap;'
    + 'font:500 9.5px/1.2 var(--font-mono);letter-spacing:.05em;color:var(--text-secondary);'
    + 'text-shadow:0 0 3px var(--bg-primary),0 0 1px var(--bg-primary);';
  el.appendChild(tick);
  el.appendChild(text);
  return { el, slot: { el, text } };
}

/** Pure: the plan's labelable named fixes (flightPlan.labelableFixIndices)
 *  mapped onto the DENSE vertices that carry them, route order. */
export function planFixesOnDense(points: readonly PlanPoint[], dense: DensePlan): PlanFix[] {
  const want = new Set(labelableFixIndices(points));
  const out: PlanFix[] = [];
  if (!want.size) return out;
  for (let k = 0; k < dense.n; k++) {
    const i = dense.src[k];
    if (i >= 0 && want.has(i)) out.push({ k, name: points[i].name as string });
  }
  return out;
}

export function startPlanRoute(deps: PlanRouteDeps): PlanRouteHandle {
  const { map, hex, store } = deps;
  const now = deps.now ?? (() => Date.now());
  const setIv = deps.setInterval ?? ((fn: () => void, ms: number) => setInterval(fn, ms));
  const clearIv = deps.clearInterval ?? ((h: unknown) => clearInterval(h as ReturnType<typeof setInterval>));
  const setTo = deps.setTimeout ?? ((fn: () => void, ms: number) => setTimeout(fn, ms));
  const clearTo = deps.clearTimeout ?? ((h: unknown) => clearTimeout(h as ReturnType<typeof setTimeout>));
  const demGround = deps.demGround ?? (() => null);
  const doc = deps.doc ?? null;

  const layer = new PlanCurtainLayer({ id: PLAN_LAYER_ID, loop: deps.loop ?? undefined });
  let stopped = false;
  let plan: FlightPlan | null = null;
  let geomKey = '';
  let datumKey = '';
  let inFlight: AbortController | null = null;
  let lastFetchStart = -Infinity;
  /** the callsign the last request carried (undefined = none sent yet) */
  let lastQueriedCallsign: string | null | undefined = undefined;
  const currentCallsign = (): string | null => {
    let cs: string | null = null;
    try { cs = normCallsign(deps.getLive()?.callsign) ?? normCallsign(deps.getCallsign?.()); } catch (e) { reportPlanError('callsign-read', e); }
    return cs;
  };
  let demRetries = 0;
  let demTimer: unknown = null;
  // rendered-mesh refinement (terrain ON): vertices still off-mesh at the
  // last build, when it was last re-read, and how often (bounded)
  let meshMissing = 0;
  let meshLastMs = 0;
  let meshDone = 0;
  const budget = deps.budget ?? trackBudget(currentDeviceTier());

  const labelEl = doc ? createPlanLabelEl(doc) : null;
  if (labelEl) {
    try { map.getContainer?.().appendChild(labelEl); } catch (e) { reportPlanError('label-mount', e); }
  }
  // waypoint label pool (Law IV: a fixed PLAN_FIX_LABEL_MAX elements, reused)
  const fixEls: HTMLElement[] = [];
  const fixSlots: PlanFixSlot[] = [];
  if (doc) {
    for (let i = 0; i < PLAN_FIX_LABEL_MAX; i++) {
      const { el, slot } = createPlanFixLabelEl(doc);
      try { map.getContainer?.().appendChild(el); } catch (e) { reportPlanError('fix-label-mount', e); break; }
      fixEls.push(el);
      fixSlots.push(slot);
    }
  }

  const readDatumKey = (): string => {
    try {
      const t = map.getTerrain?.();
      return t ? `on|${t.exaggeration ?? 1}` : 'off';
    } catch (e) { reportPlanError('terrain-read', e); return 'off'; }
  };

  const ensureLayer = () => {
    try {
      if (!map.getLayer(PLAN_LAYER_ID)) {
        map.addLayer(layer, map.getLayer(LIVE_LAYER_ID) ? LIVE_LAYER_ID : undefined);
      }
    } catch (e) {
      reportPlanError('add-layer', e); // style mid-load — the next rebuild retries
    }
    deps.registry?.set(PLAN_LAYER_ID, layer);
  };

  // the display arrays of the geometry currently installed (DEM-refinement
  // rebuilds that change nothing must not touch the GPU)
  let shownAlt: Float32Array | null = null;
  let shownGround: Float32Array | null = null;
  const sameArrays = (a: Float32Array | null, b: Float32Array): boolean => {
    if (!a || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i];
      if (Number.isNaN(x) !== Number.isNaN(y)) return false;
      if (!Number.isNaN(x) && Math.abs(x - y) > 0.5) return false;
    }
    return true;
  };

  let landing = LANDED_START;
  let landedCheckMs = -Infinity;
  /** true = the answer changed. A landed plane has no route ahead (lib/air/planLanded). */
  const checkLanded = (): boolean => {
    landedCheckMs = now();
    const live = deps.getLive();
    const before = landing.landed;
    landing = nextLanded(landing, plan, live ? { lat: live.lat, lon: live.lon, onGround: live.onGround === true } : null, now());
    if (store.get().landed !== landing.landed) store.set({ landed: landing.landed });
    return landing.landed !== before;
  };

  /** reason: 'plan' (a new plan — crossfade), 'datum' (terrain toggled /
   *  exaggeration — crossfade), 'dem' (late DEM tiles for the same plan —
   *  swap in place, or nothing at all when the numbers did not move). */
  const rebuild = (reason: 'plan' | 'datum' | 'dem' = 'plan') => {
    if (stopped) return;
    if (demTimer != null) { clearTo(demTimer); demTimer = null; }
    datumKey = readDatumKey();
    checkLanded();
    if (!planDrawable(plan) || landing.landed) {
      layer.setPlan(null);
      layer.setOriginal(null);
      layer.setLabel(null);
      layer.setFixLabels(null);
      shownAlt = shownGround = null;
      return;
    }
    const p = plan;
    const t = (() => { try { return map.getTerrain?.() ?? null; } catch (e) { reportPlanError('terrain-read', e); return null; } })();
    const readers: PlanDatumReaders = {
      terrainOn: !!t,
      exag: t?.exaggeration ?? 1,
      meshGround: (lon, lat) => {
        try { return map.queryTerrainElevation?.([lon, lat]) ?? 0; } catch (e) { reportPlanError('mesh-query', e); return 0; }
      },
      demGround,
    };
    const live = deps.getLive();
    // DEM-radius centre: the live fix, else the live curtain's drawn end
    let plane: { lon: number; lat: number } | null = live ? { lon: live.lon, lat: live.lat } : null;
    if (!plane) {
      const sm = deps.getSeam();
      if (sm && Number.isFinite(sm.mercX) && Number.isFinite(sm.mercY)) {
        const ll = mercatorToLonLat(sm.mercX, sm.mercY);
        plane = { lon: ll.lonDeg, lat: ll.latDeg };
      }
    }
    const airports = [p.origin, p.destination].filter((a): a is NonNullable<typeof a> => !!a);
    // device-aware density (terrainFollow.trackBudget, ≤ PLAN_MAX_POINTS)
    const dense = densifyPlan(p.points, budget.planMaxPoints, budget.planMinSpacingM);
    const d = computePlanDatum(dense, readers, plane, airports);
    meshMissing = d.meshMissing;
    meshLastMs = now();
    // the seam/vectoring connector follows the rendered ground too
    layer.setSeamTerrain(t ? {
      groundAt: (mx, my) => {
        const ll = mercatorToLonLat(mx, my);
        let mesh = 0;
        try { mesh = map.queryTerrainElevation?.([ll.lonDeg, ll.latDeg]) ?? 0; } catch (e) { reportPlanError('mesh-query', e); }
        const dem = demGround(ll.lonDeg, ll.latDeg);
        if (!mesh && dem == null) return null;
        return resolveGroundDisplayZ(mesh, dem ?? 0, readers.exag > 0 ? readers.exag : 1).g;
      },
      stepM: budget.groundStepM,
      maxSubdiv: budget.seamMaxSubdiv,
    } : null);
    ensureLayer();
    layer.setVectoringAllowed(planVectoringAllowed(p));
    layer.setWholeRoute(!!p.filed);
    const unchanged = reason === 'dem' && sameArrays(shownAlt, d.altDisp) && sameArrays(shownGround, d.groundZ);
    if (!unchanged) {
      layer.setPlan(
        buildPlanGeometry({ dense, altDisp: d.altDisp, groundZ: d.groundZ, drapeBelowM: d.drapeBelowM }),
        { crossfade: reason !== 'dem' },
      );
      shownAlt = d.altDisp;
      shownGround = d.groundZ;
    }
    let pending = d.pending;
    if (p.originalPoints) {
      const od = densifyPlan(p.originalPoints, budget.planMaxPoints, budget.planMinSpacingM);
      const odat = computePlanDatum(od, readers, plane, airports);
      pending += odat.pending;
      layer.setOriginal(buildOriginalLineVertices(od, odat.altDisp, odat.groundZ));
    } else {
      layer.setOriginal(null);
    }
    const text = planDestLabel(p);
    if (labelEl) labelEl.setAttribute('data-vt-plan-notlive', p.filed ? 'true' : 'false');
    if (labelEl && text && dense.n >= 2) {
      const chip = labelEl.querySelector('[data-vt-plan-dest-text]');
      if (chip) chip.textContent = text;
      const last = dense.n - 1;
      const m = lonLatToMercator(dense.lon[last], dense.lat[last]);
      layer.setLabel({ el: labelEl, mercX: m.x, mercY: m.y, z: d.groundZ[last] });
    } else {
      layer.setLabel(null);
    }
    const fixes = fixSlots.length ? planFixesOnDense(p.points, dense) : [];
    layer.setFixLabels(fixes.length ? { fixes, slots: fixSlots } : null);
    // DEM tiles near the plane still in flight → bounded refinement
    if (pending > 0 && demRetries < PLAN_DEM_RETRIES) {
      demRetries++;
      demTimer = setTo(() => { demTimer = null; rebuild('dem'); }, PLAN_DEM_RETRY_MS);
    }
  };

  let filedShown = false;
  /** the last request was for the filed route of an aircraft with no signal */
  let askedFiled = false;
  /** the identifier to ask the filed route for, null while a live fix exists */
  const filedIdentNow = (): string | null => {
    try { return deps.getLive() ? null : normCallsign(deps.getFiledIdent?.()); } catch (e) { reportPlanError('filed-ident', e); return null; }
  };
  const apply = (next: FlightPlan) => {
    plan = next;
    store.set({
      status: planDrawable(next) ? 'ok' : 'none',
      plan: next,
      receivedAtMs: now(),
      refreshFailed: false,
    });
    const k = planGeometryKey(next);
    if (k === geomKey) return; // unchanged plan: no rebuild, no crossfade
    geomKey = k;
    demRetries = 0;
    meshDone = 0;
    rebuild('plan');
    if (next.filed && planDrawable(next) && !filedShown) {
      filedShown = true;
      try { deps.onFiledRoute?.(next); } catch (e) { reportPlanError('filed-shown', e); }
    }
  };

  const doFetch = (_reason: string) => {
    if (stopped) return;
    const ident = filedIdentNow();
    if (!hex && !ident) return; // nothing to ask about
    const askedBefore = askedFiled;
    askedFiled = !!ident;
    inFlight?.abort();
    const ac = new AbortController();
    inFlight = ac;
    lastFetchStart = now();
    if (!plan) store.set({ status: 'loading' });
    const live = deps.getLive();
    const cs = currentCallsign();
    lastQueriedCallsign = cs;
    const q: PlanQuery = live
      ? { callsign: cs, lat: live.lat, lon: live.lon, altM: live.altM, trkDeg: live.trkDeg }
      : { callsign: cs };
    (ident || !hex
      ? fetchFiledRoute(ident as string, hex, ac.signal, deps.fetchImpl)
      : fetchFlightPlan(hex, q, ac.signal, deps.fetchImpl)).then(
      (p) => {
        if (stopped || ac.signal.aborted) return;
        inFlight = null;
        // a plane that WAS live and went quiet with nothing on file: the plan
        // it was flying stays drawn (never replaced by nothing)
        if (ident && !planDrawable(p) && plan && !plan.filed && planDrawable(plan)) { store.set({ refreshFailed: false }); return; }
        apply(p);
      },
      (err: unknown) => {
        if (stopped || ac.signal.aborted) return;
        inFlight = null;
        askedFiled = askedBefore; // a failed switch to the live plan is tried again
        reportPlanError('fetch', err); // counted + logged once, never silent
        // Law V: a failed refresh keeps the last plan drawn and says so
        if (plan) store.set({ refreshFailed: true });
        else store.set({ status: 'error' });
      },
    );
  };

  layer.setSeamSource(deps.getSeam);
  // the forward-join heading gate reads the plane's live track
  layer.setTrackSource(() => deps.getLive()?.trkDeg ?? null);
  layer.setOnFrame(() => {
    if (stopped) return;
    // a callsign the last request lacked is now known while the card shows
    // NONE / error → ask again right away (rate-limited), not in 60 s
    if (shouldCallsignRefetch({
      status: store.get().status, queried: lastQueriedCallsign, current: currentCallsign(),
      lastFetchStartMs: lastFetchStart, nowMs: now(), inFlight: inFlight != null,
    })) doFetch('callsign');
    if (!plan) return;
    // touched down at its destination, or flying again
    if (now() - landedCheckMs >= PLAN_LANDED_CHECK_MS && checkLanded()) { demRetries = 0; meshDone = 0; rebuild('plan'); }
    // the aircraft is heard again: the plan from its real position, at once
    if (hex && !inFlight && askedFiled && !filedIdentNow() && now() - lastFetchStart >= PLAN_LIVE_SWITCH_MIN_MS) { doFetch('live'); return; }
    // terrain toggled / exaggeration moved: re-datum the SAME plan (the live
    // curtain's repaintTrail3d counterpart), detected in the frame loop
    if (readDatumKey() !== datumKey) { demRetries = 0; meshDone = 0; rebuild('datum'); }
    // terrain ON, mesh tiles still loading along the plan: re-read them
    // (frame loop, bounded) — an unchanged result never touches the GPU
    else if (shouldMeshRefresh({
      terrainOn: datumKey !== 'off', meshMissing, lastMs: meshLastMs, nowMs: now(),
      done: meshDone, everyMs: budget.meshRefreshMs, maxTimes: budget.meshRefreshMax,
    })) { meshDone++; rebuild('dem'); }
    // >10 nm off the DRAWN plan → re-fetch now (rate-limited; evaluated
    // every frame so a plane frozen at the glide cap still triggers it)
    const loc: PlanLocation | null = layer.getLocation();
    if (loc && shouldDeviationRefetch(loc.crossTrackM, lastFetchStart, now(), inFlight != null)) doFetch('deviation');
  });

  const iv = setIv(() => {
    if (doc && (doc as { hidden?: boolean }).hidden) return; // backgrounded: no polling
    doFetch('periodic');
  }, PLAN_REFRESH_MS);
  // first fetch on the next task: the page's other selection effects (which
  // seed the live fix the query carries) run in the same commit, after ours
  let kick: unknown = setTo(() => { kick = null; doFetch('select'); }, 0);

  return {
    layer,
    refetch: (reason = 'manual') => {
      // 'signal': only when the first request is out and it asked the other question
      if (reason === 'signal' && (kick != null || askedFiled === !!filedIdentNow())) return;
      doFetch(reason);
    },
    setEtaText(text) {
      const e = labelEl?.querySelector('[data-vt-plan-dest-eta]') as HTMLElement | null | undefined;
      if (!e) return;
      e.textContent = text ?? '';
      e.style.display = text ? 'block' : 'none';
    },
    isStopped: () => stopped,
    stop() {
      if (stopped) return;
      stopped = true;
      inFlight?.abort();
      inFlight = null;
      clearIv(iv);
      if (kick != null) { clearTo(kick); kick = null; }
      if (demTimer != null) { clearTo(demTimer); demTimer = null; }
      deps.registry?.delete(PLAN_LAYER_ID);
      try { if (map.getLayer(PLAN_LAYER_ID)) map.removeLayer(PLAN_LAYER_ID); } catch (e) { reportPlanError('remove-layer', e); }
      layer.dispose();
      try { labelEl?.remove(); } catch (e) { reportPlanError('label-remove', e); }
      for (const el of fixEls) { try { el.remove(); } catch (e) { reportPlanError('fix-label-remove', e); } }
      fixEls.length = 0;
      fixSlots.length = 0;
      store.reset();
    },
  };
}
