// The dashed gray curtain from the departure airport to the first recorded fix
// of the selected flight (wholeFlight.leadInPoints says when there is one).
// A second PlanCurtainLayer: the filed route ahead of the plane and the part
// nobody recorded behind it are the same kind of thing and look the same.
import { planGeometryKey } from "./flightPlan";
import { buildPlanGeometry, densifyPlan, PlanCurtainLayer, reportPlanError, type PlanSeam } from "./planCurtainLayer";
import { computePlanDatum, type PlanMapLike, type PlanRouteStore } from "./planRouteController";
import { currentDeviceTier, trackBudget } from "./terrainFollow";
import type { TrackSample } from "./trackModel";
import { leadInPoints } from "./wholeFlight";
import { lonLatToMercator } from "../orbital/satBuffer";
import type { FrameLoop } from "../../render/frameCore";

export const LEAD_IN_LAYER_ID = "flight-lead-in";
const LIVE_LAYER_ID = "flight-track-3d";

export interface LeadInDeps {
  map: PlanMapLike;
  store: PlanRouteStore;
  /** the drawn track of the selected plane; null = draw nothing (a replayed
   *  trip, the flown track switched off, no track) */
  getTrack: () => readonly TrackSample[] | null;
  registry?: Map<string, unknown> | null;
  /** tests only; the page uses frameCore's one loop */
  loop?: FrameLoop | null;
  demGround?: (lon: number, lat: number) => number | null;
}

export interface LeadInHandle { layer: PlanCurtainLayer; update(): void; stop(): void }

export function startLeadIn(deps: LeadInDeps): LeadInHandle {
  const { map } = deps;
  const layer = new PlanCurtainLayer({ id: LEAD_IN_LAYER_ID, loop: deps.loop ?? undefined });
  let key = "none";
  let start: PlanSeam | null = null;
  // the layer draws from the seam onward: its seam is its own first point
  layer.setSeamSource(() => start);
  const terrain = () => { try { return map.getTerrain?.() ?? null; } catch (e) { reportPlanError("terrain-read", e); return null; } };

  const update = () => {
    const samples = deps.getTrack();
    const plan = deps.store.get().plan;
    const first = samples?.[0];
    const t = terrain();
    // a plane with no signal (plan.filed) has its whole filed route drawn already, departure included
    const k = !plan || !first || plan.filed ? "none"
      : `${planGeometryKey(plan)}|${first.lat.toFixed(4)},${first.lon.toFixed(4)},${Math.round(first.altM)}|${t ? t.exaggeration ?? 1 : "off"}`;
    if (k === key) return;
    key = k;
    const pts = k === "none" ? null : leadInPoints(plan, samples!);
    if (!pts) { start = null; layer.setPlan(null); return; }
    const budget = trackBudget(currentDeviceTier());
    const dense = densifyPlan(pts, budget.planMaxPoints, budget.planMinSpacingM);
    const d = computePlanDatum(dense, {
      terrainOn: !!t,
      exag: t?.exaggeration ?? 1,
      meshGround: (lon, lat) => { try { return map.queryTerrainElevation?.([lon, lat]) ?? 0; } catch (e) { reportPlanError("mesh-query", e); return 0; } },
      demGround: deps.demGround ?? (() => null),
    }, { lon: first!.lon, lat: first!.lat }, plan!.origin ? [plan!.origin] : []);
    try {
      if (!map.getLayer(LEAD_IN_LAYER_ID)) map.addLayer(layer, map.getLayer(LIVE_LAYER_ID) ? LIVE_LAYER_ID : undefined);
    } catch (e) { reportPlanError("add-layer", e); key = "none"; return; } // style mid-load: the next update retries
    deps.registry?.set(LEAD_IN_LAYER_ID, layer);
    const m = lonLatToMercator(dense.lon[0], dense.lat[0]);
    start = { mercX: m.x, mercY: m.y, altM: d.altDisp[0], groundZ: d.groundZ[0] };
    layer.setPlan(buildPlanGeometry({ dense, altDisp: d.altDisp, groundZ: d.groundZ, drapeBelowM: d.drapeBelowM }), { crossfade: true });
  };
  const off = deps.store.subscribe(update);
  update();
  return {
    layer, update,
    stop() {
      off();
      deps.registry?.delete(LEAD_IN_LAYER_ID);
      try { if (map.getLayer(LEAD_IN_LAYER_ID)) map.removeLayer(LEAD_IN_LAYER_ID); } catch (e) { reportPlanError("remove-layer", e); }
      layer.dispose();
    },
  };
}
