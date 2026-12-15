// FLIGHT ETA — time of arrival at the selected aircraft's destination (Mike,
// Map Master Prompt Part 16, 2026-12-15: "Every tracked aircraft shows an ETA
// to its destination … Use the filed or known destination when there is one;
// otherwise use the predicted destination, labeled as an estimate. Compute
// from remaining distance along the route and current ground speed, smoothed
// so it does not jump every update.").
//
// HONESTY. The destination comes from the plan the card already shows
// (lib/air/flightPlan.ts): FILED (FAA) vs PREDICTED (route database, our own
// history, great circle) is carried into the text. The ETA itself is always a
// projection — remaining distance along that route at the CURRENT broadcast
// ground speed — so it is never called "scheduled"; a predicted destination
// says "estimate" outright. No ETA on the ground or below ESTIMATE_MIN_GS_KT
// (taxi/hover speeds would project nonsense), or without a route.
//
// Pure: no DOM, no map, every time passed in.

import type { FlightPlan } from "./flightPlan";
import { ESTIMATE_MIN_GS_KT } from "../../../../shared/aircraftEstimate.js";

const R_KM = 6371.0088;
const KM_PER_NM = 1.852;
const rad = (d: number) => (d * Math.PI) / 180;

/** great-circle distance, km */
export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const dLat = rad(lat2 - lat1), dLon = rad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R_KM * Math.asin(Math.min(1, Math.sqrt(a)));
}

/**
 * Distance still to fly along a route polyline from a position: to the
 * nearest point on the route, then along the rest of it. Local planar
 * projection per segment for the nearest point (sub-km error at route
 * scales), great-circle lengths for the legs. null for an empty route.
 */
export function remainingRouteKm(route: ReadonlyArray<{ lat: number; lon: number }>, lat: number, lon: number): number | null {
  if (!route.length || !Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (route.length === 1) return haversineKm(lat, lon, route[0].lat, route[0].lon);
  let best = Infinity, bestI = 0, bestT = 0;
  for (let i = 0; i < route.length - 1; i++) {
    const a = route[i], b = route[i + 1];
    const k = Math.cos(rad((a.lat + b.lat) / 2));
    let dLonAB = b.lon - a.lon; if (dLonAB > 180) dLonAB -= 360; if (dLonAB < -180) dLonAB += 360;
    let dLonAP = lon - a.lon; if (dLonAP > 180) dLonAP -= 360; if (dLonAP < -180) dLonAP += 360;
    const bx = dLonAB * k, by = b.lat - a.lat, px = dLonAP * k, py = lat - a.lat;
    const L2 = bx * bx + by * by;
    const t = L2 > 0 ? Math.max(0, Math.min(1, (px * bx + py * by) / L2)) : 0;
    const dx = px - t * bx, dy = py - t * by;
    const d = dx * dx + dy * dy;
    if (d < best) { best = d; bestI = i; bestT = t; }
  }
  const a = route[bestI], b = route[bestI + 1];
  const qLat = a.lat + bestT * (b.lat - a.lat);
  let dl = b.lon - a.lon; if (dl > 180) dl -= 360; if (dl < -180) dl += 360;
  const qLon = a.lon + bestT * dl;
  let km = haversineKm(lat, lon, qLat, qLon) + haversineKm(qLat, qLon, b.lat, b.lon);
  for (let i = bestI + 1; i < route.length - 1; i++) km += haversineKm(route[i].lat, route[i].lon, route[i + 1].lat, route[i + 1].lon);
  return km;
}

export interface FlightEta {
  etaMs: number;
  remainingKm: number;
  /** "SIN" / "WSSS" / null */
  destCode: string | null;
  /** true = the destination is the FAA-filed one */
  filed: boolean;
  destLat: number;
  destLon: number;
}

/** ETA from the plan, the plane's current position and ground speed (knots). */
export function flightEta(
  plan: Pick<FlightPlan, "source" | "destination" | "points"> | null | undefined,
  pos: { lat: number; lon: number; gsKt: number | null | undefined; onGround?: boolean | null },
  nowMs: number,
): FlightEta | null {
  if (!plan || plan.source === "NONE" || !plan.destination) return null;
  const gs = pos.gsKt;
  if (pos.onGround || gs == null || !Number.isFinite(gs) || gs < ESTIMATE_MIN_GS_KT) return null;
  const d = plan.destination;
  const route = plan.points.length ? [...plan.points] : [];
  // the route must end at the destination (it always does on the wire; this
  // keeps an older plan without the final point honest)
  const last = route[route.length - 1];
  if (!last || haversineKm(last.lat, last.lon, d.lat, d.lon) > 1) route.push({ lat: d.lat, lon: d.lon } as (typeof route)[number]);
  const km = remainingRouteKm(route, pos.lat, pos.lon);
  if (km == null || !Number.isFinite(km)) return null;
  const hours = km / (gs * KM_PER_NM);
  return {
    etaMs: nowMs + hours * 3_600_000,
    remainingKm: km,
    destCode: d.iata ?? d.icao ?? null,
    filed: plan.source === "FILED_FAA",
    destLat: d.lat,
    destLon: d.lon,
  };
}

/** Smoothing time constant: a new raw ETA moves the shown one by 1-e^(-dt/τ). */
export const ETA_SMOOTH_TAU_MS = 30_000;
/** A raw ETA this far from the shown one is a new situation (re-plan,
 *  holding, a new destination): shown at once, not eased. */
export const ETA_SNAP_MS = 15 * 60_000;

/** Exponential smoothing of the ETA instant, so it does not jump with every
 *  ground-speed wobble; resets on a new key (another plane or destination). */
export class EtaSmoother {
  private key: string | null = null;
  private shown: number | null = null;
  private at = 0;
  update(key: string, rawEtaMs: number, nowMs: number): number {
    if (key !== this.key || this.shown == null || Math.abs(rawEtaMs - this.shown) > ETA_SNAP_MS) {
      this.key = key; this.shown = rawEtaMs; this.at = nowMs;
      return rawEtaMs;
    }
    const dt = Math.max(0, nowMs - this.at);
    this.at = nowMs;
    this.shown += (rawEtaMs - this.shown) * (1 - Math.exp(-dt / ETA_SMOOTH_TAU_MS));
    return this.shown;
  }
  reset(): void { this.key = null; this.shown = null; }
}

/** The provenance tail after the ETA: "to SIN (filed)" / "to SIN — predicted destination, estimate". */
export function etaProvenance(e: Pick<FlightEta, "destCode" | "filed">): string {
  const to = e.destCode ? `to ${e.destCode}` : "to destination";
  return e.filed ? `${to} (filed)` : `${to} — predicted destination, estimate`;
}
