// filedRoute.ts — GET /api/data/aircraft/filed/:ident[?hex=ab12cd]
// (owner, Dec 2026: "when a searched aircraft has no ADS-B signal, look up
// whether a flight plan is filed and show its route/ETA instead").
//
// The route the map draws for an aircraft with NO live position: the plan on
// file with the FAA for a tail number or flight number, from its departure to
// its destination, with the filed times. It is the plan route's answer
// (server/flightPlans.ts FlightPlanResponse) with three differences:
//   1. FILED ONLY. No route-database or last-flight prediction: for a parked
//      aircraft those would draw a flight nobody has filed. No plan on file is
//      source NONE and nothing is drawn.
//   2. NO POSITION anywhere: the points are the whole filed route; nothing is
//      anchored on, or says, where the aircraft is. Deviation is UNKNOWN.
//   3. `filed` carries the FAA's times and where the flight stands by them.
// Which plan, and the LADD rule, are aircraftFindFiled.ts's (the Find answer
// uses the same reader, so the two always name the same flight).
//
// Cost: no upstream request, no timer; one in-memory lookup and one route parse
// (cached per plan revision by flightPlans.ts parsedFiledRoute).

import type { Express } from "express";
import { filedPhase, lookupFiledPlan, type FiledPhase, type FiledPlanStore, type LaddCheck } from "./aircraftFindFiled";
import { parseFindQuery } from "./aircraftFind";
import {
  airportRefFromIdent, capPoints, filedCandidate, type AirportRef, type FlightPlanResponse,
} from "./flightPlans";
import { LADD_WITHHELD_NOTE } from "./laddRegistry";
import { holdFor, ownerPlansFor, PLAN_HELD_NOTE, type OwnerPlans, type PlanHold } from "./filedPlanPrivacy";
import { estimateVerticalProfile, polylineLengthNm, typicalCruiseFt } from "../shared/flightPlanGeometry";

export interface FiledTimes {
  /** the flight number or tail the plan is filed under */
  callsign: string;
  /** ms epoch: the actual departure when the FAA reported it, else as filed */
  departureMs: number | null;
  /** ms epoch: the FAA's ETA, or the landing time when arrivalActual */
  arrivalMs: number | null;
  arrivalActual: boolean;
  status: string | null;
  phase: FiledPhase;
  /** when the FAA last sent anything about this plan */
  updatedMs: number;
}
export type FiledRouteResponse = FlightPlanResponse & { filed: FiledTimes | null };

export interface FiledRouteDeps {
  store: () => FiledPlanStore;
  isLadd: LaddCheck;
  /** flights held back until the FAA's own private-aircraft list is in place (filedPlanPrivacy.ts) */
  hold?: PlanHold;
  /** the signed-in owner with the switch for listed aircraft on (ownerPlaneView.ts) */
  own?: OwnerPlans | null;
  /** the loaded CIFP index for SID/STAR expansion, null when none (never blocks) */
  cifp?: () => Parameters<typeof filedCandidate>[2];
  resolveAirport?: (id: string | null) => AirportRef | null;
  now?: () => number;
}

export const FILED_NOT_LIVE = "This is the filed route, not a tracked position: no live signal from this aircraft is used. Not for navigation or flight safety.";

export function filedRoute(ident: string, hex: string | null, deps: FiledRouteDeps): FiledRouteResponse {
  const now = (deps.now ?? Date.now)();
  const none = (reason: string, ladd = false, held = false): FiledRouteResponse => ({
    hex: hex ?? "", callsign: ident, source: "NONE",
    label: ladd ? "Filed plan not shown (FAA LADD privacy program)" : held ? "Filed plan not shown yet (airline flights only for now)" : `No US flight plan on file for ${ident}`,
    origin: null, destination: null, cruiseAltFt: null, cruiseAltEstimated: true,
    points: [], originalPoints: null, deviation: { state: "UNKNOWN", crossTrackNm: null, since: null },
    events: [], fetchedAt: now, ageSec: 0, honesty: reason, pathEstimated: false, routeKind: null,
    terminalVectoring: false, filed: null, ...(ladd ? { privacy: "LADD" as const } : {}),
  });
  const p = lookupFiledPlan(deps.store(), deps.isLadd, ident, hex, now, deps.hold, deps.own);
  if (p === "ladd") return none(`No route is drawn. ${LADD_WITHHELD_NOTE}`, true);
  if (p === "held") return none(`No route is drawn. ${PLAN_HELD_NOTE}`, false, true);
  if (!p) return none(`No route is drawn: no US flight plan for ${ident} is held right now. Plans cover flights in US-controlled airspace, usually from a few hours before departure.`);
  const filed: FiledTimes = {
    callsign: p.callsign as string, departureMs: p.departureTime, arrivalMs: p.arrivalTime ?? null,
    arrivalActual: !!p.arrivalTimeActual, status: p.flightStatus, phase: filedPhase(p, now), updatedMs: p.updatedAt,
  };
  const resolve = deps.resolveAirport ?? airportRefFromIdent;
  const cand = filedCandidate(p, resolve, deps.cifp?.() ?? null);
  if (!cand) {
    // on file, but an airport we cannot place: the times are still real
    return { ...none(`${p.departure ?? "?"} to ${p.arrival ?? "?"} is on file, but its route could not be placed on the map.`),
      label: `Filed ${p.departure ?? "?"} to ${p.arrival ?? "?"} · route not placed`, filed };
  }
  const cruiseFt = cand.cruiseAltFt ?? typicalCruiseFt(polylineLengthNm(cand.points));
  return {
    hex: hex ?? "", callsign: p.callsign, source: cand.source, label: cand.label,
    origin: cand.origin, destination: cand.destination,
    cruiseAltFt: cruiseFt, cruiseAltEstimated: cand.cruiseAltEstimated,
    points: capPoints(estimateVerticalProfile(cand.points, cand.origin?.elevM ?? null, cand.destination?.elevM ?? null, cruiseFt)),
    originalPoints: null, deviation: { state: "UNKNOWN", crossTrackNm: null, since: null }, events: [],
    fetchedAt: cand.fetchedAt, ageSec: Math.max(0, Math.round((now - cand.fetchedAt) / 1000)),
    honesty: `${FILED_NOT_LIVE} ${cand.honesty}`,
    pathEstimated: cand.pathEstimated, routeKind: cand.routeKind ?? null, terminalVectoring: false,
    ...(cand.planHistory ? { planHistory: cand.planHistory } : {}),
    ...(cand.filedRoute ? { filedRoute: cand.filedRoute } : {}),
    filed,
  };
}

export function registerFiledRoute(app: Express, deps: FiledRouteDeps): void {
  app.get("/api/data/aircraft/filed/:ident", (req, res) => {
    const q = parseFindQuery(req.params.ident);
    if (!q) return res.status(400).json({ error: "a tail number or a flight number is required (2-10 characters: letters, digits, '-')" });
    const hexRaw = String(req.query.hex ?? "").toLowerCase();
    if (hexRaw && !/^[0-9a-f]{6}$/.test(hexRaw)) return res.status(400).json({ error: "hex must be a 6-digit ICAO address" });
    res.set("Cache-Control", "no-store");
    try {
      res.json(filedRoute(q.ident, hexRaw || null, { ...deps, hold: holdFor(req, deps.hold), own: ownerPlansFor(req) }));
    } catch (e: unknown) {
      console.error("[filedRoute]", e instanceof Error ? e.message : String(e));
      res.status(500).json({ error: "the filed route could not be built" });
    }
  });
}
