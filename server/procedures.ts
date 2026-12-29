// PROCEDURES + PLATES API — "say they filed the ILS: pull up that plate and
// show it on the map with the path on the plate" (human request 2026-09-30).
//
// REALITY THE API IS BUILT AROUND (and says in every response):
//  * Approaches are ASSIGNED by ATC, not filed. A flight plan names the
//    departure procedure (DP/SID) and the arrival (STAR) — so those are
//    matched from the filed route text; approaches are only SUGGESTED, from
//    the destination's runways and the current METAR wind.
//  * The procedure PATH comes from FAA CIFP (ARINC 424) — the authoritative
//    vector. The plate image is a backdrop, overlaid on the map only when its
//    plan view georeferences (server/plateGeoref.ts); otherwise it is shown
//    in a side viewer with the reason.
//  * NOT FOR NAVIGATION — display/situational awareness only.
//
// Endpoints (registered by ONE line in routes.ts):
//   GET /api/data/procedures/runway?lat&lon&altFt&gsKt&trk&gnd&vs&hex  (runway state + ATC frequencies)
//   GET /api/data/procedures/status
//   GET /api/data/procedures/flight/:callsign?dep=&arr=
//   GET /api/data/procedures/:airport
//   GET /api/data/procedures/:airport/:procId/path?transition=
//   GET /api/data/plates/cycle/:cycle/:airport/:pdf        (the URL every response hands out)
//   GET /api/data/plates/cycle/:cycle/:airport/:pdf/georef?proc=
//   GET /api/data/plates/:airport/:pdf                      (legacy, cycle-less; short-cached)
//   GET /api/data/plates/:airport/:pdf/georef?proc=          (legacy)
//
// PLATE CACHING BY CYCLE (2026-12-06, owner report "the approach plates were
// showing an old cycle"). The directive suspected the server kept the old
// cycle's index until a restart. It does not: DtppStore.get() and
// CifpStore.get() re-check cycleAt(now) on every call and load the new cycle
// on the first request after 0901Z (a proactive rollover job is G.2b). What
// was measured: plate URLs carried NO cycle, the PDF was served with
// max-age=86400, and FAA PDF names repeat across cycles (00375CIITY.PDF exists
// in d-tpp/2611 and 2612). So after every rollover a browser kept the previous
// cycle's plate for up to a day under the same URL. Now every URL we hand out
// names its cycle; a pinned URL is immutable only while its cycle is the one
// served, and a request for any other cycle is redirected (no-store), never
// answered with another cycle's bytes.

import type { Express, Request, Response } from "express";
import {
  CifpStore, approachName, parseApproachIdent, procedureFixes, procedurePath, segmentRole, findFiledProcedures,
  type AirportData, type CifpIndex, type CifpProcedure, type AiracCycle, type ProcKind, type LL, type FiledMatch,
} from "./cifp";
import { DtppStore, PlateCache, chartsForProcedure, type DtppAirport, type DtppChart, type DtppIndex } from "./dtpp";
import { georeferencePlate, type GeorefResult } from "./plateGeoref";
import { placeDiagram, type PlacedDiagram } from "./airportDiagram";
import { getFlightPlanContext } from "./flightPlans";
import { laddRegistry } from "./laddRegistry";
import { holdFor, holdUnlistedPlan, ownerPlansFor, planHidden } from "./filedPlanPrivacy";
import { sharedCifpStore } from "./cifpShared";
import { nearestAirport } from "./airportsIndex";
import { recentTrackCached } from "./datacoreArchive";
import { airportWxWind } from "./airportWx";
import { landingFor } from "./arrivalLog";
import { isOwnerSession } from "./ownerAccess";
import { runwayEnds, classifyRunwayFix, departureRunway, runwayStateLabel, RUNWAY_HONESTY, type RunwayFix } from "./runwayDetect";
import { loadAtcData, atcContext, ATC_HONESTY } from "./atcFrequencies";
import { setDtppStatusSource } from "./freshnessTable";
import { createProcRollover } from "./procCycleRollover";
import { beat } from "./jobHeartbeat";

export const NOT_FOR_NAVIGATION = "NOT FOR NAVIGATION — FAA CIFP/d-TPP data drawn for situational awareness only.";
/** The same notice as an HTTP header value: header values must be ASCII
 *  (Node refuses the em dash), so the dash is a hyphen. Sent on every answer
 *  of the plate routes, PDF, redirect and error alike (2026-12-09). */
export const NOT_FOR_NAVIGATION_HEADER = NOT_FOR_NAVIGATION.replace(/—/g, "-");
/** The plate's d-TPP cycle on the PDF answer: ident, and its effective
 *  interval (ISO start/end) so a saved or forwarded PDF still says when it was valid. */
export function setPlateNotice(res: Response, cycle: AiracCycle | null): void {
  res.setHeader("X-Not-For-Navigation", NOT_FOR_NAVIGATION_HEADER);
  if (!cycle) return;
  res.setHeader("X-FAA-Cycle", cycle.ident);
  res.setHeader("X-FAA-Cycle-Effective", `${cycle.effective}/${cycle.expires}`);
}
export const APPROACH_HONESTY =
  "Approaches are assigned by ATC, not filed: these are SUGGESTIONS from the destination's runways and the latest METAR wind — the aircraft may fly any of them, or a visual.";

// ── pure helpers (exported for tests) ───────────────────────────────────────

export const normAirport = (raw: string): string | null => {
  const s = String(raw || "").trim().toUpperCase();
  return /^[A-Z0-9]{3,4}$/.test(s) ? s : null;
};

/** CIFP is keyed by ICAO; accept "AUS" for a US airport too. */
export function cifpAirport(idx: CifpIndex, id: string): AirportData | null {
  return idx.airport(id) ?? (id.length === 3 ? idx.airport(`K${id}`) : null);
}
export function dtppAirport(d: DtppIndex | null, ap: AirportData | null, id: string): DtppAirport | null {
  if (!d) return null;
  return d.airports.get(id) ?? (ap ? d.airports.get(ap.icao) ?? d.airports.get(ap.icao.replace(/^K/, "")) : null) ?? null;
}

export interface ChartRef { name: string; code: string; pdf: string; url: string; amdt: string | null; amdtDate: string | null }

/** The plate URL handed to clients: pinned to the d-TPP cycle it was listed in
 *  (null cycle = the legacy cycle-less form, short-cached). */
export function plateUrl(icao: string, pdf: string, cycle: string | null): string {
  return cycle ? `/api/data/plates/cycle/${cycle}/${icao}/${pdf}` : `/api/data/plates/${icao}/${pdf}`;
}
export const PLATE_IMMUTABLE = "public, max-age=31536000, immutable";
export const PLATE_UNPINNED_MAX_AGE_S = 300;
/** A plate's Cache-Control: immutable only when the URL pins the cycle being served. */
export function plateCacheControl(requestedCycle: string | null, servingCycle: string): string {
  return requestedCycle !== null && requestedCycle === servingCycle ? PLATE_IMMUTABLE : `public, max-age=${PLATE_UNPINNED_MAX_AGE_S}`;
}
/** JSON that names a cycle (procedures, path, georef) is never cached past that cycle's expiry. */
export function cycleBoundedCacheControl(expiresIso: string, nowMs: number, capS = 3600): string {
  const left = Math.floor((Date.parse(expiresIso) - nowMs) / 1000);
  return `public, max-age=${Math.max(0, Math.min(capS, Number.isFinite(left) ? left : 0))}`;
}

const chartRef = (icao: string, c: DtppChart, cycle: string | null): ChartRef => ({
  name: c.name, code: c.code, pdf: c.pdf, url: plateUrl(icao, c.pdf, cycle), amdt: c.amdt, amdtDate: c.amdtDate,
});

export interface ProcSummary {
  id: string; kind: ProcKind; name: string;
  runway: string | null; typeName: string | null;
  transitions: Array<{ id: string; role: string }>;
  runways: string[];
  charts: ChartRef[];
}

export function summarize(ap: AirportData, p: CifpProcedure, dap: DtppAirport | null, navaidName: (id: string) => string | null,
  dtppCycle: string | null = null): ProcSummary {
  const a = p.kind === "IAP" ? parseApproachIdent(p.id) : null;
  const charts = dap ? chartsForProcedure(p.kind, p.id, dap.charts, navaidName).map((c) => chartRef(ap.icao, c, dtppCycle)) : [];
  const trs = p.transitions.map((t) => ({ id: t.id, role: segmentRole(p.kind, t.routeType) }));
  const runways = trs.filter((t) => t.role === "runway transition" && /^RW/.test(t.id)).map((t) => t.id.slice(2));
  return {
    id: p.id, kind: p.kind,
    // approaches keep the CIFP-coded name (ILS and LOC are separate coded
    // procedures that share one "ILS OR LOC" chart); routes take the chart's
    name: p.kind === "IAP" ? approachName(p.id) : (charts[0]?.name.replace(/,\s*CONT\.\s*\d+/, "") ?? p.id),
    runway: a?.runway ?? null, typeName: a?.typeName ?? null,
    transitions: trs.filter((t) => t.id),
    runways,
    charts,
  };
}

// FiledMatch / findFiledProcedures live in cifp.ts (2026-10-14): the route
// parser's SID/STAR expansion (server/navAirways.ts via flightPlans) uses the
// same matcher, so there is one rule for "which procedure was filed".
export { findFiledProcedures, matchProcedure, type FiledMatch } from "./cifp";

export interface Wind { dirDeg: number | null; speedKt: number; gustKt: number | null; obsTime: string | null; raw: string | null }
export interface RunwayWind { runway: string; headingTrue: number; headwindKt: number | null; crosswindKt: number | null }

/** True runway heading: geometric bearing between opposite thresholds when
 *  both are coded, else magnetic bearing + variation. */
export function runwayHeadings(ap: AirportData): Array<{ runway: string; headingTrue: number }> {
  const out: Array<{ runway: string; headingTrue: number }> = [];
  for (const r of Array.from(ap.runways.values())) {
    const id = r.id.replace(/^RW/, "");
    const m = /^(\d{2})([LRC]?)$/.exec(id);
    if (!m) continue;
    const opp = `RW${String(((Number(m[1]) + 17) % 36) + 1).padStart(2, "0")}${m[2] === "L" ? "R" : m[2] === "R" ? "L" : m[2]}`;
    const o = ap.runways.get(opp);
    let hdg: number | null = null;
    if (o) {
      const la1 = r.ll.lat * Math.PI / 180, la2 = o.ll.lat * Math.PI / 180, dlo = (o.ll.lon - r.ll.lon) * Math.PI / 180;
      hdg = (Math.atan2(Math.sin(dlo) * Math.cos(la2), Math.cos(la1) * Math.sin(la2) - Math.sin(la1) * Math.cos(la2) * Math.cos(dlo)) * 180 / Math.PI + 360) % 360;
    } else if (r.bearingMag != null) hdg = (r.bearingMag + ap.magVar + 360) % 360;
    if (hdg != null) out.push({ runway: id, headingTrue: Math.round(hdg * 10) / 10 });
  }
  return out;
}

export const LIGHT_WIND_KT = 5;
export function runwayWinds(ap: AirportData, wind: Wind | null): RunwayWind[] {
  return runwayHeadings(ap).map(({ runway, headingTrue }) => {
    if (!wind || wind.dirDeg == null) return { runway, headingTrue, headwindKt: null, crosswindKt: null };
    const d = (wind.dirDeg - headingTrue) * Math.PI / 180;
    return { runway, headingTrue, headwindKt: Math.round(wind.speedKt * Math.cos(d) * 10) / 10, crosswindKt: Math.round(Math.abs(wind.speedKt * Math.sin(d)) * 10) / 10 };
  });
}

const TYPE_RANK: Record<string, number> = { I: 0, R: 1, L: 2, H: 3, X: 4, D: 5, V: 5, S: 5, N: 6, Q: 6 };

export interface SuggestedApproach { id: string; name: string; runway: string | null; reason: string; rank: number; charts: ChartRef[] }

/**
 * Suggest approaches: runways facing the wind first (headwind > 0 when the
 * wind is at least LIGHT_WIND_KT), ILS before RNAV before LOC…; circling
 * approaches last. With calm/variable/unknown wind every runway is eligible
 * and the reason says so. Never claims to know the assignment.
 */
export function suggestApproaches(ap: AirportData, wind: Wind | null, summaries: ProcSummary[], max = 6): SuggestedApproach[] {
  const rw = new Map(runwayWinds(ap, wind).map((r) => [r.runway, r]));
  const windUsable = !!wind && wind.dirDeg != null && wind.speedKt >= LIGHT_WIND_KT;
  const out: SuggestedApproach[] = [];
  const iaps = summaries.filter((x) => x.kind === "IAP");
  const ilsRunways = new Set(iaps.filter((x) => parseApproachIdent(x.id).typeCode === "I").map((x) => x.runway));
  for (const s of iaps) {
    // the LOC-only procedure is the ILS's own fallback: listed, not re-suggested
    if (parseApproachIdent(s.id).typeCode === "L" && ilsRunways.has(s.runway)) continue;
    const w = s.runway ? rw.get(s.runway.replace(/B$/, "")) : null;
    let reason: string;
    let rank = TYPE_RANK[parseApproachIdent(s.id).typeCode] ?? 7;
    if (!s.runway) { reason = "circling approach"; rank += 20; } else if (windUsable && w && w.headwindKt != null) {
      if (w.headwindKt <= 0) continue; // tailwind runway: not a suggestion
      reason = `RWY ${s.runway}: ${w.headwindKt.toFixed(0)} kt headwind, ${w.crosswindKt?.toFixed(0) ?? "?"} kt crosswind`;
      rank -= w.headwindKt / 100;
    } else {
      reason = wind ? `RWY ${s.runway}: wind light/variable — any runway may be in use` : `RWY ${s.runway}: no current wind — runway in use unknown`;
      rank += 10;
    }
    out.push({ id: s.id, name: s.name, runway: s.runway, reason, rank, charts: s.charts });
  }
  return out.sort((a, b) => a.rank - b.rank).slice(0, max);
}

/** aviationweather.gov METAR JSON (one airport) -> Wind */
export function parseMetarWind(json: unknown): Wind | null {
  const row = Array.isArray(json) ? json[0] : null;
  if (!row || typeof row !== "object") return null;
  const r = row as Record<string, unknown>;
  const spd = typeof r.wspd === "number" ? r.wspd : null;
  if (spd == null) return null;
  const dir = typeof r.wdir === "number" ? r.wdir : null; // "VRB" arrives as a string
  const obs = typeof r.obsTime === "number" ? new Date(r.obsTime * 1000).toISOString() : typeof r.reportTime === "string" ? r.reportTime : null;
  return { dirDeg: dir, speedKt: spd, gustKt: typeof r.wgst === "number" ? r.wgst : null, obsTime: obs, raw: typeof r.rawOb === "string" ? r.rawOb : null };
}

// ── context ────────────────────────────────────────────────────────────────

export interface FiledPlanLite { departure: string | null; arrival: string | null; routeText: string | null; updatedAt: number }
export interface ProceduresContext {
  cifp: CifpStore;
  dtpp: DtppStore;
  plates: PlateCache;
  /** filed SWIM plan for a callsign (null when none / SWIM off) */
  filedPlan: (callsign: string, req: object) => FiledPlanLite | null;
  metar: (icao: string) => Promise<Wind | null>;
  now: () => number;
}

export const METAR_TTL_MS = 10 * 60_000;
/** `bulk` (2026-12-16, airport weather layer): the server-wide METAR cache poll
 *  (server/airportWx.ts) answers first when it holds a report under 90 min old,
 *  so a runway suggestion makes no per-airport aviationweather.gov call; the
 *  single-station request stays as the fallback (cold boot, station not in the cache). */
export function metarFetcher(
  fetchImpl: typeof fetch = fetch, now: () => number = () => Date.now(),
  bulk: (icao: string, nowMs: number) => Wind | null = airportWxWind,
): (icao: string) => Promise<Wind | null> {
  const cache = new Map<string, { at: number; w: Wind | null }>();
  return async (icao) => {
    const fromBulk = bulk(icao, now());
    if (fromBulk) return fromBulk;
    const hit = cache.get(icao);
    if (hit && now() - hit.at < METAR_TTL_MS) return hit.w;
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), 4000);
    try {
      const r = await fetchImpl(`https://aviationweather.gov/api/data/metar?ids=${encodeURIComponent(icao)}&format=json`, { signal: ac.signal });
      const w = r.ok ? parseMetarWind(await r.json()) : null;
      cache.set(icao, { at: now(), w });
      if (cache.size > 500) cache.delete(cache.keys().next().value as string);
      return w;
    } catch (e: unknown) {
      console.warn(`[procedures] METAR ${icao}:`, e instanceof Error ? e.message : e);
      return null;
    } finally {
      clearTimeout(timer);
    }
  };
}

const GEOREF_CACHE_MAX = 300;
const DIAGRAM_CACHE_MAX = 50;

// ── routes ─────────────────────────────────────────────────────────────────

const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
const cycleOut = (c: AiracCycle) => ({ ident: c.ident, effective: c.effective, expires: c.expires });

export function registerProcedureRoutes(app: Express, ctxIn?: Partial<ProceduresContext>, opts: { rollover?: boolean } = {}): void {
  let lazy: ProceduresContext | null = null;
  const ctx = (): ProceduresContext => {
    if (lazy) return lazy;
    lazy = {
      // NASR fix/navaid gazetteer (server/navFixes.ts, #1214): fallback for
      // an unresolved CIFP reference + an independent cross-check of each fix
      cifp: ctxIn?.cifp ?? sharedCifpStore(),
      dtpp: ctxIn?.dtpp ?? new DtppStore(),
      plates: ctxIn?.plates ?? new PlateCache(),
      filedPlan: ctxIn?.filedPlan ?? defaultFiledPlan,
      metar: ctxIn?.metar ?? metarFetcher(),
      now: ctxIn?.now ?? (() => Date.now()),
    };
    return lazy;
  };
  const georefCache = new Map<string, GeorefResult>();
  // G.3 (2026-12-06): the freshness table reads which d-TPP cycle is served (server/freshnessTable.ts)
  setDtppStatusSource(() => { const s = ctx().dtpp.status(); return { loaded: s.loaded, cycle: s.cycle }; });
  // G.2b (2026-12-06): stage the next cycle, swap at 0901Z, pre-warm and
  // expire R2 plates (server/procCycleRollover.ts); unref'd, first tick 10 min after boot
  const rollover = createProcRollover({ stores: () => ctx(), beat: (job, phase, status, detail) => beat(job, phase, status, detail) });
  if (opts.rollover !== false) rollover.start();

  /** CIFP index (required) + d-TPP index (optional — charts degrade to none) */
  const load = async (res: Response) => {
    let cifp: { idx: CifpIndex; cycle: AiracCycle };
    try { cifp = await ctx().cifp.get(); } catch (e: unknown) {
      res.status(503).json({ error: `FAA CIFP unavailable: ${errMsg(e)}`, notForNavigation: NOT_FOR_NAVIGATION });
      return null;
    }
    let dtpp: { idx: DtppIndex; cycle: AiracCycle } | null = null;
    let dtppError: string | null = null;
    try { dtpp = await ctx().dtpp.get(); } catch (e: unknown) { dtppError = errMsg(e); }
    return { cifp, dtpp, dtppError };
  };

  // RUNWAY STATE (2026-10-14, human request: "know what runway they are
  // landing on based on their heading and position" / "activate the plane for
  // a takeoff when it's on the runway"). The client sends the aircraft's live
  // fix; ?hex= adds the archived track (recently-airborne test + the trip's
  // departure runway). Inference over FAA CIFP runway geometry only.
  app.get("/api/data/procedures/runway", async (req: Request, res: Response) => {
    const num = (k: string) => { const v = Number(req.query[k]); return req.query[k] != null && req.query[k] !== "" && Number.isFinite(v) ? v : null; };
    const lat = num("lat"), lon = num("lon");
    if (lat == null || lon == null || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
      return res.status(400).json({ error: "lat and lon required" });
    }
    const hex = /^[0-9a-f]{6}$/i.test(String(req.query.hex || "")) ? String(req.query.hex).toLowerCase() : null;
    const L = await load(res);
    if (!L) return;
    const fix: RunwayFix = {
      lat, lon, altFt: num("altFt"), onGround: String(req.query.gnd || "") === "1",
      gsKt: num("gsKt"), trk: num("trk"), vsFpm: num("vs"),
    };
    const near = nearestAirport(lat, lon, 25, ["L", "M", "S"]);
    const ap = near ? cifpAirport(L.cifp.idx, near.id) : null;
    let track: Array<{ t: number; la: number; lo: number; al?: number | null }> = [];
    if (hex) { try { track = await recentTrackCached("aircraft", hex); } catch (e: unknown) { console.warn("[procedures] runway track:", errMsg(e)); } }
    const nowSec = ctx().now() / 1000;
    let current: { state: string; runway: string; label: string } | null = null;
    if (ap) {
      const elevFt = ap.elevFt;
      const recentlyAirborne = elevFt != null && track.some((p) => nowSec - p.t <= 180 && p.al != null && p.al * 3.28084 > elevFt + 300);
      const m = classifyRunwayFix(fix, runwayEnds(ap), { elevFt, recentlyAirborne });
      if (m) current = { state: m.state, runway: m.runway, label: runwayStateLabel(m) };
    }
    // the CURRENT trip's departure runway: walk back from the newest fix to a
    // > 20 min gap, then classify its first fixes at the airport they start at
    let departure: { airport: string; runway: string; label: string } | null = null;
    if (track.length) {
      let i0 = track.length - 1;
      while (i0 > 0 && track[i0].t - track[i0 - 1].t < 1200) i0--;
      const trip = track.slice(i0);
      const startAp = nearestAirport(trip[0].la, trip[0].lo, 8, ["L", "M", "S"]);
      const dap = startAp ? cifpAirport(L.cifp.idx, startAp.id) : null;
      if (dap) {
        const fixes: RunwayFix[] = trip.slice(0, 16).map((p, i, arr) => {
          const a = arr[Math.min(i, arr.length - 2)], b = arr[Math.min(i + 1, arr.length - 1)];
          const trk = a && b && (a.la !== b.la || a.lo !== b.lo)
            ? ((Math.atan2((b.lo - a.lo) * Math.cos((a.la * Math.PI) / 180), b.la - a.la) * 180) / Math.PI + 360) % 360
            : null;
          return { lat: p.la, lon: p.lo, altFt: p.al == null ? null : p.al * 3.28084, onGround: false, gsKt: null, trk };
        });
        const d = departureRunway(fixes, runwayEnds(dap), dap.elevFt);
        if (d) departure = { airport: dap.icao, runway: d.runway, label: `Departed ${dap.icao} runway ${d.runway}` };
      }
    }
    // ATC FREQUENCIES (2026-10-14): the published NASR frequencies for this
    // fix and its runway state — same request, so the card polls once
    const atcData = loadAtcData();
    const atc = atcContext(atcData, { lat, lon, altFt: fix.altFt, onGround: fix.onGround, vsFpm: fix.vsFpm },
      current && ap ? { state: current.state, runway: current.runway, airport: ap.icao } : null);
    res.json({
      airport: ap ? { icao: ap.icao, name: ap.name } : null,
      current, departure,
      // the landing itself: runway, touchdown, and when it should be in (server/arrivalLog.ts; KCLT only)
      landing: hex ? landingFor(hex, fix, isOwnerSession(req)) : null,
      atc: { ...atc, cycle: atcData.cycle, honesty: ATC_HONESTY },
      honesty: RUNWAY_HONESTY, cycle: cycleOut(L.cifp.cycle), notForNavigation: NOT_FOR_NAVIGATION,
    });
  });

  app.get("/api/data/procedures/status", (_req: Request, res: Response) => {
    const c = ctx();
    res.json({ cifp: c.cifp.status(), dtpp: c.dtpp.status(), plates: { backend: c.plates.backend, ...c.plates.counters }, georefCached: georefCache.size, rollover: rollover.status() });
  });

  app.get("/api/data/procedures/flight/:callsign", async (req: Request, res: Response) => {
    const cs = String(req.params.callsign || "").trim().toUpperCase();
    if (!/^[A-Z0-9]{2,8}$/.test(cs)) return res.status(400).json({ error: "callsign required (2-8 letters/digits)" });
    const L = await load(res);
    if (!L) return;
    const filed = ctx().filedPlan(cs, req);
    res.set("Cache-Control", "no-store"); // the owner's answer can differ from a visitor's
    const depId = normAirport(String(filed?.departure || req.query.dep || ""));
    const arrId = normAirport(String(filed?.arrival || req.query.arr || ""));
    const dep = depId ? cifpAirport(L.cifp.idx, depId) : null;
    const arr = arrId ? cifpAirport(L.cifp.idx, arrId) : null;
    const navName = (id: string) => L.cifp.idx.navaidName(id);
    const m = findFiledProcedures(filed?.routeText ?? null, dep, arr);
    const withSummary = (ap: AirportData | null, f: FiledMatch | null) => {
      if (!ap || !f) return null;
      const p = ap.procedures.find((x) => x.id === f.id);
      return p ? { ...f, ...summarize(ap, p, dtppAirport(L.dtpp?.idx ?? null, ap, ap.icao), navName, L.dtpp?.cycle.ident ?? null), airport: ap.icao } : null;
    };
    let wind: Wind | null = null;
    let suggestions: SuggestedApproach[] = [];
    if (arr) {
      wind = await ctx().metar(arr.icao);
      const dap = dtppAirport(L.dtpp?.idx ?? null, arr, arr.icao);
      suggestions = suggestApproaches(arr, wind, arr.procedures.filter((p) => p.kind === "IAP").map((p) => summarize(arr, p, dap, navName, L.dtpp?.cycle.ident ?? null)));
    }
    res.json({
      callsign: cs,
      planSource: filed ? "FILED_FAA" : depId || arrId ? "CLIENT_PLAN" : "NONE",
      departure: dep ? { icao: dep.icao, name: dep.name } : depId ? { icao: depId, name: null } : null,
      arrival: arr ? { icao: arr.icao, name: arr.name } : arrId ? { icao: arrId, name: null } : null,
      routeText: filed?.routeText ?? null,
      filed: {
        dp: withSummary(dep, m.dp),
        star: withSummary(arr, m.star),
        note: filed
          ? (filed.routeText ? "DP/STAR matched from the filed route text." : "The filed plan carried no route text — no DP/STAR to match.")
          : "No filed plan shown for this callsign — DP/STAR cannot be known; airports come from the predicted route.",
      },
      suggestedApproaches: suggestions,
      wind,
      runwayWinds: arr ? runwayWinds(arr, wind) : [],
      cycle: cycleOut(L.cifp.cycle),
      dtppCycle: L.dtpp ? { ident: L.dtpp.cycle.ident, from: L.dtpp.idx.from, to: L.dtpp.idx.to } : null,
      dtppError: L.dtppError,
      approachHonesty: APPROACH_HONESTY,
      notForNavigation: NOT_FOR_NAVIGATION,
    });
  });

  app.get("/api/data/procedures/:airport", async (req: Request, res: Response) => {
    const id = normAirport(String(req.params.airport));
    if (!id) return res.status(400).json({ error: "airport ident required (3-4 letters/digits)" });
    const L = await load(res);
    if (!L) return;
    const ap = cifpAirport(L.cifp.idx, id);
    if (!ap) return res.status(404).json({ error: `${id} has no procedures in FAA CIFP cycle ${L.cifp.cycle.ident}`, notForNavigation: NOT_FOR_NAVIGATION });
    const dap = dtppAirport(L.dtpp?.idx ?? null, ap, id);
    const navName = (x: string) => L.cifp.idx.navaidName(x);
    const dc = L.dtpp?.cycle.ident ?? null;
    const all = ap.procedures.map((p) => summarize(ap, p, dap, navName, dc));
    const byName = (a: ProcSummary, b: ProcSummary) => a.name.localeCompare(b.name);
    const apd = dap?.charts.find((c) => c.code === "APD") ?? null;
    // the chart URLs below are pinned to the d-TPP cycle: the list itself must not outlive it
    res.setHeader("Cache-Control", cycleBoundedCacheControl(L.dtpp?.cycle.expires ?? L.cifp.cycle.expires, ctx().now()));
    res.json({
      airport: { icao: ap.icao, faa: dap?.faa ?? null, name: ap.name, lat: ap.ll.lat, lon: ap.ll.lon, elevFt: ap.elevFt, magVar: ap.magVar },
      cycle: cycleOut(L.cifp.cycle),
      dtppCycle: L.dtpp ? { ident: L.dtpp.cycle.ident, from: L.dtpp.idx.from, to: L.dtpp.idx.to } : null,
      dtppError: L.dtppError,
      sids: all.filter((p) => p.kind === "SID").sort(byName),
      stars: all.filter((p) => p.kind === "STAR").sort(byName),
      approaches: all.filter((p) => p.kind === "IAP").sort((a, b) => (a.runway ?? "").localeCompare(b.runway ?? "") || byName(a, b)),
      charts: {
        airportDiagram: apd ? chartRef(ap.icao, apd, dc) : null,
        other: (dap?.charts ?? []).filter((c) => c.code === "MIN" || c.code === "HOT" || c.code === "LAH").map((c) => chartRef(ap.icao, c, dc)),
      },
      approachHonesty: APPROACH_HONESTY,
      notForNavigation: NOT_FOR_NAVIGATION,
    });
  });

  app.get("/api/data/procedures/:airport/:procId/path", async (req: Request, res: Response) => {
    const id = normAirport(String(req.params.airport));
    const procId = String(req.params.procId || "").trim().toUpperCase();
    if (!id || !/^[A-Z0-9-]{2,6}$/.test(procId)) return res.status(400).json({ error: "airport and procedure ident required" });
    const tr = req.query.transition ? String(req.query.transition).trim().toUpperCase() : null;
    if (tr && !/^[A-Z0-9]{1,5}$/.test(tr)) return res.status(400).json({ error: "bad transition" });
    const L = await load(res);
    if (!L) return;
    const ap = cifpAirport(L.cifp.idx, id);
    const proc = ap?.procedures.find((p) => p.id === procId) ?? null;
    if (!ap || !proc) return res.status(404).json({ error: `${procId} not found at ${id} in CIFP cycle ${L.cifp.cycle.ident}` });
    const path = procedurePath(L.cifp.idx, ap, proc, tr);
    res.setHeader("Cache-Control", cycleBoundedCacheControl(L.cifp.cycle.expires, ctx().now()));
    res.json({ ...path, cycle: cycleOut(L.cifp.cycle), source: "FAA CIFP (ARINC 424)", notForNavigation: NOT_FOR_NAVIGATION });
  });

  /** the plate must be a chart the current d-TPP lists for this airport */
  const plateFor = async (req: Request, res: Response) => {
    const id = normAirport(String(req.params.airport));
    const pdf = String(req.params.pdf || "").toUpperCase();
    if (!id || !/^[A-Z0-9_]{2,40}\.PDF$/.test(pdf)) { res.status(400).json({ error: "airport and plate PDF name required", notForNavigation: NOT_FOR_NAVIGATION }); return null; }
    let d: { idx: DtppIndex; cycle: AiracCycle };
    try { d = await ctx().dtpp.get(); } catch (e: unknown) { res.status(503).json({ error: `FAA d-TPP unavailable: ${errMsg(e)}`, notForNavigation: NOT_FOR_NAVIGATION }); return null; }
    const dap = d.idx.airports.get(id) ?? d.idx.airports.get(id.replace(/^K/, ""));
    const chart = dap?.charts.find((c) => c.pdf.toUpperCase() === pdf);
    if (!chart) { setPlateNotice(res, d.cycle); res.status(404).json({ error: `${pdf} is not a ${id} chart in d-TPP cycle ${d.cycle.ident}`, notForNavigation: NOT_FOR_NAVIGATION }); return null; }
    return { id, pdf, chart, cycle: d.cycle };
  };

  const sendPlate = async (res: Response, p: NonNullable<Awaited<ReturnType<typeof plateFor>>>, requestedCycle: string | null) => {
    try {
      const got = await ctx().plates.get(p.cycle.ident, p.pdf);
      res.setHeader("Content-Type", "application/pdf");
      res.setHeader("Cache-Control", plateCacheControl(requestedCycle, p.cycle.ident));
      res.setHeader("X-Plate-Cycle", p.cycle.ident);            // Law V: the response says which cycle it is
      res.setHeader("X-Plate-Source", got.source);
      setPlateNotice(res, p.cycle);                              // hit or miss: the bytes never travel without the notice
      res.setHeader("Content-Disposition", `inline; filename="${p.pdf}"`);
      res.end(got.body);
    } catch (e: unknown) {
      setPlateNotice(res, p.cycle);
      res.status(502).json({ error: `plate fetch failed: ${errMsg(e)}`, notForNavigation: NOT_FOR_NAVIGATION });
    }
  };

  /** A pinned URL whose cycle is not the one served (the cycle rolled, or a
   *  bad/future ident): redirect to the served cycle's URL, never answer with
   *  the other cycle's bytes under this URL. no-store so the redirect itself
   *  is not kept past the next rollover. */
  const pinnedMismatch = (req: Request, res: Response, p: { id: string; pdf: string; cycle: AiracCycle }, suffix: string): boolean => {
    const want = String(req.params.cycle);
    if (want === p.cycle.ident) return false;
    const q = req.originalUrl.includes("?") ? req.originalUrl.slice(req.originalUrl.indexOf("?")) : "";
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("X-Plate-Cycle", p.cycle.ident);
    setPlateNotice(res, p.cycle);
    res.redirect(302, `${plateUrl(p.id, p.pdf, p.cycle.ident)}${suffix}${q}`);
    return true;
  };
  const badCycle = (req: Request, res: Response): boolean => {
    if (/^\d{4}$/.test(String(req.params.cycle))) return false;
    res.status(400).json({ error: "cycle must be a 4-digit AIRAC ident", notForNavigation: NOT_FOR_NAVIGATION });
    return true;
  };

  app.get("/api/data/plates/cycle/:cycle/:airport/:pdf", async (req: Request, res: Response) => {
    setPlateNotice(res, null);   // every answer, error included, before the cycle is known
    if (badCycle(req, res)) return;
    const p = await plateFor(req, res);
    if (!p || pinnedMismatch(req, res, p, "")) return;
    await sendPlate(res, p, String(req.params.cycle));
  });

  // legacy cycle-less URL (handed out before 2026-12-06): the served cycle, short-cached
  app.get("/api/data/plates/:airport/:pdf", async (req: Request, res: Response) => {
    setPlateNotice(res, null);
    const p = await plateFor(req, res);
    if (!p) return;
    await sendPlate(res, p, null);
  });

  const georef = async (req: Request, res: Response, p: NonNullable<Awaited<ReturnType<typeof plateFor>>>) => {
    const procId = String(req.query.proc || "").trim().toUpperCase();
    if (!/^[A-Z0-9-]{2,6}$/.test(procId)) return res.status(400).json({ error: "proc (CIFP procedure ident) required" });
    const key = `${p.cycle.ident}|${p.pdf}|${procId}`;
    let g = georefCache.get(key);
    if (!g) {
      const L = await load(res);
      if (!L) return;
      const ap = cifpAirport(L.cifp.idx, p.id);
      const proc = ap?.procedures.find((x) => x.id === procId) ?? null;
      if (!ap || !proc) return res.status(404).json({ error: `${procId} not found at ${p.id}` });
      try {
        const got = await ctx().plates.get(p.cycle.ident, p.pdf);
        g = georeferencePlate(got.body, procedureFixes(L.cifp.idx, ap, proc), ap.ll as LL);
      } catch (e: unknown) {
        return res.status(502).json({ error: `plate fetch failed: ${errMsg(e)}` });
      }
      georefCache.set(key, g);
      while (georefCache.size > GEOREF_CACHE_MAX) georefCache.delete(georefCache.keys().next().value as string);
    }
    res.setHeader("Cache-Control", cycleBoundedCacheControl(p.cycle.expires, ctx().now()));
    res.json({ ...g, cycle: p.cycle.ident, pdf: p.pdf, chart: p.chart.name, proc: procId, pdfUrl: plateUrl(p.id, p.pdf, p.cycle.ident), notForNavigation: NOT_FOR_NAVIGATION });
  };

  app.get("/api/data/plates/cycle/:cycle/:airport/:pdf/georef", async (req: Request, res: Response) => {
    if (badCycle(req, res)) return;
    const p = await plateFor(req, res);
    if (!p || pinnedMismatch(req, res, p, "/georef")) return;
    await georef(req, res, p);
  });

  // the FAA airport diagram, placed on the ground (server/airportDiagram.ts): the airport card and the lit landing runway
  const placedDiagrams = new Map<string, PlacedDiagram>();
  app.get("/api/data/airport-diagram/:airport", async (req: Request, res: Response) => {
    const id = normAirport(String(req.params.airport));
    if (!id) return res.status(400).json({ error: "airport ident required (3-4 letters/digits)", notForNavigation: NOT_FOR_NAVIGATION });
    const L = await load(res);
    if (!L) return;
    const ap = cifpAirport(L.cifp.idx, id), chart = dtppAirport(L.dtpp?.idx ?? null, ap, id)?.charts.find((c) => c.code === "APD" && c.userAction !== "D") ?? null;
    if (!L.dtpp || !ap || !chart) return res.status(404).json({ error: `no FAA airport diagram for ${id}`, notForNavigation: NOT_FOR_NAVIGATION });
    const { cycle, idx } = L.dtpp, key = `${cycle.ident}|${chart.pdf}`;
    let placed = placedDiagrams.get(key);
    if (!placed) {
      try { placed = placeDiagram((await ctx().plates.get(cycle.ident, chart.pdf)).body, runwayEnds(ap)); }
      catch (e: unknown) { return res.status(502).json({ error: `airport diagram fetch failed: ${errMsg(e)}`, notForNavigation: NOT_FOR_NAVIGATION }); }
      placedDiagrams.set(key, placed);
      while (placedDiagrams.size > DIAGRAM_CACHE_MAX) placedDiagrams.delete(placedDiagrams.keys().next().value as string);
    }
    setPlateNotice(res, cycle);
    res.setHeader("Cache-Control", cycleBoundedCacheControl(cycle.expires, ctx().now()));
    res.json({ ...placed, airport: ap.icao, name: chart.name, url: plateUrl(ap.icao, chart.pdf, cycle.ident), cycle: cycle.ident, from: idx.from, to: idx.to, notForNavigation: NOT_FOR_NAVIGATION });
  });

  app.get("/api/data/plates/:airport/:pdf/georef", async (req: Request, res: Response) => {
    const p = await plateFor(req, res);
    if (!p) return;
    await georef(req, res, p);
  });
}

/** SWIM SFDPS store lookup — the same singleton store flightPlans.ts fills
 *  (getFlightPlanContext never opens a connection; registerFlightPlanRoutes does). */
export function defaultFiledPlan(callsign: string, req: object): FiledPlanLite | null {
  const own = ownerPlansFor(req);
  if (own) return filedPlanUnlessLadd(callsign, (cs) => own.swim.lookup(cs, Date.now()) ?? getFlightPlanContext().swim.lookup(cs, Date.now()), () => false);
  return filedPlanUnlessLadd(callsign,
    (cs) => { const p = getFlightPlanContext().swim.lookup(cs, Date.now()); return p && !planHidden(p) ? p : null; },
    (cs) => laddRegistry().isLadd(null, cs) || !!holdFor(req, holdUnlistedPlan)?.(cs));
}

/** Pure: the filed plan for a callsign, or null for an FAA LADD aircraft
 *  (server/laddRegistry.ts) — its SWIM plan is never used to pick or show
 *  procedures. The route's dep/arr query params still work for it. */
export function filedPlanUnlessLadd(
  callsign: string,
  lookup: (cs: string) => { departure: string | null; arrival: string | null; routeText: string | null; updatedAt: number } | null,
  isLadd: (cs: string) => boolean,
): FiledPlanLite | null {
  if (isLadd(callsign)) return null;
  const p = lookup(callsign);
  return p ? { departure: p.departure, arrival: p.arrival, routeText: p.routeText, updatedAt: p.updatedAt } : null;
}
