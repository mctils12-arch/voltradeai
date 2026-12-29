// GET /api/data/aircraft — the live aircraft feed for one map view
// (the "viewport route"). MOVED here from server/routes.ts on 2026-12-06,
// verbatim, so the handler can be mounted in an Express app in a test with
// stand-in providers (server/aircraftViewportRoute.test.ts). Before the move
// it lived in registerRoutes' closure and could only be pinned by reading its
// source.
//
// What stays in routes.ts and is passed in: the backoff table and its three
// helpers (the trains and AIS feeds share them) and the archive's site list.
// Everything else the route owns is here: the per-view cache, the in-flight
// slots, the provider chain, the refresh and the handler.
//
// The seams a test uses, all absent in production: `fetchImpl`, `governor`,
// `env`, `gapFill`, `archiveAircraft`, `heldRows`, `budgets`.
//
// FIRST ROWS FIRST (2026-12-06, Law V; the rules are in
// aircraftViewportFirst.ts). A view with no cached answer no longer waits for
// every disc of its plan, and is never told 502 while the worldwide snapshot
// holds aircraft for the same ground: it gets those rows at once, marked
// `partial`, and the finished refresh on a later poll. A cache hit is
// untouched.

import type { Express } from "express";
import { archiveAircraft as archiveAircraftToDisk, type AircraftPoint, type SitePoint } from "./datacoreArchive";
import { applyViewport } from "./viewport";
import { complianceAuditTick } from "./providerCompliance";
import { raceDeadline, slotExpired, makeSlot, swrDecision, ROUTE_DEADLINE_MS, type InflightSlot } from "./routeGuards";
import { planDiscs, fetchDiscs, tilingEnvelope, MAX_DISCS_PER_REFRESH, type DiscPlan, type DiscProvider } from "./aircraftTiling";
import { gapFiller as sharedGapFiller, type GapFiller } from "./coverageGapFill";
import { noteBackoff, noteRecovered, noteViewportOutage, noteViewportServed } from "./providers/aircraft/providerEvents";
import { AIRCRAFT_PROVIDERS } from "./providers/aircraft/index";
import { aircraftLiveLookup } from "./globalAircraft";
import type { BBox, SnapRow } from "./globalSnapshot";
import {
  FillProgress, PARTIAL_RETRY_AFTER_MS, answerColdViewport, heldRowsForPlan, outageRetryAfterS, partialPayload, type ColdAnswer,
} from "./aircraftViewportFirst";
import { trackMap } from "./heapDiag";
import { idleTtlMap } from "./idleTtl"; // memory audit 2026-11-03 A3
import type { UpstreamGovernor } from "./adsbGovernor";
import type { ProviderBudget } from "./providers/aircraft/budget";
import { providerLane, type ProviderLane } from "./providers/aircraft/lane";
import { clearOnHiddenChange } from "./hiddenAircraft";

export interface AircraftViewportDeps {
  /** the archive's strategic sites (adaptive thinning keeps more near them) */
  sites: SitePoint[];
  /** routes.ts's shared provider backoff (also used by the trains and AIS feeds) */
  backoffActive: (provider: string) => boolean;
  backoffBump: (provider: string) => void;
  backoffClear: (provider: string) => void;
  /** when a provider's backoff ends (ms; 0 = none) */
  backoffUntil: (provider: string) => number;
  // ── tests only ──
  fetchImpl?: typeof fetch;
  governor?: UpstreamGovernor | null;
  env?: NodeJS.ProcessEnv;
  gapFill?: GapFiller;
  /** where a refresh's rows are archived (default: the permanent archive on disk) */
  archiveAircraft?: (aircraft: AircraftPoint[], sites: SitePoint[]) => unknown;
  /** what is already held for a box (default: the worldwide snapshot's rows, once its routes are registered) */
  heldRows?: (bbox: BBox) => SnapRow[];
  /** a provider's request budget (default in production: the process-wide one, providers/aircraft/budget.ts) */
  budgets?: (providerKey: string) => ProviderBudget | null;
  /** a provider's one send lane (default in production: the process-wide one, providers/aircraft/lane.ts) */
  lanes?: (providerKey: string) => ProviderLane | null;
}

export interface AircraftViewportHandle {
  /** one refresh of a box through the provider chain (routes.ts's eager archive tick calls it) */
  fetchAircraft: (lamin: number, lamax: number, lomin: number, lomax: number, tiled?: boolean) => Promise<AircraftViewportAnswer>;
}

/** a finished refresh, as the route caches and serves it */
export interface AircraftViewportAnswer {
  source: string;
  kind: string;
  time: number;
  count: number;
  aircraft: unknown[];
  [k: string]: unknown;
}

export function registerAircraftViewportRoute(app: Express, deps: AircraftViewportDeps): AircraftViewportHandle {
  const { backoffActive, backoffBump, backoffClear, backoffUntil } = deps;
  const ARCHIVE_SITES = deps.sites;
  const archiveAircraft = deps.archiveAircraft ?? archiveAircraftToDisk;
  const gapFiller = (): GapFiller => deps.gapFill ?? sharedGapFiller();
  const heldRows = deps.heldRows ?? ((bbox: BBox): SnapRow[] => aircraftLiveLookup()?.inBbox(bbox) ?? []);
  const lanes = deps.lanes ?? (deps.fetchImpl ? () => null : (key: string) => providerLane(key));
  /** ms until each registered provider may be asked again: this path's own backoff, or the one all paths keep (0 or less = now) */
  const backoffWaits = (): number[] => AIRCRAFT_PROVIDERS.map((p) => Math.max(backoffUntil(p.key), lanes(p.key)?.heldUntil() ?? 0) - Date.now());
  // memory audit 2026-11-03 A3: entries unused for VOLTRADE_IDLE_TTL_MIN are
  // dropped (idleTtl.ts); the 20-entry cap eviction below is unchanged.
  const aircraftCache = idleTtlMap<string, { at: number; data: any; holes: boolean }>("routes.aircraftCache");
  trackMap("routes.aircraftCache", aircraftCache, 20); // memory audit 2026-11-03 A0
  clearOnHiddenChange(aircraftCache);
  const aircraftInflight: Map<string, InflightSlot<any>> = new Map();
  // how far each in-flight refresh has got (discs settled), by the same key:
  // the cold path answers with first rows instead of waiting for every disc
  const aircraftFills: Map<string, FillProgress> = new Map();
  // [SPEED WAVE 1 S-A1] fresh-serve window before a background refresh is
  // triggered; staleWarn is the outer bound past which the client is told
  // the payload may be outdated (a full missed refresh cycle, not routine
  // handoff) — see swrDecision's doc comment in routeGuards.ts.
  const AIRCRAFT_TTL_MS = 30_000;
  // a view that lacks discs because newer views took the turns (budget.ts, the
  // line's order) is filled in when somebody looks at it again, not 30 s later
  const AIRCRAFT_HOLES_TTL_MS = 5_000;
  const gaps = new WeakSet<object>();
  const AIRCRAFT_STALE_WARN_MS = 60_000;

  async function fetchAircraft(lamin: number, lamax: number, lomin: number, lomax: number, tiled = false) {
    const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };
    const time = Math.floor(Date.now() / 1000);

    // All providers share the point+radius API shape (hard max 250nm) — one
    // request can never cover a wide viewport. VIEWPORT TILING (human
    // directive 2026-07-16, "the whole visible range"): with an explicit
    // client bbox (tiled=true) the bbox is covered by a minimal grid of
    // 250nm discs, capped at MAX_DISCS_PER_REFRESH=8 for provider
    // politeness, deduped by hex id and merged into one snapshot; the
    // envelope's `tiling` block states TRUE coverage. Without a bbox
    // (tiled=false) behavior is the legacy single point-query around view
    // center. Three independent networks so one flaking doesn't kill the
    // layer — the 2026-07-03 prod incident was a single provider's egress
    // flake exponentially backing off = zero aircraft for fresh bboxes.
    // Chain walk, backoff, mapping and stagger live in aircraftTiling.ts.
    const plan = planDiscs(lamin, lamax, lomin, lomax, tiled ? MAX_DISCS_PER_REFRESH : 1);
    const PROVIDERS: DiscProvider[] = [
      { key: "adsblol", label: "adsb.lol (ADS-B, community)", arr: "ac", url: (la, lo, r) => `https://api.adsb.lol/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}` },
      { key: "airplaneslive", label: "airplanes.live (ADS-B, community)", arr: "ac", url: (la, lo, r) => `https://api.airplanes.live/v2/point/${la.toFixed(3)}/${lo.toFixed(3)}/${r}` },
      { key: "adsbfi", label: "adsb.fi (ADS-B, community)", arr: "aircraft", url: (la, lo, r) => `https://opendata.adsb.fi/api/v2/lat/${la.toFixed(3)}/lon/${lo.toFixed(3)}/dist/${r}` },
    ];
    // this refresh's progress, when a request started it (the same key the
    // handler builds; the archive tick's own calls have none)
    const progress = aircraftFills.get(`${lamin},${lamax},${lomin},${lomax}|${tiled ? "t" : "1"}`);
    const fetched = await fetchDiscs(plan, {
      providers: PROVIDERS, headers: UA,
      backoffActive,
      // the same backoff as before, plus ONE audit line when an aircraft
      // provider's starts and one when it ends (providerEvents.ts). Here and
      // not in routes.ts's helpers: those are shared with the trains and AIS feeds.
      backoffBump: (p, error) => { backoffBump(p); noteBackoff(p, "viewport", backoffUntil(p), error ?? null); },
      backoffClear: (p) => { noteRecovered(p, "viewport"); backoffClear(p); },
      onDisc: (ok) => progress?.note(ok),
      // tests only (absent in production: fetchDiscs' own defaults apply)
      fetchImpl: deps.fetchImpl, governor: deps.governor, env: deps.env, budgets: deps.budgets,
      lanes: deps.lanes,
    });
    const { sources, discsOk } = fetched;
    // COVERAGE GAP-FILL (2026-10-14): a zoomed-in view also gets the hexes
    // adsb.fi sees and the primary answer is blind to (e.g. the CLT surface:
    // adsb.lol 0 on the ground, adsb.fi 9). Provenance stays adsbfi.
    const filled = await gapFiller().fillDisc(plan, fetched.aircraft, sources);
    const aircraft = filled.aircraft;
    if (filled.added && !sources.some((x) => /adsb\.fi/i.test(x))) sources.push("adsb.fi (coverage gap-fill)");

    // Feed the permanent archive (adaptive thinning inside; fire-and-forget).
    try { archiveAircraft(aircraft, ARCHIVE_SITES); } catch {}

    // tilingEnvelope keeps the legacy coverage/coverage_note contract and
    // adds { tiling: { discs, needed, cappedAt, bboxCovered } } so the
    // layers panel can state true coverage.
    const answer = { source: sources.join(" + "), kind: "raw", time, ...tilingEnvelope(plan, discsOk, !tiled), count: aircraft.length, aircraft };
    if (fetched.noTurn) gaps.add(answer);
    return answer;
  }

  // Shared in-flight-deduped fetch: the route's cold path awaits this via
  // raceDeadline; the SWR warm path fires it without awaiting (background
  // refresh) — one slot per bbox key either way, so concurrent visitors
  // and a background refresh can never double-hit the upstreams.
  function getOrStartAircraftFetch(key: string, lamin: number, lamax: number, lomin: number, lomax: number, tiled: boolean): Promise<any> {
    let slot = aircraftInflight.get(key);
    if (slotExpired(slot, Date.now())) {
      const progress = new FillProgress(planDiscs(lamin, lamax, lomin, lomax, tiled ? MAX_DISCS_PER_REFRESH : 1).centers.length);
      aircraftFills.set(key, progress);
      slot = makeSlot(() => fetchAircraft(lamin, lamax, lomin, lomax, tiled), Date.now(), (self) => {
        if (aircraftInflight.get(key) === self) aircraftInflight.delete(key);
        if (aircraftFills.get(key) === progress) aircraftFills.delete(key);
      });
      aircraftInflight.set(key, slot);
    }
    return slot!.p;
  }

  function setAircraftCache(key: string, data: any) {
    aircraftCache.set(key, { at: Date.now(), data, holes: gaps.has(data) });
    if (aircraftCache.size > 20) {
      const oldest = Array.from(aircraftCache.entries()).sort((a, b) => a[1].at - b[1].at)[0];
      if (oldest) aircraftCache.delete(oldest[0]);
    }
  }

  // [SPEED WAVE 1 S-A1] Fire-and-forget refresh for an expired-but-present
  // cache entry — the route already responded from cache by the time this
  // settles; failures are swallowed (the next poll's swrDecision will just
  // try again, same as any other missed refresh cycle).
  function refreshAircraftInBackground(key: string, lamin: number, lamax: number, lomin: number, lomax: number, tiled: boolean) {
    getOrStartAircraftFetch(key, lamin, lamax, lomin, lomax, tiled)
      .then((data) => { setAircraftCache(key, data); noteViewportServed(); })
      .catch((e) => noteViewportOutage(String(e?.message || e), "cached rows"));
  }

  // FIRST ROWS FIRST: what a view with no cached answer is told. The refresh
  // is started (or joined) and is cached when it lands, whoever waited; the
  // answer is the refresh if it has already settled, else what the worldwide
  // snapshot holds for the plan's footprint, else the first disc. It throws
  // only when the refresh failed AND nothing is held, or when nothing is held
  // and no disc settled inside the deadline: the handler's 502.
  async function coldViewportAnswer(key: string, lamin: number, lamax: number, lomin: number, lomax: number, tiled: boolean): Promise<{ answer: ColdAnswer<AircraftViewportAnswer>; plan: DiscPlan }> {
    const full: Promise<AircraftViewportAnswer> = getOrStartAircraftFetch(key, lamin, lamax, lomin, lomax, tiled);
    full.then((d) => { setAircraftCache(key, d); noteViewportServed(); }).catch(() => {});
    const plan = planDiscs(lamin, lamax, lomin, lomax, tiled ? MAX_DISCS_PER_REFRESH : 1);
    const answer = await answerColdViewport({
      full,
      progress: aircraftFills.get(key) ?? new FillProgress(plan.centers.length),
      held: () => heldRowsForPlan(heldRows({ lamin, lamax, lomin, lomax }), plan, Date.now()),
      deadlineMs: ROUTE_DEADLINE_MS,
      sleep: (ms) => new Promise<void>((r) => { const tm = setTimeout(r, ms); tm.unref?.(); }),
    });
    return { answer, plan };
  }

  app.get("/api/data/aircraft", async (req, res) => {
    complianceAuditTick();
    // SCALE S1(b): short shared cache — tabs/users on the same (rounded)
    // bbox within one poll interval reuse the response at the HTTP layer.
    res.set("Cache-Control", "public, max-age=10");
    const num = (v: any, lo: number, hi: number, dflt: number) => {
      const n = parseFloat(String(v));
      return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : dflt;
    };
    // GLOBAL defaults; rounded to 1dp so panning re-hits the shared cache.
    const lamin = Math.round(num(req.query.lamin, -85, 85, -85) * 10) / 10;
    const lamax = Math.round(num(req.query.lamax, -85, 85, 85) * 10) / 10;
    const lomin = Math.round(num(req.query.lomin, -180, 180, -180) * 10) / 10;
    const lomax = Math.round(num(req.query.lomax, -180, 180, 180) * 10) / 10;
    // VIEWPORT TILING is opt-in by presence of a full explicit bbox — any
    // param absent/garbage = legacy single point-query (backward compat).
    const tiled = [req.query.lamin, req.query.lamax, req.query.lomin, req.query.lomax]
      .every((v) => v !== undefined && Number.isFinite(parseFloat(String(v))));
    const key = `${lamin},${lamax},${lomin},${lomax}|${tiled ? "t" : "1"}`;
    const hit = aircraftCache.get(key);
    if (hit) {
      // [SPEED WAVE 1 S-A1] Any existing snapshot — even past its TTL —
      // answers immediately; never block the response on the upstream
      // fetch (measured cold-cache TTFB 3.8s vs 0.21s warm). A due-for-
      // refresh entry kicks a fire-and-forget background fetch so the
      // NEXT poll finds fresh data waiting; only a fully missed refresh
      // cycle (staleWarn) tells the client the payload may be outdated.
      // fresh=1 (round 17→18, followed-craft freshness): a client actively
      // tracking one aircraft tightens the refresh window to 4s for its
      // stream — upstream hits stay bounded (one background fetch per
      // cache key per window; the rate limiter guards the ceiling, and
      // adsb.lol's own cadence caps how fresh real fixes can be anyway).
      const ttlMs = String(req.query.fresh || "") === "1" ? Math.min(4_000, AIRCRAFT_TTL_MS) : hit.holes ? AIRCRAFT_HOLES_TTL_MS : AIRCRAFT_TTL_MS;
      const { refresh, stale } = swrDecision(Date.now() - hit.at, ttlMs, AIRCRAFT_STALE_WARN_MS);
      if (refresh) refreshAircraftInBackground(key, lamin, lamax, lomin, lomax, tiled);
      // Delta support: if the client already holds this snapshot, don't
      // re-send the payload.
      if (String(req.query.since || "") === String(hit.data.time)) {
        return res.json({ unchanged: true, time: hit.data.time, count: hit.data.count });
      }
      // SCALE S1(a): optional ?bbox= viewport filter (scale_program.md).
      // Absent/invalid bbox = payload unchanged; helper lives in viewport.ts
      // so this handler body (and the raceDeadline guard window) is untouched.
      return res.json(applyViewport(
        { ...hit.data, cached: true, ...(stale ? { stale: true, stale_at: hit.at } : {}) },
        req.query.bbox, "aircraft", (a: any) => [a.lon, a.lat],
      ));
    }
    try {
      // No cache entry at all for this bbox key (first hit, or long since
      // evicted): first rows first (coldViewportAnswer above).
      // In-flight dedup: concurrent visitors on the same bbox
      // share ONE upstream request (rate-limit protection is server-wide,
      // not per-tab). Same stuck-slot defense as trains ([REPAIR
      // 2026-07-05]): a slot older than the expiry is abandoned, no
      // request waits past the route deadline (falls to the 502 below),
      // and a late-settling orphan can't clobber its replacement.
      const { answer, plan } = await raceDeadline(coldViewportAnswer(key, lamin, lamax, lomin, lomax, tiled), ROUTE_DEADLINE_MS, "aircraft");
      if (answer.kind === "partial") {
        res.set("Cache-Control", "no-store"); // the next poll must reach the server: more rows are on their way
        // how long to wait before asking again: the discs still loading, or
        // (a refresh that could ask nobody) the first backoff that ends
        const retryMs = answer.refreshError ? outageRetryAfterS(backoffWaits()) * 1000 : PARTIAL_RETRY_AFTER_MS;
        res.set("Retry-After", String(Math.max(1, Math.ceil(retryMs / 1000))));
        if (answer.refreshError) noteViewportOutage(answer.refreshError, "held rows");
        return res.json(applyViewport(partialPayload(answer, plan, Date.now(), retryMs), req.query.bbox, "aircraft", (a: { lon: number; lat: number }) => [a.lon, a.lat]));
      }
      const data = answer.data;
      setAircraftCache(key, data);
      if (String(req.query.since || "") === String(data.time)) {
        return res.json({ unchanged: true, time: data.time, count: data.count });
      }
      res.json(applyViewport(data, req.query.bbox, "aircraft", (a: any) => [a.lon, a.lat]));
    } catch (e: any) {
      // No cache existed to fall back on (the SWR branch above already
      // handles every case where one does) AND the worldwide snapshot holds
      // no row for this footprint (coldViewportAnswer gives those first): an
      // honest outage response, with how long to wait before asking again
      // (2026-12-04: one browser asked every 2 s through a 90-minute outage).
      res.set("Cache-Control", "no-store"); // never let an edge cache an outage
      const retryS = outageRetryAfterS(backoffWaits());
      res.set("Retry-After", String(retryS));
      // recorded once when it starts, not once per refused request (2026-12-04:
      // 972 of these went to one browser and nothing wrote it down)
      noteViewportOutage(String(e?.message || e), "502");
      res.status(502).json({ error: `aircraft feed unavailable: ${e?.message || e}`, retry_after_s: retryS, aircraft: [] });
    }
  });

  return { fetchAircraft };
}
