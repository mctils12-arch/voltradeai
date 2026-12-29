// aircraftTiling.ts — server-side viewport TILING for the live-aircraft feed.
//
// HUMAN DIRECTIVE 2026-07-16: "I want it to render all of them, not the
// radius of 250nm — the whole visible range on the map." The ceiling is
// upstream: adsb.lol (and the fallback chain) only expose a point query
// (/v2/point/{lat}/{lon}/{radius}) with a hard 250nm radius cap, so a wide
// viewport can never be served by ONE request. This module covers the
// requested bbox with a MINIMAL grid of 250nm-max discs, fetched through
// the existing provider chain, deduped by hex id, and reported HONESTLY:
// the envelope always states how many discs were fetched, how many a full
// cover would need, and whether the bbox was actually covered.
//
// POLITENESS (these are free community feeds — the same discipline as the
// single-query era, multiplied carefully, never blindly):
//   - MAX_DISCS_PER_REFRESH = 8: one refresh never fires more than 8
//     upstream requests. 8 discs at 250nm cover roughly a large-US-region
//     viewport (~1400 x 700 nm); beyond that the response says "viewport
//     too large — showing central region" instead of hammering a free
//     community API with dozens of calls for a zoomed-out globe.
//   - Disc #1 resolves ALONE first (full provider chain, exactly the old
//     single-query behavior). Only after it succeeds do discs 2..N launch,
//     staggered DISC_SPACING_MS apart — so a dead provider is discovered
//     ONCE and enters backoff before the fan-out, never 8 times over.
//   - The per-provider exponential backoff, the 30s shared snapshot cache
//     and the in-flight dedup slot in routes.ts all still apply; tiling
//     multiplies a single cache-miss refresh, not every visitor poll.
//
// The module is pure/injectable (fetch, sleep, backoff hooks) so tests
// never touch the real APIs — same pattern as liveDelta.ts / viewport.ts.
//
// FLIGHT PROGRAM B1 (2026-09-28), two ADDITIVE hooks — neither can delay,
// deny or fail a viewport request:
//   - every adsb.lol request/outcome is RECORDED on the shared governor
//     (adsbGovernor.ts), so the background global sweep yields to viewers
//     and pauses when a viewport disc sees adsb.lol struggle;
//   - every successful disc is PUBLISHED on the fix bus (aircraftFixBus.ts),
//     so the global snapshot reuses viewport results instead of refetching.
//
// ADSB.LOL'S DAILY QUOTA (2026-11-17, adsbGovernor.ts). adsb.lol counts
// requests per day (500 without a key). A disc request to adsb.lol carries
// the API key when one is configured (to adsb.lol ONLY — never to the other
// providers) and reports the response's quota headers to the governor. While
// the quota is spent, or kept for the watched planes ("watched_only"), a
// disc does not ask adsb.lol at all: it goes to the next provider at once,
// with no request spent and no backoff bumped.

import { adsbLolGovernor, adsbLolKeyHeader, GOVERNED_PROVIDER_KEY, parseRetryAfter, type UpstreamGovernor } from "./adsbGovernor";
import { providerClockMs, publishFixes } from "./aircraftFixBus";
import { attachIntent, parseReadsbIntent } from "./aircraftIntent";
import { markLaddRow, rawRowIsLadd } from "./laddRegistry";
import { shownRows } from "./hiddenAircraft";
import { licenceGate } from "./providers/aircraft/licenceGate";
import { TURN_ORDER, providerBudget, type ProviderBudget } from "./providers/aircraft/budget";
import { providerLane, type ProviderLane } from "./providers/aircraft/lane";

/** adsb.lol / airplanes.live / adsb.fi point-query hard radius cap (nm). */
export const DISC_RADIUS_MAX_NM = 250;
/** Politeness cap: max upstream point-queries per snapshot refresh. */
export const MAX_DISCS_PER_REFRESH = 8;
/** Stagger between sub-query launches (ms) — spreads the burst. */
export const DISC_SPACING_MS = 175;
/** How long one viewport disc waits for its turn in a provider's shared
 *  budget (providers/aircraft/budget.ts) before it goes to the next provider.
 *  Eight discs queue 1,112 ms apart on a 1-request-a-second provider, so the
 *  eighth waits 7.8 s; the route's own deadline is 15 s. */
export const VIEWPORT_BUDGET_WAIT_MS = 9_000;
/** Legacy per-request floor (nm) — tiny viewports still ask for a useful disc. */
export const DISC_RADIUS_MIN_NM = 50;

const NM_PER_DEG_LAT = 60;
/** Square-grid spacing that GUARANTEES cover: a disc of radius r covers the
 *  s x s cell centered on it iff s <= r*sqrt(2) (half-diagonal = r). This is
 *  the minimal square grid with zero uncovered gaps; hex packing would save
 *  ~10% of discs but has fiddly edge cases — correctness of cover wins. */
const GRID_SPACING_NM = DISC_RADIUS_MAX_NM * Math.SQRT2;

export interface DiscCenter { lat: number; lon: number }

export interface DiscPlan {
  /** Query centers, ordered center-of-bbox first (best coverage if later
   *  discs fail; disc #1 doubles as the provider-chain probe). */
  centers: DiscCenter[];
  /** One radius for all discs in the plan (uniform grid cells). */
  radiusNm: number;
  /** Discs a FULL cover of the bbox would take (may exceed the cap). */
  needed: number;
  /** Radius a single legacy point-query would need for this bbox (nm). */
  neededNm: number;
  /** The politeness cap the plan was built under. */
  cappedAt: number;
  /** True iff the planned centers fully cover the requested bbox. */
  bboxCovered: boolean;
}

const clampLat = (v: number) => Math.min(85, Math.max(-85, v));
const clampLon = (v: number) => Math.min(180, Math.max(-180, v));

/**
 * Plan the minimal set of point-query discs covering [lamin..lamax] x
 * [lomin..lomax], capped at maxDiscs. Geometry is the same local
 * approximation the legacy single-query used (1 deg lat = 60nm; lon scaled
 * by cos(center lat), floored at 0.1) — honest at viewport scales, and the
 * coverage tests use the identical metric. No antimeridian wrap (the route
 * clamps lon to [-180,180], matching current behavior).
 *
 * maxDiscs=1 reproduces the LEGACY behavior exactly: one disc at the bbox
 * center, radius min(250, max(50, neededNm)).
 */
export function planDiscs(
  lamin: number, lamax: number, lomin: number, lomax: number,
  maxDiscs: number = MAX_DISCS_PER_REFRESH,
): DiscPlan {
  // Normalize (route clamps but does not order).
  const laLo = Math.min(lamin, lamax), laHi = Math.max(lamin, lamax);
  const loLo = Math.min(lomin, lomax), loHi = Math.max(lomin, lomax);
  const cap = Math.max(1, Math.floor(maxDiscs));
  const clat = (laLo + laHi) / 2;
  const clon = (loLo + loHi) / 2;
  const cosLat = Math.max(0.1, Math.cos((clat * Math.PI) / 180));
  const latSpanNm = (laHi - laLo) * NM_PER_DEG_LAT;
  const lonSpanNm = (loHi - loLo) * NM_PER_DEG_LAT * cosLat;
  const neededNm = Math.ceil(Math.hypot(latSpanNm, lonSpanNm) / 2);

  // One disc suffices — identical to the legacy single point-query.
  if (neededNm <= DISC_RADIUS_MAX_NM) {
    return {
      centers: [{ lat: clat, lon: clon }],
      radiusNm: Math.max(DISC_RADIUS_MIN_NM, neededNm),
      needed: 1, neededNm, cappedAt: cap, bboxCovered: true,
    };
  }

  // Full-cover grid dimensions at the guaranteed-cover spacing.
  const rows = Math.max(1, Math.ceil(latSpanNm / GRID_SPACING_NM));
  const cols = Math.max(1, Math.ceil(lonSpanNm / GRID_SPACING_NM));
  const needed = rows * cols;

  let useRows = rows, useCols = cols, covered = true;
  if (needed > cap) {
    // Cap bites: pick the r x c sub-grid (product <= cap) that maximizes
    // covered cells, tie-broken toward the bbox's own aspect ratio, and
    // center it on the viewport — "showing central region", honestly.
    covered = false;
    let bestR = 1, bestC = Math.min(cols, cap);
    for (let r = 1; r <= Math.min(rows, cap); r++) {
      const c = Math.min(cols, Math.floor(cap / r));
      if (c < 1) continue;
      const cur = r * c, best = bestR * bestC;
      const want = rows / cols;
      if (cur > best || (cur === best && Math.abs(r / c - want) < Math.abs(bestR / bestC - want))) {
        bestR = r; bestC = c;
      }
    }
    useRows = bestR; useCols = bestC;
  }

  // Cell size: dimensions fully covered shrink cells to fit the span
  // (radius shrinks with them); capped dimensions keep full-spacing cells.
  const cellLatNm = useRows === rows ? latSpanNm / rows : GRID_SPACING_NM;
  const cellLonNm = useCols === cols ? lonSpanNm / cols : GRID_SPACING_NM;
  const radiusNm = Math.min(
    DISC_RADIUS_MAX_NM,
    Math.max(DISC_RADIUS_MIN_NM, Math.ceil(Math.hypot(cellLatNm, cellLonNm) / 2)),
  );
  const latStepDeg = cellLatNm / NM_PER_DEG_LAT;
  const lonStepDeg = cellLonNm / (NM_PER_DEG_LAT * cosLat);

  const centers: DiscCenter[] = [];
  for (let i = 0; i < useRows; i++) {
    for (let j = 0; j < useCols; j++) {
      centers.push({
        lat: clampLat(clat + (i - (useRows - 1) / 2) * latStepDeg),
        lon: clampLon(clon + (j - (useCols - 1) / 2) * lonStepDeg),
      });
    }
  }
  // Center-first order: disc #1 is the most central (provider probe +
  // best single-disc coverage if the fan-out partially fails).
  centers.sort((a, b) =>
    Math.hypot(a.lat - clat, (a.lon - clon) * cosLat) -
    Math.hypot(b.lat - clat, (b.lon - clon) * cosLat));

  return { centers, radiusNm, needed, neededNm, cappedAt: cap, bboxCovered: covered };
}

/** One upstream in the fallback chain (URL builder per disc center). */
export interface DiscProvider {
  key: string;
  label: string;
  /** JSON array key in the response ("ac" for readsb, "aircraft" for adsb.fi). */
  arr: string;
  url: (lat: number, lon: number, radiusNm: number) => string;
}

// Schema-drift-resilient coercers (GNSS integrity passthrough 2026-08-11): a
// field that disappears upstream, or arrives with an unexpected type or a new
// enum value, degrades to null (or passes a string through) — never a crash
// and never a fabricated value. A reported 0 survives (0 is a real integrity
// category); only absence/garbage becomes null.
const numOrNull = (x: any): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
/** ft/min -> m/s rounded to 0.1 (1 ft/min = 0.00508 m/s); null stays null. */
export const fpmToMs = (fpm: number | null): number | null =>
  fpm == null ? null : Math.round(fpm * 0.0508) / 10;
const strOrNull = (x: any): string | null => (typeof x === "string" && x ? x : null);
const strArrOrNull = (x: any): string[] | null =>
  Array.isArray(x) ? x.filter((s: any) => typeof s === "string") : null;

/** readsb point-query record -> the unified aircraft shape the client and
 *  the position archive consume (extracted verbatim from routes.ts so every
 *  disc maps identically and the mapping is unit-testable).
 *
 *  `provider` tags each row with the upstream that served it (adsblol |
 *  airplaneslive | adsbfi) so the ODbL adsb.lol-only subset is a single
 *  provable filter — provenance is a real field, never inferred later. */
export function mapPointAircraft(raw: any, arrKey: string, provider?: string): any[] {
  // an aircraft on the FAA's private list is dropped here, before any path keeps or shows it
  return shownRows(((raw?.[arrKey] as any[]) || []).slice(0, 10000).map((a: any) => {
    // alt_baro drops out of readsb rows for stretches while alt_geom (GNSS
    // altitude — also a real broadcast field) stays present; a null here
    // NaN-gapped the 3D track curtain at the live end even though the plane
    // was clearly airborne (2026-07-31 video). Baro first (the aviation
    // convention every consumer expects), geometric as the fallback — both
    // are broadcast measurements, never an estimate.
    const onGround = a.alt_baro === "ground";
    const altFt = onGround ? null
      : typeof a.alt_baro === "number" ? a.alt_baro
      : typeof a.alt_geom === "number" ? a.alt_geom
      : null;
    const row = {
      icao24: a.hex,
      callsign: String(a.flight || "").trim(),
      // `r` is the aircraft REGISTRATION (tail number, e.g. N8667D) in the
      // readsb schema — it was mislabeled origin_country from 2026-07-03
      // until 2026-08-08 and displayed as "Country" on the flight card
      // (identity repair, plane-tracking T1). Country now comes from the
      // icao24 hex allocation client-side (lib/air/planeIdentity).
      registration: a.r || "",
      lon: a.lon,
      lat: a.lat,
      altitude_m: altFt == null ? null : Math.round(altFt * 0.3048),
      on_ground: onGround,
      velocity_ms: a.gs == null ? null : Math.round(a.gs * 0.5144),
      // Broadcast vertical rate, ft/min -> m/s (0.1 precision): baro first,
      // geometric as the fallback — the same preference as altitude above.
      // The 3D silhouettes pitch along it (client airLayer, 2026-10-13).
      vertical_rate_ms: fpmToMs(numOrNull(a.baro_rate) ?? numOrNull(a.geom_rate)),
      heading: a.track ?? null,
      type: a.t || null,                    // ICAO type designator (e.g. B738, C172)
      category: a.category || null,          // ADS-B emitter category (A1..A7)
      // ── GNSS integrity passthrough (2026-08-11): the fields this map used
      //    to discard. `a.type` is the readsb POSITION-SOURCE discriminator
      //    (adsb_icao/mlat/tisb_*/mode_s) — NOT `a.t` (the ICAO model above);
      //    it maps to pos_type, kept strictly separate. Every field coerces to
      //    null on absence/garbage (schema-drift safe); a reported 0 survives. ──
      nic: numOrNull(a.nic),
      nac_p: numOrNull(a.nac_p),
      nac_v: numOrNull(a.nac_v),
      sil: numOrNull(a.sil),
      sil_type: strOrNull(a.sil_type),
      rc: numOrNull(a.rc),
      gva: numOrNull(a.gva),
      sda: numOrNull(a.sda),
      nic_baro: numOrNull(a.nic_baro),
      // EQUIPAGE CONTROL (added 2026-08-11, second pass): readsb `version` is
      // the aircraft's ADS-B version (0/1/2). It belongs with the integrity
      // block because it is the ONLY way to rule out the leading innocent
      // explanation for low integrity — older avionics report lower
      // categories by design. Verified on live Baltic data: all 53 degraded
      // rows reported version 2, the same modern class as 79 of 95 healthy
      // rows, which is what killed the equipage confound. Without it in the
      // row the control cannot be re-run on archived history at all.
      adsb_version: numOrNull(a.version),
      pos_type: strOrNull(a.type),
      mlat_fields: strArrOrNull(a.mlat),
      tisb_fields: strArrOrNull(a.tisb),
      lkg_lat: numOrNull(a.gpsOkLat),
      lkg_lon: numOrNull(a.gpsOkLon),
      lkg_before: numOrNull(a.gpsOkBefore),
      seen_pos: numOrNull(a.seen_pos),
      provider: provider || null,
    };
    // AIRCRAFT INTENT A (2026-10-14): the intent/derived fields parse ONCE,
    // here, and ride on the row under a symbol key (aircraftIntent) — the row's
    // JSON shape, and so every serialized aircraft payload, is unchanged.
    attachIntent(row, parseReadsbIntent(a));
    // FAA LADD bit of the community aircraft database (dbFlags & 8), from any
    // provider: remembered under a symbol key too, for laddRegistry.ts
    if (rawRowIsLadd(a)) markLaddRow(row);
    return row;
  }).filter((a: any) => a.lat != null && a.lon != null));
}

/** Merge per-disc aircraft lists, deduping by icao24 (discs overlap by
 *  construction — the grid guarantees cover via overlap). First occurrence
 *  wins: lists arrive center-disc first, and within one refresh all discs
 *  are the same snapshot generation, so there is no "fresher" copy to
 *  prefer. Records without an id can't be deduped and are kept. */
export function dedupeByHex(lists: any[][]): any[] {
  const seen = new Set<string>();
  const out: any[] = [];
  for (const list of lists) {
    for (const a of list) {
      const id = a?.icao24;
      if (id) {
        if (seen.has(id)) continue;
        seen.add(id);
      }
      out.push(a);
    }
  }
  return out;
}

export interface TiledFetchDeps {
  providers: DiscProvider[];
  headers?: Record<string, string>;
  fetchImpl?: typeof fetch;
  backoffActive?: (key: string) => boolean;
  /** `error` is the failure in its own words (the audit line of a backoff quotes it) */
  backoffBump?: (key: string, error?: string) => void;
  backoffClear?: (key: string) => void;
  spacingMs?: number;
  timeoutMs?: number;
  sleep?: (ms: number) => Promise<void>;
  /** shared adsb.lol governor (records only — never blocks this chain);
   *  null disables accounting (tests). Default: the process singleton. */
  governor?: UpstreamGovernor | null;
  /** where ADSBLOL_API_KEY and the licence mode are read (default process.env) */
  env?: NodeJS.ProcessEnv;
  /** May this chain ask the provider? Default: the registry's licence gate
   *  (providers/aircraft/licenceGate.ts): in commercial mode a provider that
   *  is not cleared for commercial use is passed over, with no request sent. */
  licence?: (providerKey: string) => boolean;
  /** The provider's shared request budget, or null when it has none. Default:
   *  the process-wide budgets, EXCEPT when `fetchImpl` is injected (a test's
   *  fetch must not queue behind, or use up, the real process's turns). */
  budgets?: (providerKey: string) => ProviderBudget | null;
  /** The provider's one send lane (providers/aircraft/lane.ts), or null when it
   *  has none. Same default as `budgets`. */
  lanes?: (providerKey: string) => ProviderLane | null;
  /** how long a disc waits for its turn (default VIEWPORT_BUDGET_WAIT_MS) */
  budgetWaitMs?: number;
  /** the clock the budget's turns are counted on (default Date.now; a replay test injects virtual time) */
  now?: () => number;
  /** Called once per disc as it settles, centre disc first: true = it
   *  answered. The route uses it to answer with first rows instead of waiting
   *  for every disc (aircraftViewportFirst.ts). */
  onDisc?: (ok: boolean) => void;
}

export interface TiledFetchResult {
  aircraft: any[];
  /** Distinct provider labels that served discs this refresh. */
  sources: string[];
  /** Discs that actually returned data (<= plan.centers.length). */
  discsOk: number;
  errs: string[];
  /** discs left out only because no provider had a free turn in time (nothing failed) */
  noTurn: number;
}

/**
 * Fetch every disc in the plan through the provider chain.
 *
 * Disc #1 is fetched ALONE first (exactly the legacy chain walk) — if the
 * whole chain fails for it, the refresh throws (stale-beats-spinner in the
 * route takes over) and, crucially, the failing providers are already in
 * backoff BEFORE any fan-out, so an outage costs one chain walk, not N.
 * Discs 2..N then launch staggered `spacingMs` apart and run concurrently;
 * individual failures degrade coverage honestly instead of failing the
 * whole refresh.
 */
export async function fetchDiscs(plan: DiscPlan, deps: TiledFetchDeps): Promise<TiledFetchResult> {
  const {
    providers,
    headers = {},
    fetchImpl = fetch,
    backoffActive = () => false,
    backoffBump = () => {},
    backoffClear = () => {},
    spacingMs = DISC_SPACING_MS,
    timeoutMs = 12000,
    sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms)),
    governor = adsbLolGovernor,
    licence = (key: string) => licenceGate(key, "viewport", deps.env),
    budgets = deps.fetchImpl ? () => null : (key: string) => providerBudget(key),
    lanes = deps.fetchImpl ? () => null : (key: string) => providerLane(key),
    budgetWaitMs = VIEWPORT_BUDGET_WAIT_MS,
    now = Date.now,
    onDisc,
  } = deps;
  // adsb.lol's key goes to adsb.lol only
  const governedHeaders = { ...headers, ...adsbLolKeyHeader(deps.env) };
  const errs: string[] = [];
  const sources = new Set<string>();
  let noTurn = 0;

  // one time for all the discs of this view: a view opened later goes ahead of it
  const asked = now();
  async function oneDisc(c: DiscCenter, rank: number = TURN_ORDER.view): Promise<any[] | null> {
    let waited = false;
    for (const p of providers) {
      // the licence comes first: a provider commercial mode does not ask is
      // passed over before anything else is looked at, and nothing is sent
      if (!licence(p.key)) { errs.push(`${p.key} not asked in commercial mode (licence)`); continue; }
      const governed = p.key === GOVERNED_PROVIDER_KEY;
      // this path's own backoff, or the one every path to the provider keeps
      const lane = governed ? null : lanes(p.key);
      if (backoffActive(p.key) || lane?.heldUntil()) { errs.push(`${p.key} in backoff`); continue; }
      const gov = governed ? governor : null;
      // daily quota spent, or kept for the watched planes: the next provider, at once
      if (gov && !gov.admit("viewport", Date.now())) { errs.push(`${p.key} held by its daily quota`); continue; }
      // the provider's ONE budget, shared with every other path that asks it:
      // this disc takes the next free turn and waits for it. No turn within
      // the wait = the next provider, with nothing sent and no backoff bumped
      // (the provider did nothing wrong; we are simply at its ceiling).
      const budget = governed ? null : budgets(p.key);
      if (budget && !(await budget.acquire("viewport", budgetWaitMs, sleep, now, { rank, asked }))) {
        errs.push(`${p.key} has no free turn within ${Math.round(budgetWaitMs / 1000)} s (shared budget)`);
        waited = true;
        continue;
      }
      let statusNoted = false;
      try {
        gov?.noteRequest("fg", Date.now());
        const ask = () => fetchImpl(p.url(c.lat, c.lon, plan.radiusNm), {
          headers: governed ? governedHeaders : headers, signal: AbortSignal.timeout(timeoutMs),
        });
        const out = lane ? await lane.send("viewport", ask, budgetWaitMs) : { sent: true as const, res: await ask() };
        if (!out.sent) {
          // nothing went out, so nothing failed: the next provider
          errs.push(out.why === "held" ? `${p.key} in backoff` : `${p.key} has no free turn within ${Math.round(budgetWaitMs / 1000)} s (shared lane)`);
          continue;
        }
        const r = out.res;
        gov?.noteQuota(r.headers, Date.now(), r.status);
        if (!r.ok) {
          statusNoted = true;
          gov?.noteResult("fg", r.status, Date.now(), parseRetryAfter(r.headers?.get?.("retry-after") ?? null));
          throw new Error(`${p.key} ${r.status}`);
        }
        const raw: any = await r.json();
        statusNoted = true;
        gov?.noteResult("fg", 200, Date.now());
        backoffClear(p.key);
        sources.add(p.label);
        const mapped = mapPointAircraft(raw, p.arr, p.key);
        // fix bus: the global snapshot reuses this disc (never refetches it)
        publishFixes({
          provider: p.key, origin: "viewport", aircraft: mapped, fetchedAt: Date.now(),
          // adsb.fi sends `now` in seconds, the other two in ms (aircraftFixBus)
          upstreamNowMs: providerClockMs(raw?.now),
          disc: { lat: c.lat, lon: c.lon, radiusNm: plan.radiusNm },
        });
        return mapped;
      } catch (e: any) {
        if (!statusNoted) gov?.noteResult("fg", 0, Date.now()); // network error / timeout
        backoffBump(p.key, String(e?.message || e));
        const cause = e?.cause?.code || e?.cause?.message || "";
        errs.push(`${p.key}: ${e?.message}${cause ? ` (${cause})` : ""}`);
      }
    }
    if (waited) noTurn++;
    return null;
  }

  const first = await oneDisc(plan.centers[0], TURN_ORDER.first);
  onDisc?.(first != null);
  if (first == null) throw new Error(errs.join(" | ") || "all providers failed");

  const rest = await Promise.all(
    plan.centers.slice(1).map((c, i) =>
      (async () => {
        await sleep(spacingMs * (i + 1));
        const rows = await oneDisc(c);
        onDisc?.(rows != null);
        return rows;
      })()),
  );
  const ok = [first, ...rest].filter((x): x is any[] => x != null);
  return { aircraft: dedupeByHex(ok), sources: Array.from(sources), discsOk: ok.length, errs, noTurn };
}

export interface TilingCoverage {
  /** Discs that returned data this refresh. */
  discs: number;
  /** Discs a full cover of the requested bbox needs. */
  needed: number;
  /** The politeness cap (upstream point-queries per refresh). */
  cappedAt: number;
  /** True iff the WHOLE requested bbox was covered this refresh. */
  bboxCovered: boolean;
}

/**
 * The honest coverage half of the response envelope. Keeps the existing
 * client contract (`coverage: "full"|"partial"` + human `coverage_note`)
 * and adds structured `tiling` metadata so the layers panel can state true
 * coverage ("N discs / full viewport" or "viewport too large — central
 * region"). `legacyMode` preserves the old single-query note verbatim for
 * bbox-less callers.
 */
export function tilingEnvelope(plan: DiscPlan, discsOk: number, legacyMode: boolean): {
  coverage: "full" | "partial";
  coverage_note?: string;
  tiling: TilingCoverage;
} {
  const bboxCovered = plan.bboxCovered && discsOk >= plan.centers.length;
  let coverage_note: string | undefined;
  if (!plan.bboxCovered) {
    coverage_note = legacyMode
      ? `feed covers ~250nm around view center (viewport needs ~${plan.neededNm}nm) — zoom in for full coverage`
      : `viewport too large — showing central region (${plan.centers.length} of ${plan.needed} 250nm coverage discs; politeness cap ${plan.cappedAt} per refresh) — zoom in for full coverage`;
  } else if (discsOk < plan.centers.length) {
    coverage_note = `partial refresh: ${discsOk} of ${plan.centers.length} coverage discs answered — uncovered area retries next poll`;
  }
  return {
    coverage: bboxCovered ? "full" : "partial",
    ...(coverage_note ? { coverage_note } : {}),
    tiling: { discs: discsOk, needed: plan.needed, cappedAt: plan.cappedAt, bboxCovered },
  };
}
