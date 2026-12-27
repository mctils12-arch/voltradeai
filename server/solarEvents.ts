/**
 * solarEvents.ts — what the Sun has thrown off lately and where it is heading:
 * solar flares, coronal mass ejections (CMEs, "eruptions") and the numbered
 * sunspot regions they come from, for the space view (Mike, July 2026: "the
 * space weather data rendered over the space/solar-system view — planets and
 * storms at true relative positions").
 *
 * RAW overlay (RAW OVERLAYS vs SIGNALS): published records, shown as published.
 *
 * SOURCES, both US government, no key:
 *  · NASA CCMC DONKI (ccmc.gsfc.nasa.gov/DONKI/WS/get/{CME,FLR}), entered by
 *    NASA's Moon to Mars Space Weather Analysis Office. The address moved from
 *    kauai.ccmc.gsfc.nasa.gov on 2026-09-30. Date range is capped at 60 days.
 *    CME longitudes are Stonyhurst, POSITIVE WEST (checked 2026-12-27: source
 *    location S10W60 carries longitude 60).
 *  · NOAA SWPC json/solar_regions.json: the day's sunspot regions. Its
 *    longitude is POSITIVE EAST (N17E04 carries 4), so only the Carrington
 *    longitude is passed on; the client turns it with the Sun.
 *
 * ON DEMAND, not polled: the space view is the only reader, so an answer is
 * fetched when somebody asks and kept for TTL_MS. A failed refresh serves the
 * last answer with its age and the error (Law V: never blank, never silent).
 *
 * No trading imports (SPINOUT-READY DATA LAYER).
 */

const DONKI = "https://ccmc.gsfc.nasa.gov/DONKI/WS/get";
const REGIONS_URL = "https://services.swpc.noaa.gov/json/solar_regions.json";

export const TTL_MS = 15 * 60_000;
/** after a failure, wait this long before asking the source again */
export const RETRY_MS = 2 * 60_000;
/** a 400 km/s eruption needs about 4 days to reach 1 AU and 8 to pass Mars */
export const SUN_WINDOW_DAYS = 8;
export const MAX_CMES = 60;
export const MAX_FLARES = 40;
export const MAX_REGIONS = 30;

export interface CmeArrival { place: string; at: string }
export interface CmeRec {
  id: string;
  /** first seen leaving the Sun */
  start: string;
  /** when the front passed 21.5 solar radii, the height NASA times it at */
  at21_5: string;
  /** degrees, Stonyhurst: north and WEST positive */
  lat: number;
  lon: number;
  halfAngle: number;
  speedKms: number;
  source: string | null;
  region: number | null;
  link: string | null;
  /** NASA's own model run (WSA-ENLIL+Cone), null when it was not run */
  nasa: { earthAt: string | null; glancing: boolean; kpMax: number | null; arrivals: CmeArrival[] } | null;
}
export interface FlareRec {
  id: string; begin: string; peak: string | null; end: string | null;
  cls: string; source: string | null; region: number | null; link: string | null;
}
export interface SunRegion {
  region: number; date: string; lat: number; carrLon: number; where: string | null;
  area: number | null; spots: number | null; mProb: number | null; xProb: number | null;
}

const num = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);
const iso = (v: unknown): string | null => {
  const s = str(v);
  return s && Number.isFinite(Date.parse(s)) ? new Date(Date.parse(s)).toISOString() : null;
};
type Row = Record<string, unknown>;
const row = (v: unknown): Row => (typeof v === "object" && v !== null ? (v as Row) : {});
const rows = (v: unknown): Row[] => (Array.isArray(v) ? v.map(row) : []);
/** links go to the page: only the source's own site is passed on */
const nasaLink = (v: unknown): string | null => {
  const s = str(v);
  return s && s.startsWith("https://ccmc.gsfc.nasa.gov/DONKI/") ? s : null;
};

/** One row per eruption: NASA's "most accurate" analysis, else none. */
export function parseCmes(json: unknown): CmeRec[] {
  const out: CmeRec[] = [];
  for (const c of rows(json)) {
    const id = str(c.activityID);
    const start = iso(c.startTime);
    if (!id || !start) continue;
    // one eruption can carry two "most accurate" rows (the shock and the
    // cloud behind it): the fastest is the leading front
    const a = rows(c.cmeAnalyses)
      .filter((x) => x.isMostAccurate === true)
      .sort((x, y) => (num(y.speed) ?? 0) - (num(x.speed) ?? 0))[0];
    const at21_5 = iso(a?.time21_5);
    const lat = num(a?.latitude), lon = num(a?.longitude);
    const halfAngle = num(a?.halfAngle), speedKms = num(a?.speed);
    // a missing direction or speed leaves nothing honest to draw
    if (!a || !at21_5 || lat === null || lon === null || !halfAngle || !speedKms) continue;
    if (Math.abs(lat) > 90 || Math.abs(lon) > 180 || halfAngle <= 0 || halfAngle > 90 || speedKms <= 0 || speedKms > 5000) continue;
    const done = (r: Row): number => Date.parse(str(r.modelCompletionTime) ?? "") || 0;
    const run = rows(a.enlilList).sort((x, y) => done(y) - done(x))[0];
    const kps = run ? [run.kp_18, run.kp_90, run.kp_135, run.kp_180].map(num).filter((k): k is number => k !== null) : [];
    out.push({
      id, start, at21_5, lat, lon, halfAngle, speedKms,
      source: str(c.sourceLocation), region: num(c.activeRegionNum), link: nasaLink(c.link),
      nasa: run ? {
        earthAt: iso(run.estimatedShockArrivalTime),
        glancing: run.isEarthGB === true,
        kpMax: kps.length ? Math.max(...kps) : null,
        arrivals: rows(run.impactList)
          .map((i) => ({ place: str(i.location), at: iso(i.arrivalTime) }))
          .filter((i): i is CmeArrival => !!i.place && !!i.at).slice(0, 12),
      } : null,
    });
  }
  return out.sort((x, y) => Date.parse(y.at21_5) - Date.parse(x.at21_5)).slice(0, MAX_CMES);
}

export function parseFlares(json: unknown): FlareRec[] {
  const out: FlareRec[] = [];
  for (const f of rows(json)) {
    const id = str(f.flrID), begin = iso(f.beginTime), cls = str(f.classType);
    if (!id || !begin || !cls || !/^[ABCMX]\d/.test(cls)) continue;
    out.push({
      id, begin, peak: iso(f.peakTime), end: iso(f.endTime), cls,
      source: str(f.sourceLocation), region: num(f.activeRegionNum), link: nasaLink(f.link),
    });
  }
  return out.sort((x, y) => Date.parse(y.begin) - Date.parse(x.begin)).slice(0, MAX_FLARES);
}

/** The newest day's regions that still have spots (a decayed plage has no area). */
export function parseRegions(json: unknown): SunRegion[] {
  const dated = rows(json).filter((r) => str(r.observed_date));
  const newest = dated.reduce((m, r) => { const d = str(r.observed_date)!; return d > m ? d : m; }, "");
  const out: SunRegion[] = [];
  for (const r of dated) {
    if (r.observed_date !== newest) continue;
    const region = num(r.region), lat = num(r.latitude), carrLon = num(r.carrington_longitude), area = num(r.area);
    if (region === null || lat === null || carrLon === null || area === null || area <= 0) continue;
    out.push({
      region, date: newest, lat, carrLon, where: str(r.location), area, spots: num(r.number_spots),
      mProb: num(r.m_flare_probability), xProb: num(r.x_flare_probability),
    });
  }
  return out.slice(0, MAX_REGIONS);
}

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

export interface SolarEvents {
  cmes: CmeRec[]; flares: FlareRec[]; regions: SunRegion[];
  /** when each part was last read from its source (ms); null = never */
  at: { cmes: number | null; flares: number | null; regions: number | null };
  errors: string[];
}

const day = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

/** Reads the three lists; a part that fails keeps `prev`'s rows and their age. */
export async function fetchSolarEvents(fetchImpl: FetchFn, nowMs: number, prev: SolarEvents | null): Promise<SolarEvents> {
  const range = `startDate=${day(nowMs - SUN_WINDOW_DAYS * 86_400_000)}&endDate=${day(nowMs)}`;
  const get = async (name: string, url: string): Promise<unknown> => {
    const r = await fetchImpl(url, { headers: { "User-Agent": "voltradeai-datacore/1.0" }, signal: AbortSignal.timeout(20_000) });
    if (!r.ok) throw new Error(`${name} -> ${r.status}`);
    const body = await r.text();
    // DONKI answers an empty range with an empty body, not []
    return body.trim() ? JSON.parse(body) : [];
  };
  const [c, f, s] = await Promise.allSettled([
    get("eruptions", `${DONKI}/CME?${range}`), get("flares", `${DONKI}/FLR?${range}`), get("sunspot regions", REGIONS_URL),
  ]);
  const errors: string[] = [];
  const part = <T,>(r: PromiseSettledResult<unknown>, parse: (j: unknown) => T[], old: T[] | undefined, oldAt: number | null | undefined): [T[], number | null] => {
    if (r.status === "fulfilled" && Array.isArray(r.value)) return [parse(r.value), nowMs];
    errors.push(r.status === "rejected" ? r.reason instanceof Error ? r.reason.message : String(r.reason) : "the source did not answer with a list");
    return [old ?? [], oldAt ?? null];
  };
  const [cmes, cAt] = part(c, parseCmes, prev?.cmes, prev?.at.cmes);
  const [flares, fAt] = part(f, parseFlares, prev?.flares, prev?.at.flares);
  const [regions, rAt] = part(s, parseRegions, prev?.regions, prev?.at.regions);
  return { cmes, flares, regions, at: { cmes: cAt, flares: fAt, regions: rAt }, errors };
}

export function createSolarEventsReader(fetchImpl: FetchFn = fetch, now: () => number = Date.now) {
  let last: SolarEvents | null = null;
  let triedAt = 0;
  let inFlight: Promise<SolarEvents> | null = null;
  const refresh = (): Promise<SolarEvents> => {
    inFlight ??= fetchSolarEvents(fetchImpl, now(), last)
      .then((r) => {
        for (const e of r.errors) console.warn(`[solarEvents] ${e}`);
        last = r;
        return r;
      })
      .finally(() => { triedAt = now(); inFlight = null; });
    return inFlight;
  };
  return {
    /** The last answer at once when there is one (refreshed behind it when old); the first caller waits. */
    async read(): Promise<SolarEvents> {
      const due = now() - triedAt >= (last && !last.errors.length ? TTL_MS : RETRY_MS);
      if (!last) return due || inFlight ? refresh() : { cmes: [], flares: [], regions: [], at: { cmes: null, flares: null, regions: null }, errors: ["the last read failed; the next one is minutes away"] };
      if (due) void refresh();
      return last;
    },
  };
}
