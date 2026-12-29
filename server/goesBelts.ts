/**
 * goesBelts.ts - how full the Earth's outer radiation belt is today: the
 * electrons over 2 MeV that NOAA's primary GOES satellite counts at 35,786 km.
 * services.swpc.noaa.gov: US government work, public domain, no key.
 *
 * Read only when somebody has the layer on, at most every 10 minutes, kept in
 * memory as four numbers. RAW: NOAA's own reading, averaged over the feed's
 * last day (the count swings between day and night side, so one value says
 * little). No archive, no forecast.
 */

export const GOES_ELECTRONS_URL = "https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-1-day.json";
export const TTL_MS = 10 * 60_000;
export const RETRY_MS = 60_000;

export interface BeltReading { electrons: number | null; latest: number | null; at: string | null; satellite: number | null; samples: number; error: string | null }
const NONE: BeltReading = { electrons: null, latest: null, at: null, satellite: null, samples: 0, error: null };

/** NOAA's list to one day's mean and the newest value; rows without a real count are left out. */
export function parseGoesElectrons(json: unknown): BeltReading {
  let sum = 0, n = 0, latest: number | null = null, at = "", satellite: number | null = null;
  for (const r of Array.isArray(json) ? (json as Array<Record<string, unknown>>) : []) {
    const flux = Number(r?.flux), t = r?.time_tag;
    if (r?.energy !== ">=2 MeV" || r?.flux == null || typeof t !== "string" || !Number.isFinite(flux) || flux < 0) continue;
    sum += flux; n++;
    if (t > at) { at = t; latest = flux; satellite = Number.isFinite(Number(r.satellite)) ? Number(r.satellite) : null; }
  }
  return n ? { electrons: +(sum / n).toFixed(1), latest: +latest!.toFixed(1), at, satellite, samples: n, error: null } : { ...NONE, error: "no electron counts in NOAA's answer" };
}

type FetchLike = (url: string, init?: { signal?: AbortSignal; headers?: Record<string, string> }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export function createGoesBelts(fetchImpl: FetchLike, now: () => number = Date.now) {
  let held: BeltReading = NONE, triedAt = -Infinity, inFlight: Promise<BeltReading> | null = null;
  return function read(): Promise<BeltReading> {
    if (inFlight) return inFlight;
    if (now() - triedAt < (held.error ? RETRY_MS : TTL_MS)) return Promise.resolve(held);
    triedAt = now();
    inFlight = (async () => {
      try {
        const r = await fetchImpl(GOES_ELECTRONS_URL, { signal: AbortSignal.timeout(15_000), headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" } });
        if (!r.ok) throw new Error(`NOAA answered ${r.status}`);
        const got = parseGoesElectrons(await r.json());
        held = got.electrons === null && held.electrons !== null ? { ...held, error: got.error } : got;
      } catch (e) {
        held = { ...held, error: e instanceof Error ? e.message : String(e) }; // the last good reading, with its own time
      } finally { inFlight = null; }
      return held;
    })();
    return inFlight;
  };
}
