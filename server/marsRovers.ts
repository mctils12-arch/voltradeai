/**
 * marsRovers.ts - where NASA last reported Perseverance and Curiosity.
 * mars.nasa.gov/mmgis-maps: the rover teams' own map data, NASA/JPL-Caltech, free to use, no key. It answers no
 * other site's page, so this server asks for it.
 *
 * Read only when somebody goes to Mars, at most every 6 hours, kept in memory as six numbers a rover. RAW: NASA's
 * own place, direction and distance; the date is worked out from the Martian day. No archive, no guess at where a
 * rover drove since. An answer that cannot be right (off its crater, a day in the future) is refused and the last
 * good one stays.
 */

export interface RoverPlace { lat: number; lon: number; /** degrees east of north */ yaw: number | null; sol: number; /** the Earth day of that sol */ date: string; drivenKm: number | null }
export interface RoverPlaces { perseverance: RoverPlace | null; curiosity: RoverPlace | null; error: string | null }
export type RoverId = "perseverance" | "curiosity";

const DIR = "https://mars.nasa.gov/mmgis-maps";
/** where each came down and when, to know a wrong answer from a drive and a Martian day from an Earth one. */
export const ROVERS: Record<RoverId, { url: string; lat: number; lon: number; landedMs: number }> = {
  perseverance: { url: `${DIR}/M20/Layers/json/M20_waypoints_current.json`, lat: 18.44, lon: 77.45, landedMs: Date.UTC(2021, 1, 18, 20, 43, 49) },
  curiosity: { url: `${DIR}/MSL/Layers/json/MSL_waypoints_current.json`, lat: -4.59, lon: 137.44, landedMs: Date.UTC(2012, 7, 6, 5, 17, 57) },
};
export const ASK_EVERY_MS = 6 * 3_600_000;
export const AFTER_A_FAILURE_MS = 10 * 60_000;
const SOL_MS = 88_775_244, MARS_KM_A_DEGREE = 59.27, STRAYED_KM = 100;

const num = (v: unknown): number | null => (typeof v === "number" || (typeof v === "string" && v.trim() !== "")) && Number.isFinite(Number(v)) ? Number(v) : null;

/** NASA's answer to the rover's newest place, or why it is no good. */
export function parseRoverPlace(id: RoverId, json: unknown, nowMs: number): RoverPlace | string {
  const home = ROVERS[id];
  let best: Record<string, unknown> | null = null;
  for (const f of (json as { features?: unknown[] } | null)?.features ?? []) {
    const p = (f as { properties?: Record<string, unknown> } | null)?.properties, sol = num(p?.sol);
    if (p && sol !== null && (!best || sol >= num(best.sol)!)) best = p;
  }
  const lat = num(best?.lat), lon = num(best?.lon), sol = num(best?.sol), km = num(best?.dist_km);
  if (lat === null || lon === null || sol === null) return "no place in NASA's answer";
  const off = Math.hypot(lat - home.lat, (lon - home.lon) * Math.cos((home.lat * Math.PI) / 180)) * MARS_KM_A_DEGREE;
  if (off > STRAYED_KM) return `a place ${Math.round(off)} km from where it landed`;
  const at = home.landedMs + sol * SOL_MS;
  if (sol < 0 || at > nowMs + 2 * 86_400_000) return `Martian day ${sol}, which has not come yet`;
  const yaw = num(best!.yaw);
  return { lat, lon, yaw: yaw === null ? null : +(((yaw % 360) + 360) % 360).toFixed(2), sol, date: new Date(at).toISOString().slice(0, 10), drivenKm: km !== null && km > 0 && km < 1000 ? km : null };
}

type FetchLike = (url: string, init?: { signal?: AbortSignal; headers?: Record<string, string> }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export function createMarsRovers(fetchImpl: FetchLike, now: () => number = Date.now) {
  let held: RoverPlaces = { perseverance: null, curiosity: null, error: null }, triedAt = -Infinity, inFlight: Promise<RoverPlaces> | null = null;
  async function one(id: RoverId): Promise<RoverPlace | string> {
    try {
      const r = await fetchImpl(ROVERS[id].url, { signal: AbortSignal.timeout(15_000), headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" } });
      return r.ok ? parseRoverPlace(id, await r.json(), now()) : `NASA answered ${r.status}`;
    } catch (e) { return e instanceof Error ? e.message : String(e); }
  }
  return function read(): Promise<RoverPlaces> {
    if (inFlight) return inFlight;
    if (now() - triedAt < (held.error ? AFTER_A_FAILURE_MS : ASK_EVERY_MS)) return Promise.resolve(held);
    triedAt = now();
    inFlight = Promise.all([one("perseverance"), one("curiosity")]).then(([p, c]) => {
      const wrong = [typeof p === "string" ? `Perseverance: ${p}` : "", typeof c === "string" ? `Curiosity: ${c}` : ""].filter(Boolean);
      held = { perseverance: typeof p === "string" ? held.perseverance : p, curiosity: typeof c === "string" ? held.curiosity : c, error: wrong.join("; ") || null };
      inFlight = null;
      return held;
    });
    return inFlight;
  };
}
