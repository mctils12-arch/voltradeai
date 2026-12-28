// AIRPORT ARRIVALS, the airport card's side (2026-12-28; server/arrivalLog.ts): the board of one
// airport's landings, read from GET /api/data/airport-arrivals/kclt, and the plain geometry the
// field picture needs. Pure; pinned by landing.test.ts.

export interface Spread { n: number; p10: number; p25: number; p50: number; p75: number; p90: number }
export interface TaxiRow { runway: string; strip: string | null; landings: number; gate: Spread | null; ramp: Spread | null; side: Spread | null }
export interface ArrivalRow { hex: string; reg: string | null; type: string | null; callsign: string | null; runway: string; down_at: number; parked_at: number | null; place: string | null; taxi_min: number | null; estimate?: { words: string; at: number; late: number } | null }
export interface ArrivalsBoard {
  airport: string; name: string; at: number;
  runways: Array<{ id: string; lat: number; lon: number; heading: number; length_m: number }>;
  strips: Array<{ key: string; name: string; ends: string[] }>;
  taxi: TaxiRow[]; min_own: number;
  prior: { what: string; source: string; days: number; landings: number; from: string; to: string } | null;
  since: number | null; landings: number; landings_24h: number;
  landing_now: Array<{ runway: string; n: number }>;
  taxiing: ArrivalRow[]; recent: ArrivalRow[]; private_hidden: number;
  feed?: { enabled: boolean; off_reason: string | null; last_ok_at: number | null };
  honesty: string;
}
export const ARRIVAL_AIRPORTS: ReadonlySet<string> = new Set(["CLT", "KCLT"]);
export const ARRIVALS_REFRESH_MS = 20_000;

export function parseBoard(raw: unknown): ArrivalsBoard | null {
  const o = raw && typeof raw === "object" ? (raw as ArrivalsBoard) : null;
  return o && typeof o.airport === "string" && Array.isArray(o.runways) && Array.isArray(o.taxi) && Array.isArray(o.recent) && Array.isArray(o.taxiing) && Array.isArray(o.strips) ? o : null;
}

/** What one runway's bar shows: this log's own gate times once there are enough, else the recorded time to the terminal's side. */
export function shown(r: TaxiRow, minOwn: number): { to: "gate" | "side"; s: Spread } | null {
  if (r.gate && r.gate.n >= minOwn) return { to: "gate", s: r.gate };
  return r.side ? { to: "side", s: r.side } : null;
}

/** The runway rows, by landing direction, longest taxi first. */
export function byDirection(b: ArrivalsBoard): Array<{ words: string; rows: Array<{ row: TaxiRow; to: "gate" | "side"; s: Spread; strip: string }> }> {
  const north = (id: string) => { const h = b.runways.find((r) => r.id === id)?.heading ?? 0; return h > 270 || h < 90; };
  return [true, false].map((n) => ({
    words: n ? "Landing north" : "Landing south",
    rows: b.taxi.filter((r) => north(r.runway) === n).flatMap((row) => {
      const x = shown(row, b.min_own);
      return x ? [{ row, ...x, strip: b.strips.find((s) => s.key === row.strip)?.name ?? "" }] : [];
    }).sort((a, c) => c.s.p50 - a.s.p50),
  })).filter((g) => g.rows.length);
}

/** lat/lon → picture units, north up, true proportions, fitted to `w` wide with `pad` around the runways */
export function fieldFit(b: ArrivalsBoard, w: number, pad: number): { h: number; at: (lat: number, lon: number) => [number, number] } {
  const la = b.runways.map((r) => r.lat), lo = b.runways.map((r) => r.lon);
  const k = Math.cos((la[0] * Math.PI) / 180);
  const x0 = Math.min(...lo), x1 = Math.max(...lo), y0 = Math.min(...la), y1 = Math.max(...la);
  const s = (w - 2 * pad) / ((x1 - x0) * k);
  return { h: Math.round((y1 - y0) * s + 2 * pad), at: (lat, lon) => [pad + (lon - x0) * k * s, pad + (y1 - lat) * s] };
}
export const niceMax = (m: number): number => { for (const t of [4, 6, 8, 10, 15, 20, 30, 45, 60]) if (m <= t) return t; return Math.ceil(m / 30) * 30; };

/** has the airport's feed answered lately? A silent feed must not read as an empty runway. */
export const FEED_STALE_MS = 10 * 60_000;
/** The row's first line; null = nothing has been heard yet, so the row stays out of sight. */
export function headline(b: ArrivalsBoard, now: number, ago: (ms: number) => string): string | null {
  if (!b.landings && !b.landings_24h && !b.landing_now.length) return null;
  if (b.landing_now.length) return `Landing now on ${b.landing_now.map((x) => x.runway).join(" and ")}`;
  const last = b.recent[0]?.down_at ?? null, ok = b.feed?.last_ok_at ?? null;
  if (b.feed && (ok == null || now - ok > FEED_STALE_MS)) return last ? `Last landing heard ${ago(now - last)}` : "Landings not read just now";
  return "No landing in the last hour";
}
