/**
 * entsoe.ts — what the three ENTSO-E readers (euLoad, euGenerationMix,
 * euDayAheadPrices) share: one bounded retry, and the platform's
 * variable-sized-block curve.
 *
 * RETRY. The platform answers a share of requests with "http 599" or not at
 * all within 30 s (production 2026-12-26/27: 1 to 9 zones on most sweeps, a
 * different set each time), and a zone that failed then waited 2 h for the
 * next sweep. Those two cases are asked ONCE more. A 4xx is an answer, not an
 * outage, and is never repeated. Worst case is 2x a sweep's 7-17 calls against
 * a published limit of 400 a minute.
 *
 * CURVE. A TimeSeries with <curveType>A03</curveType> lists a point only when
 * the value CHANGES: a missing position holds the value before it until the
 * next listed position or the period's end. Read as listed, a constant fuel
 * looked days old on its first point. A01 (or no curveType) lists every
 * position, so a gap there is a real gap and stays one.
 */

export type EntsoeFetch = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

const HEADERS = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };
export const ENTSOE_TIMEOUT_MS = 30_000;
export const ENTSOE_RETRY_WAIT_MS = 3_000;

/** One GET with one retry on a 5xx or a request that never answered. The
 *  second outcome stands: its status is returned, its error is thrown. */
export async function entsoeGet(url: string, fetchImpl: EntsoeFetch, retryWaitMs = ENTSOE_RETRY_WAIT_MS):
    Promise<{ ok: boolean; status: number; body: string }> {
  const once = async () => {
    const r = await fetchImpl(url, { headers: HEADERS, signal: AbortSignal.timeout(ENTSOE_TIMEOUT_MS) });
    return { ok: r.ok, status: r.status, body: await r.text() };
  };
  // null = no answer at all: asked once more below, and that error is the one reported
  const first = await once().catch(() => null);
  if (first && (first.ok || first.status < 500)) return first;
  if (retryWaitMs > 0) await new Promise((r) => setTimeout(r, retryWaitMs));
  return once();
}

/** (position, value) as listed -> every position the document states. Positions
 *  are 1-based; `positions` is how many the period spans. Only an A03 curve is
 *  filled, only forward from a listed value, and never past the period's end. */
export function expandCurve<T>(points: { pos: number; v: T }[], curveType: string | null, positions: number): { pos: number; v: T }[] {
  if (curveType !== "A03" || !points.length || !Number.isFinite(positions)) return points;
  const sorted = [...points].sort((a, b) => a.pos - b.pos);
  const out: { pos: number; v: T }[] = [];
  sorted.forEach((p, i) => {
    const until = i + 1 < sorted.length ? sorted[i + 1].pos - 1 : Math.max(p.pos, positions);
    for (let pos = p.pos; pos <= until; pos++) out.push({ pos, v: p.v });
  });
  return out;
}
