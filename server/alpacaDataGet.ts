// alpacaDataGet.ts — one checked GET against Alpaca's MARKET DATA host, and a
// stock's close on a past session. Reads only: no trading host, no other verb.
// The past close lives here, away from the snapshot reads, because the two take
// different feeds (alpacaFeed.ts: "delayed_sip" is HTTP 400 on daily bars).
import { alpacaErrorBody, resolveHistoricalBarsFeed } from "./alpacaFeed";

export const DATA_HOST = "https://data.alpaca.markets";
export const GET_TIMEOUT_MS = 20_000;
export type GetFn = (url: string, init?: { headers?: Record<string, string>; signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

/** A JSON object, or {} for anything else. */
export const obj = (v: unknown): Record<string, unknown> => (v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});

/** The body of a good answer; throws Alpaca's own message on an error answer. */
export async function alpacaDataGet(url: string, env: NodeJS.ProcessEnv, get: GetFn): Promise<Record<string, unknown>> {
  const r = await get(url, { headers: { "APCA-API-KEY-ID": env.ALPACA_KEY || "", "APCA-API-SECRET-KEY": env.ALPACA_SECRET || "" }, signal: AbortSignal.timeout(GET_TIMEOUT_MS) });
  const body = await r.json();
  const err = alpacaErrorBody(r.status, body);
  if (err) throw new Error(`alpaca market data: ${err}`);
  return obj(body);
}

/** One stock's unadjusted close on a PAST session; null when there is no bar. */
export async function fetchPastClose(symbol: string, day: string, env: NodeJS.ProcessEnv, get: GetFn): Promise<number | null> {
  const feed = encodeURIComponent(resolveHistoricalBarsFeed(env.ALPACA_DATA_FEED));
  const b = await alpacaDataGet(`${DATA_HOST}/v2/stocks/bars?symbols=${encodeURIComponent(symbol)}&timeframe=1Day&start=${day}&end=${day}&adjustment=raw&feed=${feed}`, env, get);
  const bars = obj(b.bars)[symbol];
  const px = Array.isArray(bars) && bars.length ? Number(obj(bars[0]).c ?? NaN) : NaN;
  return px > 0 ? px : null;
}
