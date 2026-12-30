// useChart: the chart's own reads and its saved choices.
import { useCallback, useState } from "react";
import { useQueries, useQuery } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay } from "@/lib/queryClient";
import { askFrom, SETS, toSeries, type Bar, type MarkKind, type Series, type SetKey } from "./series";
import type { Style } from "./paint";

const WAIT_MS = 25_000;
const read = async <T,>(url: string): Promise<T> => (await apiRequest("GET", url, undefined, { timeoutMs: WAIT_MS })).json() as Promise<T>;

/** One set of price bars. Owner only on the server, which is what our market data licence allows. */
const barsQuery = (sym: string, set: SetKey, on: boolean) => ({
  queryKey: ["/api/bot/bars", "stock-chart", sym, set], enabled: on, staleTime: set === "min" ? 50_000 : 5 * 60_000,
  retry: retryTransient, retryDelay: transientRetryDelay, refetchInterval: set === "min" ? 60_000 : (q: { state: { status: string } }) => (q.state.status === "error" ? 60_000 : false) as number | false,
  queryFn: async (): Promise<Series> => {
    const s = SETS[set];
    const body = await read<{ bars?: Bar[]; error?: string }>(`/api/bot/bars/${encodeURIComponent(sym)}?timeframe=${s.tf}&limit=${s.limit}&start=${askFrom(set, Date.now())}`);
    if (body.error) throw new Error(body.error);
    return toSeries(body.bars ?? [], set);
  },
});
export const useSet = (sym: string, set: SetKey, on: boolean) => useQuery(barsQuery(sym, set, on));
export const useCompare = (syms: readonly string[], set: SetKey) => useQueries({ queries: syms.map((s) => barsQuery(s, set, true)) });

export interface DatesReply { dividends?: Array<{ day: string; amount: number }>; reports?: Array<{ day: string; url?: string }> }
/** Report and dividend days. Asked for only once the longer prices are there to mark. */
export const useDates = (sym: string, on: boolean) => useQuery<DatesReply>({
  queryKey: ["/api/bot/chart-dates", sym], enabled: on, staleTime: 6 * 3_600_000, retry: false, queryFn: () => read(`/api/bot/chart-dates/${encodeURIComponent(sym)}`),
});
export interface ShutdownsReply { from?: string | null; through?: string | null; reading?: boolean; runs?: Array<{ unit: string; from: string; to: string }> }
export const useShutdowns = (units: readonly string[], on: boolean) => useQuery<ShutdownsReply>({
  queryKey: ["/api/data/nrc-reactor-status/shutdowns", ...units], enabled: on && units.length > 0, staleTime: 6 * 3_600_000, retry: false,
  refetchInterval: (q) => (q.state.data?.reading ? 15_000 : false), // older years are still coming in
  queryFn: () => read(`/api/data/nrc-reactor-status/shutdowns?${units.map((u) => `unit=${encodeURIComponent(u)}`).join("&")}`),
});

export type LineKey = "a20" | "a50" | "a200" | "vwap";
export interface Choices { style: Style; volume: boolean; lines: LineKey[]; rsi: boolean; macd: boolean; compare: string[]; marks: MarkKind[] }
export const SIMPLE: Choices = { style: "area", volume: true, lines: [], rsi: false, macd: false, compare: [], marks: [] };
export const SYMBOL = /^[A-Z][A-Z0-9.]{0,7}$/;
export const MOST_COMPARED = 3;
const KEY = "vt-stock-chart";
const some = <T extends string>(v: unknown, ok: readonly T[], fb: T[]): T[] => (Array.isArray(v) ? ok.filter((k) => v.includes(k)) : fb);
/** What was saved, with anything unknown dropped. */
export function readChoices(raw: string | null): Choices {
  try {
    const c = JSON.parse(raw ?? "") as Partial<Record<keyof Choices, unknown>>;
    if (!c || typeof c !== "object") return SIMPLE;
    return {
      style: (["area", "line", "candles", "bars"] as const).find((s) => s === c.style) ?? SIMPLE.style, volume: c.volume !== false, rsi: c.rsi === true, macd: c.macd === true,
      lines: some(c.lines, ["a20", "a50", "a200", "vwap"], []), marks: some(c.marks, ["report", "dividend", "insider", "plant"], SIMPLE.marks),
      compare: Array.isArray(c.compare) ? c.compare.filter((x): x is string => typeof x === "string" && SYMBOL.test(x)).slice(0, MOST_COMPARED) : [],
    };
  } catch { return SIMPLE; }
}
/** Another page sends stocks to the chart: they take the place of the ones compared before. */
export function compareWith(tickers: readonly string[]): void {
  try { localStorage.setItem(KEY, JSON.stringify({ ...readChoices(localStorage.getItem(KEY)), compare: tickers.slice(0, MOST_COMPARED) })); } catch { return; } // a private window: the page opens without them
}
export function useChoices(): [Choices, (next: Partial<Choices>) => void] {
  const [c, set] = useState<Choices>(() => { try { return readChoices(localStorage.getItem(KEY)); } catch { return SIMPLE; } });
  const change = useCallback((next: Partial<Choices>) => set((was) => {
    const now = { ...was, ...next };
    try { localStorage.setItem(KEY, JSON.stringify(now)); } catch { return now; } // a private window: the choice lasts for this visit
    return now;
  }), []);
  return [c, change];
}
