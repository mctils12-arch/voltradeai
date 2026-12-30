// useStock: the stock page's reads. One company record per request, each with its own state, so a
// slow or failed source empties its own part of the page and nothing else.
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay } from "@/lib/queryClient";
import { useAnalyze, type AnalyzeData } from "@/pages/analyze";
import type { PlantReactorStatus } from "@/lib/nrcReactorStatus";
import type { CompanyPayload } from "@/lib/fundamentalsView";
import {
  expectedMoves, fleetOf, insidersOf, leadMove, nextReport, sitesOf, statementsOf, whatToKnow,
  type AlertPlants, type GraphReply, type Headline, type InsiderFiling,
} from "./facts";

const WAIT_MS = 25_000; // every loading state on the page ends within 30 seconds
export async function read<T>(url: string): Promise<T> {
  return (await apiRequest("GET", url, undefined, { timeoutMs: WAIT_MS })).json() as Promise<T>;
}
/** A source still filling after a restart says so, and one that failed is asked again a minute later. */
const again = (q: { state: { data?: unknown; status: string } }): number | false =>
  (q.state.data as { warming_up?: boolean } | undefined)?.warming_up ? 15_000 : q.state.status === "error" ? 60_000 : false;
export const steady = { retry: retryTransient, retryDelay: transientRetryDelay, staleTime: 5 * 60_000, refetchInterval: again };

/** what is on record around one company or place; no record is an answer, not a failure */
export const graphQuery = (entity: string) => ({
  queryKey: ["/api/data/graph", entity], ...steady,
  queryFn: async (): Promise<GraphReply> => {
    try { return await read<GraphReply>(`/api/data/graph?entity=${encodeURIComponent(entity)}&hops=1`); }
    catch (e) { if (String(e).includes("404")) return { nodes: [], edges: [] }; throw e; }
  },
});
export const useReactors = (on: boolean) => useQuery<{ date?: string; plants?: PlantReactorStatus[]; warming_up?: boolean }>({
  queryKey: ["/api/data/nrc-reactor-status"], queryFn: () => read("/api/data/nrc-reactor-status"), enabled: on, ...steady,
});
export const useWarnings = (on: boolean) => useQuery<{ alerts?: AlertPlants[]; warming_up?: boolean }>({
  queryKey: ["/api/data/plants-under-alerts"], queryFn: () => read("/api/data/plants-under-alerts"), enabled: on, ...steady,
});
export const useInsiders = () => useQuery<{ filings?: InsiderFiling[]; warming_up?: boolean }>({
  queryKey: ["/api/data/insider"], queryFn: () => read("/api/data/insider"), ...steady,
});
export interface Snap { latestTrade?: { p?: number }; dailyBar?: { c?: number }; prevDailyBar?: { c?: number } }
export const lastPrice = (s: Snap | undefined): number | null => s?.latestTrade?.p ?? s?.dailyBar?.c ?? null;
/** The last prices of a few stocks in one request. Callers pass the owner's flag: the market data plan is for personal use. */
export function usePrices(tickers: readonly string[], on: boolean) {
  return useQuery<Record<string, Snap>>({
    queryKey: ["/api/market/snapshots", "today", tickers.join(",")], enabled: on && tickers.length > 0, staleTime: 30_000, refetchInterval: 60_000, retry: 1,
    queryFn: () => read(`/api/market/snapshots?symbols=${encodeURIComponent(tickers.join(","))}`),
  });
}
export function useList(on: boolean) {
  return useQuery<{ tickers: string[] }>({ queryKey: ["/api/watchlist"], queryFn: async () => (await apiRequest("GET", "/api/watchlist")).json(), enabled: on, staleTime: 60_000, retry: 1 });
}

export function useStock(sym: string, showPrices: boolean) {
  const analysis = useAnalyze(sym, { enabled: showPrices });
  const graph = useQuery<GraphReply>(graphQuery(`company:${sym}`));
  const hasSites = !!graph.data?.edges?.some((e) => e.type === "operates" && e.from === `company:${sym}`);
  const reactors = useReactors(hasSites), alerts = useWarnings(hasSites), latest = useInsiders();
  const facts = useQuery<CompanyPayload>({
    queryKey: ["/api/data/xbrl-fundamentals/company", sym], ...steady,
    queryFn: async () => {
      try { return await read<CompanyPayload>(`/api/data/xbrl-fundamentals/company?q=${encodeURIComponent(sym)}`); }
      catch (e) { if (String(e).includes("404")) return { cik: 0, name: null, loc: null, ticker: null, facts: [] }; throw e; }
    },
  });
  const news = useQuery<{ results?: Array<{ title: string; article_url: string; published_utc: string; publisher?: { name?: string } }> }>({
    queryKey: ["/api/market/news", sym], queryFn: () => read(`/api/market/news?ticker=${encodeURIComponent(sym)}`), enabled: showPrices, ...steady,
  });

  const d: AnalyzeData | undefined = analysis.data && !analysis.data.error ? analysis.data : undefined;
  return useMemo(() => {
    const nowMs = Date.now();
    const sites = sitesOf(sym, graph.data, reactors.data?.plants ?? [], alerts.data?.alerts ?? []);
    const insiders = insidersOf(sym, graph.data, latest.data?.filings ?? []);
    const report = nextReport(d, nowMs), moves = expectedMoves(d?.vol_surface, d?.spot), move = leadMove(moves, report);
    const headlines: Headline[] = (news.data?.results ?? []).filter((n) => n.title && /^https:\/\//.test(n.article_url))
      .map((n) => ({ title: n.title, url: n.article_url, at: n.published_utc, source: sourceName(n.publisher?.name) }));
    const avgMove = d?.earnings_intel?.avg_move_pct ?? null;
    return {
      nowMs, d, sites, fleet: fleetOf(sites), insiders, report, moves, move, headlines, avgMove, statements: statementsOf(facts.data?.facts ?? []), company: facts.data,
      reactorDay: reactors.data?.date ?? null,
      notes: whatToKnow({ nowMs, sites, reactorDay: reactors.data?.date ?? null, insiders, report, avgMove, move, headlines }),
      /** still waiting for something the notes are made from */
      reading: graph.isLoading || !!graph.data?.warming_up || (hasSites && (reactors.isLoading || alerts.isLoading)),
      failed: { price: analysis.isError || !!analysis.data?.error, graph: graph.isError, facts: facts.isError, news: news.isError },
      loading: { price: analysis.isLoading, graph: graph.isLoading || !!graph.data?.warming_up, facts: facts.isLoading, news: news.isLoading },
    };
  }, [sym, d, hasSites, analysis.isError, analysis.isLoading, analysis.data, graph.data, graph.isError, graph.isLoading, reactors.data, reactors.isLoading,
    alerts.data, alerts.isLoading, latest.data, facts.data, facts.isError, facts.isLoading, news.data, news.isError, news.isLoading]);
}
export type Stock = ReturnType<typeof useStock>;

function sourceName(s: string | undefined): string {
  if (!s) return "News";
  return s === s.toLowerCase() ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}
