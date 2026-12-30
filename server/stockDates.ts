/**
 * stockDates.ts: the days a company reported results and the days its shares went ex-dividend, for the marks on the
 * stock page's chart (2026-12-29). Display only: nothing that trades reads it.
 *
 * Reports: the company's own filing list at the SEC (data.sec.gov/submissions, keyless, public domain), 8-K filings
 * that carry Item 2.02, "Results of Operations and Financial Condition". The day is the filing day.
 * Dividends: Alpaca's corporate-actions feed (the one pricePanel.ts already reads), cash dividends by ex-date. Served
 * through an owner-only route, as that feed is licensed for the account's own use.
 *
 * Each source answers on its own: one that fails is left out of the reply, never returned as an empty list.
 */
import { getCikTickerMap } from "./sec8kEarnings";

export interface ReportDay { day: string; url: string }
export interface DividendDay { day: string; amount: number }
export interface StockDates { reports?: ReportDay[]; dividends?: DividendDay[] }

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;
const YMD = /^\d{4}-\d{2}-\d{2}$/;
const SEC_UA = { "User-Agent": "voltradeai-datacore/1.0 (research@voltradeai.com)" };
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** 8-K filings with Item 2.02, oldest first, one a day. */
export function parseReportDays(body: unknown, cik: number): ReportDay[] {
  const filings = isObj(body) && isObj(body.filings) ? body.filings : {}, r = isObj(filings.recent) ? filings.recent : {};
  const col = (k: string): unknown[] => (Array.isArray(r[k]) ? (r[k] as unknown[]) : []);
  const form = col("form"), items = col("items"), day = col("filingDate"), acc = col("accessionNumber"), doc = col("primaryDocument");
  const out = new Map<string, ReportDay>();
  form.forEach((f, i) => {
    const d = day[i], a = acc[i];
    if (f !== "8-K" || typeof items[i] !== "string" || !(items[i] as string).split(",").some((x) => x.trim() === "2.02")) return;
    if (typeof d !== "string" || !YMD.test(d) || typeof a !== "string" || !/^[\d-]{10,25}$/.test(a)) return;
    const page = typeof doc[i] === "string" && /^[\w.-]+$/.test(doc[i] as string) ? (doc[i] as string) : `${a}-index.htm`;
    out.set(d, { day: d, url: `https://www.sec.gov/Archives/edgar/data/${cik}/${a.replace(/-/g, "")}/${page}` });
  });
  return [...out.values()].sort((x, y) => (x.day < y.day ? -1 : 1));
}

/** Cash dividends of one symbol by ex-date, oldest first; two on one day are added together. */
export function parseDividends(body: unknown, sym: string): { days: DividendDay[]; next: string | null } {
  const ca = isObj(body) && isObj(body.corporate_actions) ? body.corporate_actions : {};
  const by = new Map<string, number>();
  for (const e of Array.isArray(ca.cash_dividends) ? ca.cash_dividends : []) {
    if (!isObj(e) || e.symbol !== sym || typeof e.ex_date !== "string" || !YMD.test(e.ex_date)) continue;
    const rate = Number(e.rate);
    if (rate > 0) by.set(e.ex_date, (by.get(e.ex_date) ?? 0) + rate);
  }
  const next = isObj(body) && typeof body.next_page_token === "string" && body.next_page_token ? body.next_page_token : null;
  return { days: [...by].map(([day, amount]) => ({ day, amount: Number(amount.toFixed(6)) })).sort((x, y) => (x.day < y.day ? -1 : 1)), next };
}

async function reportsOf(sym: string, fetchImpl: FetchFn): Promise<ReportDay[]> {
  const names = await getCikTickerMap();
  if (!names.size) throw new Error("the SEC ticker list did not load"); // unknown is not "none"
  const want = sym.replace(/\./g, "-");
  const cik = Number([...names].find(([, t]) => t.toUpperCase() === want)?.[0] ?? 0);
  if (!cik) return []; // not a company that files with the SEC under this symbol
  const r = await fetchImpl(`https://data.sec.gov/submissions/CIK${String(cik).padStart(10, "0")}.json`, { headers: SEC_UA, signal: AbortSignal.timeout(15_000) });
  if (!r.ok) throw new Error(`SEC ${r.status}`);
  return parseReportDays(await r.json(), cik);
}
async function dividendsOf(sym: string, headers: Record<string, string>, fetchImpl: FetchFn): Promise<DividendDay[]> {
  const days: DividendDay[] = [];
  let token: string | null = null;
  for (let page = 0; page < 5; page++) {
    const q = new URLSearchParams({ symbols: sym, types: "cash_dividend", start: "2016-01-01", limit: "1000", ...(token ? { page_token: token } : {}) });
    const r = await fetchImpl(`https://data.alpaca.markets/v1beta1/corporate-actions?${q}`, { headers, signal: AbortSignal.timeout(15_000) });
    if (!r.ok) throw new Error(`Alpaca ${r.status}`);
    const got = parseDividends(await r.json(), sym);
    days.push(...got.days);
    if (!(token = got.next)) break;
  }
  return days;
}

const KEEP_MS = 6 * 3600_000, KEEP = 40;
const cache = new Map<string, { at: number; body: StockDates }>();
export function _resetStockDatesForTests(): void { cache.clear(); }

export async function stockDates(sym: string, alpaca: Record<string, string>, fetchImpl: FetchFn = fetch as unknown as FetchFn, nowMs = Date.now()): Promise<StockDates> {
  const hit = cache.get(sym);
  if (hit && nowMs - hit.at < KEEP_MS) return hit.body;
  const [reports, dividends] = await Promise.allSettled([reportsOf(sym, fetchImpl), dividendsOf(sym, alpaca, fetchImpl)]);
  const body: StockDates = {};
  if (reports.status === "fulfilled") body.reports = reports.value; else console.error("[stock-dates] reports", sym, reports.reason?.message ?? reports.reason);
  if (dividends.status === "fulfilled") body.dividends = dividends.value; else console.error("[stock-dates] dividends", sym, dividends.reason?.message ?? dividends.reason);
  if (body.reports && body.dividends) { // a half answer is asked for again next time
    cache.delete(sym); cache.set(sym, { at: nowMs, body });
    if (cache.size > KEEP) cache.delete(cache.keys().next().value!);
  }
  return body;
}
