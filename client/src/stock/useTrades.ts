// useTrades: the trades on the My trades page, and the prices they are measured with.
// The trades live in this tab's memory only: never sent, never written down, gone on reload. Only stock symbols leave the page, to ask for prices.
import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { useQueries } from "@tanstack/react-query";
import { apiRequest, retryTransient } from "@/lib/queryClient";
import { matched, readBroker, together, type Missing, type Row } from "./brokerFile";
import { toSeries, type Bar } from "./chart/series";
import { dayNo, fit, INDEX, isoOf, type Filer, type Lot, type Money, type Off, type Prices } from "./trades";

export interface Kept { files: Array<{ rows: Row[] }>; typed: Lot[]; example: boolean; who: { status: Filer["status"]; pay: string; state: string } }
const START: Kept = { files: [], typed: [], example: false, who: { status: "single", pay: "85,000", state: "0" } };
let kept = START;
const heard = new Set<() => void>();
const keep = (next: Partial<Kept>) => { kept = { ...kept, ...next }; heard.forEach((f) => f()); };
const listen = (f: () => void) => { heard.add(f); return () => { heard.delete(f); }; };
export const useKept = (): Kept => useSyncExternalStore(listen, () => kept, () => kept);
export const change = {
  who: (w: Partial<Kept["who"]>) => keep({ who: { ...kept.who, ...w } }),
  add: (l: Lot) => keep({ typed: [...kept.typed, l], example: false }),
  drop: (id: string) => keep({ typed: kept.typed.filter((l) => l.id !== id) }),
  example: () => keep({ example: true, files: [], typed: [] }),
  clear: () => keep({ files: [], typed: [], example: false }),
  forget: () => { if (kept !== START) keep(START); },
};
const TOO_BIG = 8_000_000;
/** Reads the files here in the browser. Says what went wrong, or null. */
export async function openFiles(list: readonly File[]): Promise<string | null> {
  const files = [...kept.files];
  for (const f of list) {
    if (/\.(xlsx?|pdf|zip)$/i.test(f.name)) return `${f.name} is not a CSV file. Choose CSV when you download it.`;
    if (f.size > TOO_BIG) return `${f.name} is too big to read here. Pick a shorter stretch of time.`;
    const r = readBroker(await f.text());
    if ("problem" in r) return r.problem;
    const before = together(files.map((x) => x.rows)).length;
    if (together([...files.map((x) => x.rows), r.rows]).length === before) return "The trades in that file are already here.";
    files.push({ rows: r.rows });
  }
  keep({ files, example: false });
  return null;
}

// Made-up trades. Their prices are filled in from the real closing price of each day.
const EXAMPLE: ReadonlyArray<readonly [string, number, string, string | null]> = [
  ["MSFT", 20, "2025-02-18", "2026-03-16"], ["VST", 60, "2025-03-10", "2026-01-20"], ["CEG", 30, "2026-01-21", "2026-04-09"], ["NUE", 50, "2026-03-17", "2026-05-12"], ["CEG", 25, "2026-04-20", "2026-08-03"],
  ["NUE", 50, "2026-05-27", null], ["VLO", 40, "2026-06-08", "2026-09-14"], ["VST", 40, "2026-08-05", "2026-10-21"], ["MSFT", 12, "2026-09-15", null],
];

const MOST = 40; // the prices share one allowance with everything else on the site
interface Day { low: number; high: number; close: number }
interface History { days: number[]; bars: Day[]; paid: Array<{ d: number; a: number }> | null }
const read = async <T,>(url: string): Promise<T> => (await apiRequest("GET", url, undefined, { timeoutMs: 25_000 })).json() as Promise<T>;
async function history(sym: string, from: string): Promise<History> {
  const got = await read<{ bars?: Bar[]; error?: string }>(`/api/bot/bars/${encodeURIComponent(sym)}?timeframe=1Day&limit=10000&start=${from}`);
  if (got.error) throw new Error(got.error);
  const s = toSeries(got.bars ?? [], "day");
  let paid: History["paid"] = null;
  try { const d = await read<{ dividends?: Array<{ day: string; amount: number }> }>(`/api/bot/chart-dates/${encodeURIComponent(sym)}`); paid = d.dividends?.map((v) => ({ d: dayNo(v.day), a: v.amount })) ?? null; } catch { paid = null; } // unknown, and said so on the page
  return { days: s.days.map(dayNo), bars: s.bars.map((b) => ({ low: b.low, high: b.high, close: b.close })), paid };
}
function lastAt(h: History | undefined, d: number): Day | null {
  if (!h || !h.days.length || d < h.days[0]) return null;
  let lo = 0, hi = h.days.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (h.days[m] <= d) lo = m; else hi = m - 1; }
  return h.bars[lo];
}

export interface Trades {
  lots: Lot[]; outs: Money[]; missing: Missing[]; options: number; moved: number; split: string[]; off: Off[];
  /** null until the index and every stock has answered */
  prices: Prices | null; asOf: string | null;
  loading: { done: number; of: number } | null; failed: boolean; retry: () => void;
  /** the index's first day, when a trade is older than that */
  since: number | null;
  unpriced: string[]; broken: string[]; dividends: boolean;
}
export function useTrades(isOwner: boolean, today: number): Trades {
  const k = useKept();
  const mine = useMemo(() => {
    const rows = together(k.files.map((f) => f.rows)), m = matched(rows), of = (kind: Row["kind"]) => rows.filter((r) => r.kind === kind).length;
    return { ...m, lots: [...m.lots, ...k.typed], options: of("option"), moved: of("moved") };
  }, [k.files, k.typed]);
  const ask = useMemo(() => {
    const by = new Map<string, number>();
    if (k.example) EXAMPLE.forEach(([t, q]) => by.set(t, q)); else for (const l of mine.lots) by.set(l.t, (by.get(l.t) ?? 0) + l.q * l.bp);
    const first = k.example ? dayNo(EXAMPLE[0][2]) : mine.lots.reduce((m, l) => Math.min(m, l.b), today);
    by.delete(INDEX);
    return { syms: by.size || mine.lots.length ? [INDEX, ...[...by].sort((a, b) => b[1] - a[1]).slice(0, MOST - 1).map((x) => x[0])] : [], from: `${isoOf(first - 12).slice(0, 7)}-01` };
  }, [k.example, mine, today]);

  // three at a time, so that a long list of stocks doesn't crowd out the rest of the site
  const [settled, setSettled] = useState(0);
  const got = useQueries({ queries: ask.syms.map((s, i) => ({ queryKey: ["my-trades", s, ask.from], enabled: isOwner && i < settled + 3, staleTime: 15 * 60_000, retry: retryTransient, queryFn: () => history(s, ask.from) })) });
  const done = got.filter((q) => q.isSuccess || q.isError).length;
  useEffect(() => { setSettled(done); }, [done]);
  const stamp = got.map((q) => q.dataUpdatedAt).join();
  const world = useMemo(() => {
    const h = new Map<string, History>();
    got.forEach((q, i) => { if (q.data?.days.length) h.set(ask.syms[i], q.data); });
    return h;
  }, [stamp, ask]); // eslint-disable-line react-hooks/exhaustive-deps

  return useMemo(() => {
    const ready = isOwner && ask.syms.length > 0 && done === ask.syms.length, bar = (t: string, d: number) => lastAt(world.get(t), d);
    let lots = mine.lots, split: string[] = [], off: Off[] = [];
    if (k.example) {
      lots = !ready ? [] : EXAMPLE.flatMap(([t, q, b, s], i) => { const x = bar(t, dayNo(b))?.close, y = s ? bar(t, dayNo(s))?.close : null; return x && y !== undefined ? [{ id: `e${i}`, t, q, b: dayNo(b), bp: x, s: s ? dayNo(s) : null, sp: y ?? null }] : []; });
    } else if (ready) ({ lots, split, off } = fit(mine.lots, bar));
    const broken = ask.syms.filter((t, i) => got[i]?.isError && t !== INDEX), index = world.get(INDEX), names = [...new Set(lots.map((l) => l.t))], dividends = names.concat(INDEX).every((t) => !world.has(t) || world.get(t)!.paid !== null);
    const first = lots.reduce((m, l) => Math.min(m, l.b), Infinity), since = ready && index && index.days[0] > first ? index.days[0] : null;
    const prices: Prices | null = ready && index && since === null ? { today, at: (t, d) => bar(t, d)?.close ?? null, paid: (t) => (!dividends || split.includes(t) ? [] : world.get(t)?.paid ?? []) } : null;
    return {
      lots, outs: k.example ? [{ d: dayNo("2026-04-13"), a: 2000 }] : mine.outs, missing: k.example ? [] : mine.missing, options: k.example ? 0 : mine.options, moved: k.example ? 0 : mine.moved, split, off, prices,
      asOf: index ? isoOf(index.days[index.days.length - 1]) : null, loading: isOwner && ask.syms.length > 0 && !ready ? { done, of: ask.syms.length } : null,
      failed: ready && !index, since, retry: () => got.forEach((q) => { if (q.isError || q.data?.days.length === 0) void q.refetch(); }), unpriced: ready ? names.filter((t) => !world.has(t) && !broken.includes(t)) : [], broken: ready ? broken : [], dividends,
    };
  }, [mine, world, done, ask, isOwner, today, k.example]); // eslint-disable-line react-hooks/exhaustive-deps
}
