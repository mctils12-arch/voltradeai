// TodayPage: your own stocks with what is new about each, and the power plants in the news of the day with the stock behind each.
// Every line comes from a record the site already reads and says which. Prices are asked for only for the owner, as on the stock page.
import { lazy, Suspense, useMemo, useState } from "react";
import { useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { dayWords, insidersOf, money, shortCompany, signedPct, sitesOf, type GraphReply, type Site } from "./facts";
import { countWord, headline, lowReactors, myStocks, offSince, reactorCount, runsPlant, placeOf, warnedPlants, type LowReactor, type Mine, type MyStock } from "./today";
import { graphQuery, read, useInsiders, useList, useReactors, useWarnings } from "./useStock";
import { useShutdowns } from "./chart/useChart";
import { LookUp } from "./StockPage";
import "./stock.css";

const SiteMap = lazy(() => import("./SiteMap"));
const MOST = 40;                       // each stock is one read
const SAMPLE = ["CEG", "VST", "DUK", "SO", "NEE", "D"];

/** a company's name where its record holds one; the record's label is only its symbol */
const nameOf = (g: GraphReply | undefined, t: string, seen: string | null | undefined) => {
  const a = g?.nodes?.find((x) => x.id === `company:${t}`)?.attrs, n = a?.name ?? a?.parent;
  return shortCompany(typeof n === "string" ? n : seen, t);
};

interface Snap { latestTrade?: { p?: number }; dailyBar?: { c?: number }; prevDailyBar?: { c?: number } }
function usePrices(tickers: readonly string[], on: boolean) {
  return useQuery<Record<string, Snap>>({
    queryKey: ["/api/market/snapshots", "today", tickers.join(",")], enabled: on && tickers.length > 0, staleTime: 30_000, refetchInterval: 60_000, retry: 1,
    queryFn: () => read(`/api/market/snapshots?symbols=${encodeURIComponent(tickers.join(","))}`),
  });
}

export default function TodayPage({ isOwner, authenticated, openStock }: { isOwner: boolean; authenticated: boolean; openStock: (sym: string) => void }) {
  const [nowMs] = useState(Date.now), client = useQueryClient(), [sel, setSel] = useState<string | null>(null);
  const list = useList(authenticated), own = list.data?.tickers ?? [], mine = own.length ? own : list.isLoading ? [] : SAMPLE, shown = mine.slice(0, MOST);
  const graphs = useQueries({ queries: shown.map((t) => graphQuery(`company:${t}`)) });
  const reactors = useReactors(true), warnings = useWarnings(true), insiders = useInsiders(), prices = usePrices(shown, isOwner);
  const plants = reactors.data?.plants ?? [], day = reactors.data?.date ?? null, low = useMemo(() => lowReactors(plants), [reactors.data]);
  const runners = useQueries({ queries: low.map((r) => graphQuery(`facility:plant:${r.plant.idx}`)) });
  const owners = low.map((r, i) => runsPlant(r.plant.idx, runners[i]?.data as GraphReply | undefined));
  const off = useShutdowns(useMemo(() => low.filter((r) => r.power <= 5).map((r) => r.nrc).sort(), [low]), low.length > 0);

  const sources = [reactors, warnings, insiders];
  const waiting = list.isLoading || graphs.some((g) => g.isLoading) || sources.some((q) => q.isLoading);
  // a source that failed or is still filling says nothing about a stock, so "nothing new" would be a claim we can't make
  const lacks = (q: { isError: boolean; data?: unknown }) => q.isError || !!(q.data as { warming_up?: boolean } | undefined)?.warming_up;
  const partial = sources.some(lacks) || graphs.some(lacks);
  const rows = myStocks(shown.map((ticker, i): Mine => {
    const g = graphs[i]?.data as GraphReply | undefined;
    return { ticker, name: nameOf(g, ticker, client.getQueryData<{ name?: string | null }>(["/api/data/xbrl-fundamentals/company", ticker])?.name), sites: sitesOf(ticker, g, plants, warnings.data?.alerts ?? []), insiders: insidersOf(ticker, g, insiders.data?.filings ?? []) };
  }), day, nowMs);
  const news = rows.filter((r) => r.notes.length), rest = rows.slice(news.length);
  // one line for all the quiet ones; a list with nothing new at all has already said so in the headline
  const restLine = waiting ? "" : partial ? "Not every report has loaded for these yet. They are asked for again by themselves." : news.length || !own.length ? "Nothing new in today’s reports for these." : "";
  const storms = warnedPlants(warnings.data?.alerts ?? []);
  const today = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", weekday: "long", month: "long", day: "numeric" }).format(nowMs);

  return (
    <div className="sp-page">
      <div className="sp-in sp-top"><p className="sp-id"><span>{today}</span></p><LookUp onGo={openStock} /></div>
      <header className="sp-in sp-todayhead">
        <h1>{waiting ? "Reading today’s reports" : own.length ? headline(rows, partial) : "What is new at the power companies"}</h1>
        <p className="sp-lead">{own.length ? "Your list, with what is new on top." : "Look up a stock and add it to your list, and it shows here instead."}</p>
      </header>
      <div className="sp-in sp-two sp-todaybody">
        <section aria-label={own.length ? "Your list" : "Power companies"}>
          {news.length > 0 && <ul className="sp-mine">{news.map((r) => <StockRow key={r.ticker} r={r} snap={prices.data?.[r.ticker]} open={openStock} />)}</ul>}
          {restLine && rest.length > 0 && <p className="sp-rest">{restLine}</p>}
          {rest.length > 0 && <ul className="sp-mine sp-minequiet">{rest.map((r) => <StockRow key={r.ticker} r={r} snap={prices.data?.[r.ticker]} open={openStock} />)}</ul>}
          {mine.length > MOST && <p className="sp-note">The first {MOST} of your {mine.length} stocks.</p>}
        </section>
        <section aria-label="Reactors today">
          <h2>{reactors.isError ? "Today’s reactor report didn’t load" : !reactors.data || reactors.data.warming_up ? "Reading the reactor report" : low.length ? `${countWord(low.length)} US ${low.length === 1 ? "reactor is" : "reactors are"} under a third of full power` : "Every US reactor that reported is above a third of full power"}</h2>
          {low.length > 0 && <>
            <p className="sp-lead">Of {reactorCount(plants)} that reported, with the stock behind each where we have matched one. The report gives no reasons.</p>
            <LowMap low={low} tickers={owners} picked={sel} open={(id) => { const i = low.findIndex((_, k) => placeOf(low, owners, k) === id), t = owners[i]; if (t) openStock(t); else setSel(id); }} />
            <ul className="sp-low">{low.map((r, i) => {
              const t = owners[i], since = offSince(r.nrc, off.data?.runs, day);
              return (
                <li key={r.key} className={sel === placeOf(low, owners, i) ? "sp-on" : undefined}>
                  <span>{r.name}{since && <small>off since {dayWords(since, nowMs)}</small>}</span>
                  <b className={r.power <= 5 ? "sp-down" : "sp-warn"}>{Math.round(r.power)}%</b>
                  {t ? <button type="button" className="sp-link" aria-label={`Open ${t}`} onClick={() => openStock(t)}>{t}</button> : <span />}
                </li>
              );
            })}</ul>
            <p className="sp-note">Nuclear Regulatory Commission{day ? `, ${dayWords(day, nowMs)}` : ""}.</p>
          </>}
          {storms.length > 0 && <div className="sp-short">
            <h2>Weather warnings over power plants</h2>
            <ul className="sp-low sp-storms">{storms.slice(0, 5).map((w) => <li key={w.event}><span>{w.event}<small>{w.plants.slice(0, 3).join(", ")}{w.plants.length > 3 ? ` and ${w.plants.length - 3} more` : ""}</small></span><b>{w.plants.length}</b></li>)}</ul>
            <p className="sp-note">National Weather Service, now. A warning over a plant isn’t an outage.</p>
          </div>}
        </section>
      </div>
    </div>
  );
}

function StockRow({ r, snap, open }: { r: MyStock; snap: Snap | undefined; open: (sym: string) => void }) {
  const last = snap?.latestTrade?.p ?? snap?.dailyBar?.c, prev = snap?.prevDailyBar?.c, chg = last && prev ? (last / prev - 1) * 100 : null;
  return (
    <li>
      <button type="button" onClick={() => open(r.ticker)}>
        <span className="sp-mineid"><b>{r.ticker}</b>{r.name && <span>{r.name}</span>}</span>
        {last ? <span className="sp-minepx">{money(last)}{chg !== null && <i className={chg > 0 ? "sp-up" : chg < 0 ? "sp-down" : ""}>{signedPct(chg)}</i>}</span> : null}
      </button>
      {r.notes.slice(0, 2).map((n) => (
        <div key={n.key} className="sp-minenote"><p>{n.url ? <a href={n.url} target="_blank" rel="noopener noreferrer">{n.text}</a> : n.text}</p><p className="sp-src">{n.source}</p></div>
      ))}
    </li>
  );
}

/** where they are; pressing one opens its stock, or marks its line where no stock is matched */
function LowMap({ low, tickers, picked, open }: { low: readonly LowReactor[]; tickers: ReadonlyArray<string | null>; picked: string | null; open: (id: string) => void }) {
  const sites = new Map<string, Site>();
  low.forEach((r, i) => {
    const id = placeOf(low, tickers, i), unit = { name: r.name, power: r.power, nrc: r.nrc }, was = sites.get(id);
    if (was) was.units.push(unit);
    else sites.set(id, { id, name: tickers[i] ?? r.name.replace(/ \d+$/, ""), kind: "Nuclear", mw: r.plant.mw, lat: r.plant.lat, lon: r.plant.lon, owner: r.plant.owner, units: [unit], warning: null });
  });
  return <Suspense fallback={<div className="sp-map" />}><SiteMap whole sites={[...sites.values()]} picked={picked} onPick={open} /></Suspense>;
}
