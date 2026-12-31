// FindPage: companies by the real places they run and what is happening there today. Every match says the fact behind it.
// The companies are the ones whose sites we have matched. Prices and the chart are the owner's only, as on the stock page.
import { useMemo, useState } from "react";
import { useQueries } from "@tanstack/react-query";
import { dayWords, insidersOf, money, nameOf, signedPct, sitesOf, type GraphReply } from "./facts";
import { COMPANIES, find, has, headline, inOrder, largestBuys, NOW, power, RUNS, type Company, type Found, type Order, type Tick } from "./find";
import { graphQuery, lastPrice, useInsiders, usePrices, useReactors, useWarnings, type Snap } from "./useStock";
import { compareWith, MOST_COMPARED } from "./chart/useChart";
import { LookUp } from "./StockPage";
import { fmtAmount } from "@/lib/fundamentalsView";
import "./stock.css";

// what was ticked stays while the site is open, so coming back from a stock finds the same list
let kept: { ticks: ReadonlySet<Tick>; by: Order } = { ticks: new Set(), by: "power" };
const change = (s: Snap | undefined): number | null => { const l = lastPrice(s), p = s?.prevDailyBar?.c; return l && p ? (l / p - 1) * 100 : null; };

export default function FindPage({ isOwner, openStock }: { isOwner: boolean; openStock: (sym: string) => void }) {
  const [nowMs] = useState(Date.now), [ticks, setTicks] = useState(kept.ticks), [by, setBy] = useState(kept.by), [picked, setPicked] = useState<readonly string[]>([]);
  const graphs = useQueries({ queries: COMPANIES.map((t) => graphQuery(`company:${t}`)) });
  const reactors = useReactors(true), warnings = useWarnings(true), insiders = useInsiders(), prices = usePrices(COMPANIES, isOwner);
  const seen = graphs.map((g) => g.dataUpdatedAt).join();
  const all = useMemo(() => COMPANIES.map((ticker, i): Company => {
    const g = graphs[i].data as GraphReply | undefined;
    return { ticker, name: nameOf(g, ticker, null), sites: sitesOf(ticker, g, reactors.data?.plants ?? [], warnings.data?.alerts ?? []), insiders: insidersOf(ticker, g, insiders.data?.filings ?? []) };
  }).filter((c) => c.sites.length), [seen, reactors.data, warnings.data, insiders.data]);

  const filling = (q: { data?: unknown }) => !!(q.data as { warming_up?: boolean } | undefined)?.warming_up;
  const placesReading = graphs.some((g) => g.isLoading || filling(g)), placesFailed = graphs.some((g) => g.isError);
  // a count is a claim, so it waits for its source
  const state = (t: Tick): "reading" | "failed" | "known" => {
    const own = t === "low" ? reactors : t === "storm" ? warnings : null;
    if (placesReading || (own && (own.isLoading || filling(own)))) return "reading";
    return placesFailed || own?.isError ? "failed" : "known";
  };
  const flip = (t: Tick) => { const n = new Set(ticks); if (!n.delete(t)) n.add(t); kept = { ticks: n, by }; setTicks(n); };
  const order = (o: Order) => { kept = { ticks, by: o }; setBy(o); };
  const waits = placesReading || [...ticks].some((t) => state(t) === "reading"), partial = placesFailed || [...ticks].some((t) => state(t) === "failed");
  const rows = inOrder(find(all, ticks, nowMs), by, (t) => change(prices.data?.[t]));
  const buys = ticks.has("bought") ? largestBuys(insiders.data?.filings ?? []) : [];
  const pick = (t: string) => setPicked((p) => (p.includes(t) ? p.filter((x) => x !== t) : p.length > MOST_COMPARED ? p : [...p, t]));
  const tickRow = ([t, label]: readonly [Tick, string]) => {
    const s = state(t), n = s === "known" ? all.filter((c) => has(c, t, nowMs)).length : null;
    return <label key={t} className="sp-tick"><input type="checkbox" checked={ticks.has(t)} onChange={() => flip(t)} /><span>{label}</span><b>{n ?? ""}</b></label>;
  };

  return (
    <div className="sp-page">
      <div className="sp-in sp-top"><p className="sp-id"><span>Power, steel and oil storage companies</span></p><LookUp onGo={openStock} /></div>
      <div className="sp-in sp-plan sp-find">
        <section aria-label="What to look for">
          <h1>Find a company</h1>
          <p className="sp-lead">Pick what it runs, or what is happening there today.</p>
          <fieldset><legend>Happening now</legend>{NOW.map(tickRow)}</fieldset>
          <fieldset className="sp-tickpair"><legend>What it runs</legend>{RUNS.map(tickRow)}</fieldset>
        </section>
        <section aria-label="Companies" className="sp-found">
          <div className="sp-foundhead"><h2 className="sp-say" role="status">{waits ? "Reading the plants and today’s reports" : partial && !rows.length ? "Some of today’s reports haven’t loaded yet" : headline(rows.length, ticks)}</h2>
            {ticks.size > 0 && <button type="button" className="sp-link" onClick={() => { kept = { ticks: new Set(), by }; setTicks(new Set()); }}>Clear</button>}</div>
          {!waits && partial && rows.length > 0 && <p className="sp-lead">Some reports haven’t loaded, so companies may be missing. They are asked for again by themselves.</p>}
          {rows.length > 0 && <>
            <div className="sp-kinds sp-orders" role="group" aria-label="Order">
              {([["power", "Most power"], ["sites", "Most sites"], ...(isOwner ? [["move", "Up today"] as const] : []), ["name", "A to Z"]] as ReadonlyArray<readonly [Order, string]>).map(([k, l]) => <button key={k} type="button" aria-pressed={by === k} onClick={() => order(k)}>{l}</button>)}
            </div>
            <ul className="sp-hits">{rows.map((r) => <Row key={r.ticker} r={r} snap={prices.data?.[r.ticker]} open={openStock} picked={picked.includes(r.ticker)} full={picked.length > MOST_COMPARED} pick={isOwner ? pick : null} />)}</ul>
          </>}
          {buys.length > 0 && <div className="sp-anybuys">
            <h2>Largest buys in the newest filings, any company</h2>
            <ul className="sp-low sp-buys">{buys.map((b) => <li key={b.key}><span><button type="button" className="sp-link" onClick={() => openStock(b.ticker)}>{b.ticker}</button><small>{b.who}</small></span><b>{fmtAmount(b.worth, "USD")}</b><a className="sp-link" href={b.url} target="_blank" rel="noopener noreferrer">{dayWords(b.day, nowMs)}</a></li>)}</ul>
          </div>}
          <p className="sp-note">Only companies whose sites we have matched to their stock. Reactor power is from the Nuclear Regulatory Commission{reactors.data?.date ? `, ${dayWords(reactors.data.date, nowMs)}` : ""}. Warnings are from the National Weather Service, and a warning over a site isn’t an outage. Insider trades are from SEC Form 4, from our record since July 2026, which doesn’t hold every filing. Facts to look into, not advice.</p>
        </section>
      </div>
      {picked.length > 0 && <div className="sp-pickbar"><div className="sp-in"><p>{picked.join(", ")}</p><button type="button" className="sp-link" onClick={() => setPicked([])}>Clear</button>
        <button type="button" className="sp-btn" disabled={picked.length < 2} onClick={() => { compareWith(picked.slice(1)); openStock(picked[0]); }}>{picked.length < 2 ? "Pick one more" : `Compare ${picked.length}`}</button></div></div>}
    </div>
  );
}

function Row({ r, snap, open, picked, full, pick }: { r: Found; snap: Snap | undefined; open: (sym: string) => void; picked: boolean; full: boolean; pick: ((t: string) => void) | null }) {
  const last = lastPrice(snap), chg = change(snap);
  return (
    <li>
      <button type="button" className="sp-hit" onClick={() => open(r.ticker)}>
        <span className="sp-mineid"><b>{r.ticker}</b>{r.name && <span>{r.name}</span>}</span>
        {last ? <span className="sp-minepx">{money(last)}{chg !== null && <i className={chg > 0 ? "sp-up" : chg < 0 ? "sp-down" : ""}>{signedPct(chg)}</i>}</span> : null}
      </button>
      <div className="sp-hitline">
        <p className="sp-quiet">{[r.mostly, `${r.sites} ${r.sites === 1 ? "site" : "sites"}`, power(r.mw)].filter(Boolean).join(", ")}</p>
        {pick && <button type="button" className="sp-link" aria-pressed={picked} disabled={full && !picked} aria-label={`Compare ${r.ticker}`} onClick={() => pick(r.ticker)}>{picked ? "Added" : "Compare"}</button>}
      </div>
      {r.why.map((w) => <p key={w.key} className="sp-hitwhy">{w.url ? <a href={w.url} target="_blank" rel="noopener noreferrer">{w.text}</a> : w.text}</p>)}
    </li>
  );
}
