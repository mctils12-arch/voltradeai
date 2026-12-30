// StockPage: one page per company. The price and what to know today come first, then four numbers, then
// the detail behind six tabs. Prices, options and headlines show only to the account our market data
// licence covers (the owner); every account sees the public records: sites, reactors, warnings, filings.
import { lazy, Suspense, useEffect, useRef, useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, queryClient } from "@/lib/queryClient";
import { getActiveTicker, normalizeTicker, setActiveTicker, subscribeActiveTicker } from "@/lib/activeTicker";
import { FIRST_VISIT_LAYERS, MAP_VIEW_KEY, MAP_VIEW_VERSION, readMapView } from "@/lib/mapViewMemory";
import { fmtAmount } from "@/lib/fundamentalsView";
import { project } from "./usMap";
import {
  dayWords, isDown, isLow, kindCounts, kindWords, missingQuarter, money, optionsAgainstPast, salesSentence, shortCompany, signedPct, tabsFor, toneOf,
  type Site, type TabKey,
} from "./facts";
import { useStock, type Stock } from "./useStock";
import type { Reading } from "./PriceChart";
import "./stock.css";

const SiteMap = lazy(() => import("./SiteMap"));
const PriceChart = lazy(() => import("./PriceChart")); // the chart loads after the page, and only where prices show

export default function StockPage({ isOwner, authenticated }: { isOwner: boolean; authenticated: boolean }) {
  const sym = useSyncExternalStore(subscribeActiveTicker, getActiveTicker, getActiveTicker);
  return (
    <div className="sp-page">
      {sym ? <Company key={sym} sym={sym} prices={isOwner} authenticated={authenticated} /> : <Start authenticated={authenticated} />}
    </div>
  );
}

// ── finding a company ───────────────────────────────────────────────────────
function LookUp({ hint = "Look up a stock" }: { hint?: string }) {
  const [v, setV] = useState("");
  const [bad, setBad] = useState(false);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = normalizeTicker(v);
    if (!t) { setBad(true); return; }
    setBad(false); setV(""); setActiveTicker(t);
    (document.activeElement as HTMLElement | null)?.blur?.();
  };
  return (
    <form className="sp-look" onSubmit={submit} role="search">
      <input value={v} onChange={(e) => { setV(e.target.value.toUpperCase()); setBad(false); }} placeholder={hint} aria-label="Stock symbol" aria-invalid={bad}
        maxLength={10} autoComplete="off" autoCapitalize="characters" spellCheck={false} />
      {v && <button type="submit">Go</button>}
      {bad && <span role="alert">Type a symbol, like CEG.</span>}
    </form>
  );
}
function useList(on: boolean) {
  return useQuery<{ tickers: string[] }>({ queryKey: ["/api/watchlist"], queryFn: async () => (await apiRequest("GET", "/api/watchlist")).json(), enabled: on, staleTime: 60_000, retry: 1 });
}
function Start({ authenticated }: { authenticated: boolean }) {
  const mine = useList(authenticated).data?.tickers ?? [];
  const show = mine.length ? mine.slice(0, 12) : ["CEG", "VST", "DUK", "SO", "NEE", "D"];
  return (
    <div className="sp-in sp-start">
      <h1>Look up a stock</h1>
      <p className="sp-lead">See what is new today, the places it runs, and its filings.</p>
      <LookUp hint="Symbol, like CEG" />
      <p className="sp-quiet">{mine.length ? "On your list" : "Power companies whose plants we follow"}</p>
      <div className="sp-chips">{show.map((t) => <button key={t} type="button" onClick={() => setActiveTicker(t)}>{t}</button>)}</div>
    </div>
  );
}
function ListButton({ sym }: { sym: string }) {
  const q = useList(true), on = !!q.data?.tickers?.includes(sym);
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState(false);
  if (!q.data) return null;
  const press = async () => {
    setBusy(true); setFailed(false);
    try { await apiRequest("POST", `/api/watchlist/${on ? "remove" : "add"}`, { ticker: sym }); await queryClient.invalidateQueries({ queryKey: ["/api/watchlist"] }); }
    catch { setFailed(true); } finally { setBusy(false); }
  };
  return <button type="button" className="sp-link" disabled={busy} aria-pressed={on} onClick={press}>{failed ? "Try again" : on ? "On your list" : "Add to your list"}</button>;
}

// ── the page ────────────────────────────────────────────────────────────────
function Company({ sym, prices, authenticated }: { sym: string; prices: boolean; authenticated: boolean }) {
  const s = useStock(sym, prices);
  const [tab, setTab] = useState<TabKey>("overview");
  const [site, setSite] = useState<string | null>(null);
  const tabs = tabsFor(s.sites.length > 0, prices);
  const cur = tabs.some(([k]) => k === tab) ? tab : "overview";
  const bar = useRef<HTMLDivElement>(null);
  const open = (k: TabKey) => { setTab(k); requestAnimationFrame(() => { const el = bar.current; if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ block: "start" }); }); };
  const name = shortCompany(s.company?.name ?? s.d?.company_name, sym) || shortCompany(s.d?.company_name, sym);
  useEffect(() => { const was = document.title; document.title = `${sym}${name ? ` ${name}` : ""} | VolTradeAI`; return () => { document.title = was; }; }, [sym, name]);
  const nothing = !s.failed.graph && !s.failed.facts && !s.loading.graph && !s.loading.facts && !s.loading.price && !s.d && !s.sites.length && !s.statements.rows.length && !s.insiders.length;
  const picked = s.sites.find((x) => x.id === site) ?? s.sites.find((x) => toneOf(x) === "down") ?? s.sites.find((x) => toneOf(x) === "low") ?? s.sites.find((x) => x.warning) ?? s.sites[0] ?? null;

  return (
    <>
      <div className="sp-in sp-top">
        <p className="sp-id">{prices ? <><b>{name || sym}</b>{name && name !== sym && <span>{sym}</span>}</> : <span>{sym}</span>}{authenticated && <ListButton sym={sym} />}</p>
        <LookUp />
      </div>
      <section className="sp-in sp-hero" aria-label="Price">
        {prices ? <Suspense fallback={<><Price s={s} r={null} /><p className="sp-chartmsg">Reading the prices.</p></>}><PriceChart sym={sym} insiders={s.insiders} sites={s.sites} nowMs={s.nowMs} prevClose={s.d && s.d.price_change_pct > -100 ? s.d.spot / (1 + s.d.price_change_pct / 100) : null} head={(r) => <Price s={s} r={r} />} /></Suspense>
          : <><h1 className="sp-company">{name || sym}</h1><p className="sp-lead">Prices aren’t open to other accounts yet. Everything here comes from public records.</p></>}
      </section>
      <div className="sp-in sp-today">
        <section aria-label="What to know today">
          <h2>What to know today</h2>
          {s.notes.length === 0 && <p className="sp-lead">{s.reading ? "Reading today’s reports." : nothing ? `We found no records for ${sym}. Check the symbol.`
            : s.failed.graph ? "Today’s reports didn’t load. They will be asked for again." : "Nothing new in the reports we read today."}</p>}
          <ul className="sp-brief">{s.notes.map((n) => (
            <li key={n.key} data-tone={n.tone}><p>{n.url ? <a href={n.url} target="_blank" rel="noopener noreferrer">{n.text}</a> : n.text}</p><p className="sp-src">{n.source}</p></li>
          ))}</ul>
        </section>
        <section aria-label="In numbers">
          <h2>In numbers</h2>
          <Numbers s={s} prices={prices} />
          {prices && s.d && <div className="sp-acts"><a className="sp-btn pri" href="#/planner">Plan a trade</a><a className="sp-link" href={`#/analyze/options/${sym}`}>Option tools</a></div>}
        </section>
      </div>
      <div className="sp-tabs" ref={bar}>
        <div className="sp-in" role="tablist" aria-label="Sections" onKeyDown={(e) => {
          const i = tabs.findIndex(([k]) => k === cur), to = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : -1;
          if (to < 0 || to >= tabs.length) return;
          e.preventDefault(); setTab(tabs[to][0]); document.getElementById(`sp-t-${tabs[to][0]}`)?.focus();
        }}>
          {tabs.map(([k, l]) => <button key={k} id={`sp-t-${k}`} type="button" role="tab" aria-selected={cur === k} aria-controls="sp-body" tabIndex={cur === k ? 0 : -1} onClick={() => open(k)}>{l}</button>)}
        </div>
      </div>
      <div className="sp-in sp-body" id="sp-body" role="tabpanel" aria-labelledby={`sp-t-${cur}`}>
        {cur === "overview" && <Overview s={s} name={name || sym} picked={picked} onPick={setSite} prices={prices} open={open} />}
        {cur === "sites" && <Sites s={s} name={name || sym} picked={picked} onPick={setSite} />}
        {cur === "options" && <Options s={s} sym={sym} />}
        {cur === "company" && <Statements s={s} prices={prices} />}
        {cur === "buying" && <Buying s={s} prices={prices} />}
        {cur === "news" && <News s={s} prices={prices} />}
      </div>
    </>
  );
}

/** The page's one big number. While a day on the chart is being read, it is that day's price. */
function Price({ s, r }: { s: Stock; r: Reading | null }) {
  const d = s.d, at = r?.at ?? null;
  if (!d && !at) return <div className="sp-price"><p className="sp-lead" role="status">{s.loading.price ? "Reading the price." : "No price for this symbol right now."}</p></div>;
  const [whole, cents] = money(at ? at.price : d!.spot).split(/(?=\.\d+$)/);
  return (
    <div className="sp-price">
      <h1 className="sp-big">{whole}{cents && <span>{cents}</span>}</h1>
      {at ? (
        <p className="sp-chg">
          <span>{at.when}</span>{r!.gain !== null && <span><Change v={r!.gain} /> {at.since}</span>}
          {at.bar && <span className="sp-ohlc">Open <b>{money(at.bar.open)}</b> High <b>{money(at.bar.high)}</b> Low <b>{money(at.bar.low)}</b></span>}
          {at.volume !== null && <span>{shares(at.volume)} shares</span>}
        </p>
      ) : (
        <p className="sp-chg">
          <span><Change v={d!.price_change_pct} /> {d!.price_is_partial_session === false ? asOf(d!.price_asof, false, s.nowMs).replace(/^close, /i, "at the close, ") : "today"}</span>
          {r?.range && r.gain !== null && <span><Change v={r.gain} /> {r.range}</span>}
          {d!.price_is_partial_session !== false && <span>{asOf(d!.price_asof, d!.price_is_partial_session, s.nowMs)}</span>}
        </p>
      )}
    </div>
  );
}
const Change = ({ v }: { v: number }) => <b className={v > 0.004 ? "sp-up" : v < -0.004 ? "sp-down" : ""}>{signedPct(v)}</b>;
const shares = (v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : Math.round(v).toLocaleString("en-US"));
function asOf(iso: string | null | undefined, live: boolean | undefined, nowMs: number): string {
  if (!iso) return "";
  if (live === false || iso.length === 10) return `Close, ${dayWords(iso, nowMs)}`;
  const t = Date.parse(iso);
  return Number.isFinite(t) ? `${new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", hour: "numeric", minute: "2-digit" }).format(t)} ET` : "";
}

function Numbers({ s, prices }: { s: Stock; prices: boolean }) {
  const f = s.d?.fundamentals, cells: Array<[string, ReactNode, string]> = [];
  if (prices && s.move) cells.push(["Options allow for", `±${s.move.pct.toFixed(1)}%`, `by ${dayWords(s.move.expiry, s.nowMs)}`]);
  if (prices && s.report) cells.push(["Next report", dayWords(s.report, s.nowMs), s.avgMove ? `moved ${s.avgMove.toFixed(1)}% on average` : ""]);
  if (prices && f?.trailing_pe && f.trailing_pe > 0) cells.push(["Price to earnings", f.trailing_pe.toFixed(1), f.forward_pe && f.forward_pe > 0 ? `${f.forward_pe.toFixed(1)} on next year’s estimates` : ""]);
  if (s.fleet.total) cells.push(["Reactors running", `${s.fleet.running} of ${s.fleet.total}`, s.reactorDay ? dayWords(s.reactorDay, s.nowMs) : ""]);
  if (prices && s.d?.low_52 && s.d.high_52 && cells.length < 4) cells.push(["Past year", `${Math.round(s.d.low_52).toLocaleString("en-US")} to ${Math.round(s.d.high_52).toLocaleString("en-US")}`, "lowest and highest price"]);
  if (s.sites.length && cells.length < 4) cells.push(["Sites we follow", s.sites.length.toLocaleString("en-US"), kindCounts(s.sites).length === 1 ? `all ${s.sites[0].kind.toLowerCase()}` : kindCounts(s.sites).slice(0, 2).map((k) => `${k.n} ${k.kind.toLowerCase()}`).join(", ")]);
  const sales = s.statements.rows.find((r) => r.label === "Sales"), last = s.statements.columns.map((c, i) => ({ c, i })).filter((x) => !x.c.period.includes("Q")).pop();
  if (cells.length < 4 && sales && last && sales.cells[last.i] !== null) cells.push([`Sales in ${last.c.label}`, fmtAmount(sales.cells[last.i], "USD"), ""]);
  if (!cells.length) return null;
  return <dl className="sp-stats">{cells.slice(0, 4).map(([a, b, c]) => <div key={a}><dt>{a}{c && <small>{c}</small>}</dt><dd>{b}</dd></div>)}</dl>;
}

// ── sites ───────────────────────────────────────────────────────────────────
function MapBlock({ s, picked, onPick }: { s: Stock; picked: Site | null; onPick: (id: string) => void }) {
  const abroad = s.sites.filter((x) => !project(x.lat, x.lon)).length;
  return (
    <>
      <Suspense fallback={<div className="sp-map" />}><SiteMap sites={s.sites} picked={picked?.id ?? null} onPick={onPick} /></Suspense>
      <p className="sp-keys">
        {s.fleet.total > 0 && <><span><i style={{ background: "var(--sp-full)" }} />Reactors at full power</span><span><i style={{ background: "var(--sp-warm)" }} />Reduced</span><span><i style={{ background: "var(--sp-down)" }} />A reactor at 0%</span></>}
        {s.sites.some((x) => !x.units.length) && <span><i style={{ background: "var(--sp-full)" }} />Other sites</span>}
        {abroad > 0 && <span>{abroad} more outside this map</span>}
      </p>
    </>
  );
}
function SiteCard({ site, day, nowMs }: { site: Site; day: string | null; nowMs: number }) {
  return (
    <div className="sp-site">
      <h3>{site.name}</h3>
      <p className="sp-quiet">{site.kind}{site.mw ? `, ${Math.round(site.mw).toLocaleString("en-US")} megawatts` : ""}</p>
      {site.units.map((u) => (
        <div className="sp-unit" key={u.name}><span>{u.name}</span><span className="sp-barbox"><i style={{ width: `${Math.min(100, u.power ?? 0)}%` }} /></span>
          <b className={isDown(u) ? "sp-down" : isLow(u) ? "sp-warn" : ""}>{u.power === null ? "No report" : `${Math.round(u.power)}%`}</b></div>
      ))}
      {site.units.length > 0 && <p className="sp-src">Power {day ? `on ${dayWords(day, nowMs)}` : "today"}, Nuclear Regulatory Commission.</p>}
      {site.warning && <p className="sp-warnline"><b className="sp-warn">{site.warning.event}</b> {site.warning.ends ? `until ${asOf(site.warning.ends, true, nowMs)}` : "now"}. A warning isn’t an outage.</p>}
      <div className="sp-acts"><button type="button" className="sp-btn" onClick={() => toMap(site)}>See it on the live map</button></div>
    </div>
  );
}
/** The live map opens at the view it was left in: leave it at this site. The layers stay as they were. */
function toMap(site: Site): void {
  try {
    const was = readMapView(localStorage);
    localStorage.setItem(MAP_VIEW_KEY, JSON.stringify({ v: MAP_VIEW_VERSION, layers: was?.layers ?? FIRST_VISIT_LAYERS, camera: { lng: site.lon, lat: site.lat, zoom: 14, bearing: 0, pitch: 0 } }));
  } catch (e) { console.debug("stock page: the map view could not be stored, the map opens where it was", e); }
  window.location.hash = "#/data";
}
function runsWords(s: Stock, name: string): string {
  const kinds = kindCounts(s.sites), n = s.sites.length;
  if (n === 1) return `We follow one site that ${name} runs.`;
  const top = kinds.slice(0, 3).map((k) => `${k.n} ${k.kind.toLowerCase()}`);
  return `We follow ${n} sites that ${name} runs${kinds.length > 1 ? `: ${top.join(", ")}${kinds.length > 3 ? " and others" : ""}` : `, all ${kinds[0].kind.toLowerCase()}`}.`;
}
function Overview({ s, name, picked, onPick, prices, open }: { s: Stock; name: string; picked: Site | null; onPick: (id: string) => void; prices: boolean; open: (k: TabKey) => void }) {
  if (s.sites.length && picked) {
    return (
      <div className="sp-two">
        <section><h2>{s.sites.some((x) => x.mw) ? "Where it makes its power" : "Where it works"}</h2><p className="sp-lead">{runsWords(s, name)} Tap one to see it.</p><MapBlock s={s} picked={picked} onPick={onPick} /></section>
        <section><SiteCard site={picked} day={s.reactorDay} nowMs={s.nowMs} /><Short s={s} open={open} /></section>
      </div>
    );
  }
  return (
    <div className="sp-two">
      <section><h2>{prices ? "Latest news" : "Insiders"}</h2>{prices ? <Headlines s={s} max={6} /> : <InsiderList s={s} max={6} />}</section>
      <section>{s.move && <><h2>What option prices allow for</h2><p className="sp-lead">About {s.move.pct.toFixed(1)}% either way by {dayWords(s.move.expiry, s.nowMs)}. That is what options cost today, not our forecast.</p><button type="button" className="sp-link" style={{ marginBottom: 28 }} onClick={() => open("options")}>See it by date</button></>}<Short s={s} open={open} first /></section>
    </div>
  );
}
function Short({ s, open, first }: { s: Stock; open: (k: TabKey) => void; first?: boolean }) {
  const sales = salesSentence(s.statements), buys = s.insiders.filter((r) => r.kind === "open_market_buy").length, sells = s.insiders.filter((r) => r.kind === "open_market_sale").length;
  if (!sales && !s.insiders.length && !s.loading.facts) return first ? <p className="sp-lead">{s.failed.facts ? "Its filings didn’t load. They will be asked for again." : "No results filed under this symbol. Funds don’t file them."}</p> : null;
  return (
    <div className={first ? "" : "sp-short"}>
      <h2>The company</h2>
      {s.loading.facts && !sales ? <p className="sp-lead">Reading its filings.</p> : sales && <p className="sp-lead">{sales}</p>}
      {sales && <button type="button" className="sp-link" onClick={() => open("company")}>See the numbers</button>}
      {buys + sells > 0 && <><p className="sp-lead" style={{ marginTop: 18 }}>{insiderWords(buys, sells)}</p><button type="button" className="sp-link" onClick={() => open("buying")}>See who</button></>}
    </div>
  );
}
const count = (n: number) => ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][n] ?? String(n);
/** From the last thing each insider reported, so it says so. */
function insiderWords(buys: number, sells: number): string {
  if (buys && sells) return `Going by each insider’s latest report, ${count(buys)} bought and ${count(sells)} sold.`;
  return `Going by each insider’s latest report, ${count(buys || sells)} ${buys ? "bought" : "sold"} and none ${buys ? "sold" : "bought"}.`;
}
function Sites({ s, name, picked, onPick }: { s: Stock; name: string; picked: Site | null; onPick: (id: string) => void }) {
  const [all, setAll] = useState(false);
  const rows = [...s.sites].sort((a, b) => b.units.length - a.units.length || (b.mw ?? 0) - (a.mw ?? 0)), show = all ? rows : rows.slice(0, 20);
  return (
    <>
      <div className="sp-two">
        <section><h2>{s.fleet.total ? `${s.fleet.running} of ${s.fleet.total} reactors are running` : `${s.sites.length} ${s.sites.length === 1 ? "site" : "sites"}`}</h2><p className="sp-lead">{runsWords(s, name)}</p><MapBlock s={s} picked={picked} onPick={onPick} /></section>
        {picked && <SiteCard site={picked} day={s.reactorDay} nowMs={s.nowMs} />}
      </div>
      <div className="sp-sitelist">
        {show.map((x) => (
          <button key={x.id} type="button" aria-pressed={picked?.id === x.id} onClick={() => onPick(x.id)}>
            <b>{x.name}</b><span>{x.kind}</span><span>{x.mw ? `${Math.round(x.mw).toLocaleString("en-US")} MW` : ""}</span>
            <span className={toneOf(x) === "down" ? "sp-down" : toneOf(x) === "low" || (x.warning && !x.units.length) ? "sp-warn" : ""}>{x.units.length ? x.units.map((u) => (u.power === null ? "no report" : `${Math.round(u.power)}%`)).join(" · ") : x.warning ? x.warning.event : ""}</span>
          </button>
        ))}
      </div>
      {rows.length > 20 && <button type="button" className="sp-btn" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Show the biggest 20" : `Show all ${rows.length}`}</button>}
      <p className="sp-note">Only sites we have matched to {name} are here, so some may be missing. Some plants have other part-owners. Locations: World Resources Institute and the US Energy Information Administration. Warnings: National Weather Service.</p>
    </>
  );
}

// ── options, company, buying, news ──────────────────────────────────────────
function Options({ s, sym }: { s: Stock; sym: string }) {
  const m = s.move, past = optionsAgainstPast(m?.iv, s.d?.rv20), max = Math.max(1, ...s.moves.map((x) => x.pct));
  if (!m) return <p className="sp-lead">{s.loading.price ? "Reading option prices." : `No option prices for ${sym} right now.`}</p>;
  return (
    <>
      <div className="sp-two">
        <section>
          <h2>What option prices allow for by {dayWords(m.expiry, s.nowMs)}</h2>
          <p className="sp-lead">Traders are paying for a move of about {m.pct.toFixed(1)}% either way{m.low !== null ? `, from ${money(m.low)} to ${money(m.high)}` : ""}. That is what options cost today, not our forecast.</p>
          {past && <p className="sp-lead">{past}</p>}
          <div className="sp-acts"><a className="sp-btn" href={`#/analyze/options/${sym}`}>Open every option tool</a></div>
        </section>
        <section>
          <h2>By date</h2>
          <div className="sp-moves">{s.moves.slice(0, 8).map((x) => <div key={x.expiry} data-on={x === m || undefined}><span>{dayWords(x.expiry, s.nowMs)}</span><span className="sp-barbox"><i style={{ width: `${(x.pct / max) * 100}%` }} /></span><b>±{x.pct.toFixed(1)}%</b></div>)}</div>
        </section>
      </div>
      <p className="sp-note">Worked out from the price of an option at today’s stock price, scaled to the days left. Educational, not advice. Options can lose all of what you pay for them.</p>
    </>
  );
}
function Statements({ s, prices }: { s: Stock; prices: boolean }) {
  const t = s.statements, sentence = salesSentence(t), missing = missingQuarter(t, s.nowMs), f = s.d?.fundamentals;
  const [all, setAll] = useState(false);
  const pays: Array<[string, string]> = prices && f ? ([
    ["Price to earnings", f.trailing_pe && f.trailing_pe > 0 ? f.trailing_pe.toFixed(1) : ""], ["Company worth at today’s price", f.market_cap ? fmtAmount(f.market_cap, "USD") : ""],
    ["Dividend", f.div_yield ? `${f.div_yield.toFixed(1)}% a year` : ""], ["Swings against the market", f.beta ? `${f.beta.toFixed(1)} times` : ""],
    ["Shares sold short", f.short_pct_float ? `${f.short_pct_float.toFixed(1)}% of those trading` : ""],
  ] as Array<[string, string]>).filter(([, v]) => v) : [];
  const rows = all ? t.rows : t.rows.filter((r) => ["Sales", "Profit from the business", "Profit after everything", "Cash", "Long-term debt"].includes(r.label));
  if (!t.rows.length && !pays.length) return <p className="sp-lead">{s.loading.facts ? "Reading its filings." : s.failed.facts ? "Its filings didn’t load. They will be asked for again." : "We hold no results filed by this company. Funds and foreign companies often file in another form."}</p>;
  return (
    <>
      <div className={pays.length ? "sp-two" : ""}>
        {t.rows.length > 0 && (
          <section>
            <h2>{sentence ?? "What it reported"}</h2>
            <div className="sp-scroll" tabIndex={0} role="region" aria-label="Reported results">
              <table className={`sp-table${t.columns.length > 3 ? " four" : ""}`}><thead><tr><th scope="col">US dollars</th>{t.columns.map((c) => <th key={c.period} scope="col">{c.label}</th>)}</tr></thead>
                <tbody>{rows.map((r) => <tr key={r.label}><th scope="row">{r.label}</th>{r.cells.map((c, i) => <td key={t.columns[i].period} className={c !== null && c < 0 ? "sp-down" : ""}>{c === null ? "" : fmtAmount(c, "USD")}</td>)}</tr>)}</tbody></table>
            </div>
            <div className="sp-acts">
              {t.rows.length > rows.length || all ? <button type="button" className="sp-btn" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Show less" : "Show the full statements"}</button> : null}
              {t.filing && <a className="sp-btn" href={t.filing} target="_blank" rel="noopener noreferrer">Open the filing</a>}
            </div>
          </section>
        )}
        {pays.length > 0 && <section><h2>What you pay for it</h2><dl className="sp-kv">{pays.map(([a, b]) => <div key={a}><dt>{a}</dt><dd>{b}</dd></div>)}</dl></section>}
      </div>
      <p className="sp-note">The results are the company’s own figures from its SEC filings.{missing ? ` Our record doesn’t have ${missing} yet, so a newer report may be out.` : ""}</p>
    </>
  );
}
function InsiderList({ s, max }: { s: Stock; max: number }) {
  if (!s.insiders.length) return <p className="sp-lead">{s.loading.graph ? "Reading insider filings." : s.failed.graph ? "Insider filings didn’t load. They will be asked for again." : "Our record has no filing by an insider here. It starts in July 2026 and doesn’t hold every one."}</p>;
  return (
    <ul className="sp-rows">{s.insiders.slice(0, max).map((r) => (
      <li key={r.key}><div><p><b>{r.name}</b> <span className="sp-quiet">{r.role}</span></p><p className={r.kind === "open_market_buy" ? "sp-up" : ""}>{kindWords(r.kind)}{r.shares ? `, ${Math.round(r.shares).toLocaleString("en-US")} shares` : ""}{r.price ? ` at ${money(r.price)}` : ""}</p></div>
        <p className="sp-quiet">{r.url ? <a href={r.url} target="_blank" rel="noopener noreferrer">{dayWords(r.day, s.nowMs)}</a> : dayWords(r.day, s.nowMs)}</p></li>
    ))}</ul>
  );
}
function Buying({ s, prices }: { s: Stock; prices: boolean }) {
  const buys = s.insiders.filter((r) => r.kind === "open_market_buy").length, sells = s.insiders.filter((r) => r.kind === "open_market_sale").length;
  const f = s.d?.fundamentals;
  const [all, setAll] = useState(false);
  return (
    <div className={prices && f?.short_pct_float ? "sp-two" : "sp-one"}>
      <section>
        <h2>Insiders</h2>
        {s.insiders.length > 0 && <p className="sp-lead">{buys + sells ? insiderWords(buys, sells) : "Our record has nobody buying or selling on the open market."}</p>}
        <InsiderList s={s} max={all ? 200 : 10} />
        {s.insiders.length > 10 && <button type="button" className="sp-btn" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Show the newest 10" : `Show all ${s.insiders.length}`}</button>}
        <p className="sp-note">{s.insiders.length > 0 && "The last thing each insider reported, from our record. It starts in July 2026 and doesn’t hold every filing. "}These are SEC Form 4 reports. Shares given as pay and shares kept back for tax aren’t a choice to buy or sell.</p>
      </section>
      {prices && f?.short_pct_float ? (
        <section><h2>Short sellers</h2><p className="sp-lead">People betting that the price falls.</p><dl className="sp-kv">
          <div><dt>Shares sold short</dt><dd>{f.short_pct_float.toFixed(1)}% of those trading</dd></div>
          {f.short_ratio ? <div><dt>Days of usual trading to buy them back</dt><dd>{f.short_ratio.toFixed(1)}</dd></div> : null}
        </dl></section>
      ) : null}
    </div>
  );
}
function Headlines({ s, max }: { s: Stock; max: number }) {
  if (!s.headlines.length) return <p className="sp-lead">{s.loading.news ? "Reading the news." : s.failed.news ? "The news didn’t load. It will be asked for again." : "No recent headlines."}</p>;
  return <ul className="sp-rows">{s.headlines.slice(0, max).map((h) => <li key={h.url}><div><p><a className="sp-head" href={h.url} target="_blank" rel="noopener noreferrer">{h.title}</a></p><p className="sp-quiet">{h.source}, {dayWords(h.at, s.nowMs)}</p></div></li>)}</ul>;
}
function News({ s, prices }: { s: Stock; prices: boolean }) {
  const cik = s.company?.cik, sec = (type: string) => `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=${cik}&type=${type}&owner=exclude&count=40`;
  const filings: Array<[string, string, string]> = cik ? [["Company news filed with the SEC", "Form 8-K", sec("8-K")], ["Quarterly results", "Form 10-Q", sec("10-Q")], ["Yearly results", "Form 10-K", sec("10-K")]] : [];
  return (
    <div className={prices ? "sp-two" : "sp-one"}>
      {prices && <section><h2>News</h2><Headlines s={s} max={20} /></section>}
      <section>
        <h2>Filings</h2>
        {filings.length ? <ul className="sp-rows">{filings.map(([a, b, u]) => <li key={b}><div><p><a className="sp-head" href={u} target="_blank" rel="noopener noreferrer">{a}</a></p><p className="sp-quiet">{b}, on the SEC’s own site</p></div></li>)}</ul>
          : <p className="sp-lead">{s.loading.facts ? "Reading its filings." : "We hold no filings under this symbol."}</p>}
      </section>
    </div>
  );
}
