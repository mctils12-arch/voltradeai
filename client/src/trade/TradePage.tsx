// Trade cockpit (2026-10-29, human: "it needs to look like the bot UI but have
// the functionality of what's there and no duplicates"). One full-bleed page
// under the site nav on the SAME engine as the bot page (client/src/cockpit/:
// grid per viewport tier, panel chrome, hold / pin / float / zoom, FLIP on
// frameCore) and the same moving world map behind it (TradeBackdrop).
//
// One look-up box owns the symbol (lib/activeTicker); every panel reads it.
// The panels are the existing features, each exactly once:
//   kpi        the symbol's numbers (price, vol, VRP, flow, verdict, range)
//   options    Options & Volatility (analyze.tsx's pieces, no page of its own)
//   stock      Research verdict · fundamentals · earnings & sentiment
//   smart      Smart Money (InsightsView)        structure  Structure (InsightsView)
//   screener   the one market scanner           watchlist  the tracked names
//   news       headlines, filtered to the symbol plan       Trade plan · Taxes
//   etf        ETF Builder, loaded on demand (its fetch costs seconds)
// The old Trade tabs stay as hash routes and phone tabs: a tool tab zooms its
// panel (zones.ts panelForTab); the analyze sections pick a panel.
// 2026-11-06 (the port onto tonight's tip): what the old Analyze and Scanner
// pages showed and the first cut of this page had dropped is back — the live
// price bar (day range, volume, market cap, beta) in Stock · Fundamentals, the
// reason no spread is ranked (spreadsEmpty.ts, never "none cleared the bar"
// when the chain had no live quotes), the options disclaimer, the sector
// heatmap whenever the screener has room (zoomed or a window), and the look-up
// box in the zoomed view (a tool tab like Research had no way to enter a symbol).
// HEAVY LOADS (2026-11-06, keep the system alive: the server's heap is ~2.7 GB
// and it OOM-restarted tonight): a look-up runs ONE Python process, the shared
// /api/analyze. Research (python -m alphadesk), Smart Money + Structure
// (insights.py, one run) and the ETF builder each wait for their own
// "Load … for <SYM>" press, and a new look-up clears every press
// (trade/heavyLoads.ts). The Stock panel opens on Fundamentals (the analyze
// data already loaded), on Research only from the Research tab.
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { gridStyle } from "@/cockpit/zoneModel";
import { useCockpitLayout } from "@/cockpit/useCockpitLayout";
import { useTier } from "@/cockpit/useTier";
import { useNowWhile } from "@/cockpit/useNow";
import { useFlip } from "@/cockpit/useFlip";
import { FloatWin } from "@/cockpit/FloatWin";
import { PanelBoundary } from "@/cockpit/PanelBoundary";
import { Panel, LookupBox, NotRecorded, ICONS } from "@/bot/panels";
import { extractErrorMessage } from "@/lib/errorText";
import { spreadsEmptyMessage } from "@/lib/spreadsEmpty";
import { getActiveTicker, setActiveTicker, subscribeActiveTicker } from "@/lib/activeTicker";
import { resetTradeBackdrop, setTradeBackdrop } from "@/lib/tradeBackdrop";
// the hero tile states its PRICE's own as-of (2026-11-11): "alpaca · 2 s" read as fresh while the price was the previous close
import { priceAsOfLabel } from "@/lib/liveRefresh";
import { keepGood, staleLine, type Kept } from "@/lib/refreshWords";
import { walkTabs } from "@/lib/tabKeys";
import {
  useAnalyze, AnalyzeEmptyState, RecommendationCard, VolSurfaceChart, VolMetricsPanel, EdgeFactorsPanel,
  SentimentPanel, EarningsIntelPanel, FundamentalsPanel, ValuationPanel, SpreadCard, LivePriceBar,
} from "@/pages/analyze";
import InsightsView from "@/pages/InsightsView";
import ETFBuilderView from "@/pages/ETFBuilderView";
import { ScannerBody } from "@/pages/scanner";
import { NewsBody } from "@/pages/news";
import { WatchlistBody } from "@/pages/watchlist";
import { ResearchBody } from "@/pages/research";
import { verdictTone } from "@/lib/verdictTone";
import { actionWords, atExpiry, plainWords, signalWords, spreadAgainstRead } from "@/lib/tradeWords";
import { Button, Direction, Facts, Figure, Group, Meter, Notice } from "@/components/house";
import { TRADE_PANEL_IDS, TRADE_TEMPLATES, TRADE_TITLES, panelForTab, type AnalyzeSectionId, type TradePanelId, type TradeTab } from "./zones";
import TradeSheet from "./TradeSheet";
import { routeForSection, sectionForRoute, type SectionId } from "./tradeSections";
import { NOT_A_SYMBOL, lookupStatus, symbolFromInput } from "./lookupWords";
import { KeptForms } from "./KeptForms";
import { PlannerBody } from "@/pages/planner";
import { TaxesBody } from "@/pages/taxes";
import { NO_REQUESTS, isRequested, requestLoad, type HeavyLoad, type HeavyRequests } from "./heavyLoads";

const MINUS = "−";
const fmtPx = (n: number | null | undefined, d = 2) => (n === null || n === undefined || !Number.isFinite(n) ? "—" : n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const fmtSignedPct = (n: number | null | undefined, d = 2) => (n === null || n === undefined || !Number.isFinite(n) ? "—" : `${n < 0 ? MINUS : "+"}${Math.abs(n).toFixed(d)}%`);

/** Small in-panel tab row (the cockpit vocabulary has none; .vt-bot-tabs in index.css). */
function Tabs<T extends string>({ value, onChange, items }: { value: T; onChange: (v: T) => void; items: readonly { id: T; label: string }[] }) {
  return (
    <div className="vt-bot-tabs" role="tablist" onKeyDown={walkTabs}>
      {items.map((it) => (
        <button key={it.id} type="button" role="tab" className="vt-bot-tab" aria-selected={value === it.id} tabIndex={value === it.id ? 0 : -1} data-active={value === it.id ? "true" : undefined} onClick={() => onChange(it.id)}>{it.label}</button>
      ))}
    </div>
  );
}

function Tile({ label, value, sub, hero }: { label: ReactNode; value: ReactNode; sub?: ReactNode; hero?: boolean }) {
  return (
    <div className="vt-bot-panel">
      <div style={{ minWidth: 0, flex: "1 1 auto" }}>
        <div className="vt-bot-eb">{label}</div>
        <div className={hero ? "vt-bot-hero" : "vt-bot-kpiv"}>{value}</div>
        {sub ? <div className="vt-bot-t3 vt-bot-m" style={{ fontSize: 11, lineHeight: 1.35 }}>{sub}</div> : null}
      </div>
    </div>
  );
}

const VIEW_KEY = "vt-trade-view";
function readView(): "page" | "panels" {
  try { return localStorage.getItem(VIEW_KEY) === "panels" ? "panels" : "page"; }
  catch (err) { console.debug("trade: the view choice cannot be read", err); return "page"; }
}
function writeView(v: "page" | "panels"): void {
  try { localStorage.setItem(VIEW_KEY, v); } catch (err) { console.debug("trade: the view choice is kept for this visit only", err); }
}
/** One line for a screen reader, always on the page: the look-up is running, then it landed. The price goes on
 *  moving; the line is said once per look-up. */
function LookupStatus({ sym, loading, price }: { sym: string | null; loading: boolean; price: number | null }) {
  const landed = useRef<{ sym: string; line: string } | null>(null);
  const line = lookupStatus(sym, loading, price);
  if (sym && price !== null) { if (landed.current?.sym !== sym) landed.current = { sym, line }; } else landed.current = null;
  return <p className="sr-only" role="status">{landed.current?.line ?? line}</p>;
}

export default function TradePage({ tab, section, menuPress = 0, authenticated, isOwner }: { tab: TradeTab; section: AnalyzeSectionId; /** counts menu choices: choosing the open one again still opens it */ menuPress?: number; authenticated: boolean; isOwner: boolean }) {
  const sym = useSyncExternalStore(subscribeActiveTicker, getActiveTicker, getActiveTicker);
  const q = useAnalyze(sym);
  // a refresh that fails leaves the last good figures where they are, with their time
  const kept = useRef<Kept<NonNullable<typeof q.data>> | null>(null);
  kept.current = keepGood(kept.current, sym, q.data, q.dataUpdatedAt);
  const data = kept.current?.data;
  const didNotLoad = q.isError || !!q.data?.error;
  const askAgain = q.refetch;
  // the page (TradeSheet) or the ten panels at once; the page is what opens, and the choice is remembered
  const [view, setViewState] = useState<"page" | "panels">(readView);
  const setView = useCallback((v: "page" | "panels") => { setViewState(v); writeView(v); }, []);
  // only the panels show an age that counts up; the page would be drawn again every second for nothing
  const now = useNowWhile(view === "panels");
  const { tier, w: pageW, h: pageH, touch } = useTier();
  const rootRef = useRef<HTMLDivElement>(null);

  // the moving map behind the page (TradeBackdrop, mounted by the shell):
  // burst while fetching, beacon on the symbol once loaded, idle on leave
  useEffect(() => { setTradeBackdrop({ isLoading: q.isLoading, hasData: !!data, ticker: sym }); }, [q.isLoading, data, sym]);
  useEffect(() => () => { resetTradeBackdrop(); }, []);

  // one look-up box; "/" focuses it like the bot page
  const [lookup, setLookup] = useState(sym ?? "");
  const lookupRef = useRef<HTMLInputElement | null>(null);
  /** what was typed is no symbol: said until the box changes */
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => { setLookup(sym ?? ""); setProblem(null); }, [sym]);
  const typeLookup = useCallback((v: string) => { setLookup(v); setProblem(null); }, []);
  const runLookup = useCallback((raw: string) => {
    const t = symbolFromInput(raw);
    if (!t) { setProblem(NOT_A_SYMBOL); return; }
    setLookup(t); setProblem(null);
    if (t === sym && didNotLoad) void askAgain(); // the page says to try again: the same symbol asks again
    else setActiveTicker(t);
  }, [sym, didNotLoad, askAgain]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !(t instanceof HTMLInputElement) && !(t instanceof HTMLTextAreaElement) && !t?.isContentEditable) { e.preventDefault(); lookupRef.current?.focus(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const tpl = TRADE_TEMPLATES[tier];
  const lookupBox = <LookupBox value={lookup} onChange={typeLookup} onSubmit={() => runLookup(lookup)} busy={q.isLoading} inputRef={lookupRef} reads={symbolFromInput} hint={NOT_A_SYMBOL} />;

  // data ticks: the analyze query is the page's pulse (bodies fetch on their own)
  const tickCount = useRef(0); const lastUpdated = useRef(q.dataUpdatedAt);
  if (q.dataUpdatedAt !== lastUpdated.current) { lastUpdated.current = q.dataUpdatedAt; tickCount.current += 1; }

  const L = useCockpitLayout<TradePanelId>({
    ids: TRADE_PANEL_IDS, titles: TRADE_TITLES, tier, touch, page: { w: pageW, h: pageH }, rootRef,
    paneId: null, tickCount: tickCount.current,
  });

  // the old tabs: a tool tab zooms its panel, an analyze section picks one
  useEffect(() => {
    const { panel, zoom } = panelForTab(tab, section);
    L.setFlags((f) => ({ ...f, zoomed: zoom && panel ? panel : null, floating: zoom && panel ? f.floating.filter((x) => x !== panel) : f.floating }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab, section]);

  // in-panel tabs (the Stock panel opens on Fundamentals, which reads the analyze data already loaded; on
  // Research from the Research tab)
  const [stockTab, setStockTab] = useState<"research" | "fundamentals" | "events">(tab === "research" ? "research" : "fundamentals");
  useEffect(() => {
    if (tab === "research") setStockTab("research");
    else if (tab === "analyze" && section === "fundamentals") setStockTab("fundamentals");
    else if (tab === "analyze" && section === "earnings") setStockTab("events");
  }, [tab, section]);
  const [planTab, setPlanTab] = useState<"plan" | "taxes">(tab === "taxes" ? "taxes" : "plan");
  useEffect(() => { if (tab === "taxes") setPlanTab("taxes"); if (tab === "planner") setPlanTab("plan"); }, [tab]);
  // HEAVY LOADS (trade/heavyLoads.ts): research, insights and the ETF builder each run a Python process on the
  // server, so none starts on a look-up — each waits for its panel's press, for the symbol open at the press; a
  // new look-up clears them all
  const [heavy, setHeavy] = useState<HeavyRequests>(NO_REQUESTS);
  useEffect(() => { setHeavy(NO_REQUESTS); }, [sym]);
  const loadNow = useCallback((what: HeavyLoad) => { if (sym) setHeavy((h) => requestLoad(h, what, sym)); }, [sym]);
  /** a heavy panel before its press: what it loads, and the one control that loads it */
  const onRequest = (what: HeavyLoad, label: string, note: string) => (
    <div className="vt-bot-empty" data-load={what}>
      <span>{note}</span>
      <Button onClick={() => loadNow(what)}>{label}</Button>
    </div>
  );
  const pick = useCallback((t: string) => { const s = symbolFromInput(t); if (s) setActiveTicker(s); }, []);
  /** the panel has room: it fills the page (zoomed) or is a window over it */
  const roomy = (id: TradePanelId) => L.flags.zoomed === id || L.flags.floating.includes(id);

  const [sheet, setSheet] = useState<SectionId>(() => sectionForRoute(tab, section));
  useEffect(() => { setSheet(sectionForRoute(tab, section)); }, [tab, section, menuPress]);
  const openSection = useCallback((id: SectionId) => {
    setSheet(id);
    const to = routeForSection(id, sym);
    if (window.location.hash !== to) window.location.hash = to;
  }, [sym]);

  const ageMs = kept.current ? Math.max(0, now - kept.current.at) : null;
  const rec = data?.recommendation;
  const ef = data?.edge_factors;
  const atmIv = data?.atm_iv ?? null;
  const rv20 = data?.rv20 ?? null;
  const vrp = data?.vrp ?? null;
  const vrpWord = data?.vrp_regime ?? null;
  const change = data?.price_change_pct ?? null;
  const hi52 = data?.high_52 ?? null, lo52 = data?.low_52 ?? null;
  const range = data && hi52 !== null && lo52 !== null && hi52 > lo52 ? Math.max(0, Math.min(100, ((data.spot - lo52) / (hi52 - lo52)) * 100)) : null;

  const needsSym = (what: string) => <div className="vt-bot-empty">{what} will show here once a symbol is open. Type one in the look-up box, or press /.</div>;
  const loading = <div className="vt-bot-empty">Loading {sym}…</div>;
  const stale = data && didNotLoad && kept.current ? <Notice tone="warn">{staleLine(kept.current.at)}</Notice> : null;
  const failed = didNotLoad && !data ? <Notice tone="bad" title={`${sym} did not load`}>{q.data?.error ?? extractErrorMessage(q.error, "Try the look-up again.")}</Notice> : null;

  const stockBody: Record<"research" | "fundamentals" | "events", ReactNode> = {
    research: (isRequested(heavy, "research", sym) ? <ResearchBody ticker={sym} /> : onRequest("research", `Load research for ${sym}`, `A verdict on ${sym} from six weighted parts: fundamentals, valuation, supply and demand, market context, SEC filings and options. It takes several seconds.`)),
    fundamentals: (data ? <>{stale}{data.fundamentals ? <><LivePriceBar f={data.fundamentals} spot={data.spot} high52={data.high_52} low52={data.low_52} /><FundamentalsPanel f={data.fundamentals} /></> : <NotRecorded what="no fundamentals" />}{data.valuation ? <ValuationPanel valuation={data.valuation} /> : null}</> : failed ?? loading),
    events: (data ? <>{stale}{data.earnings_intel ? <EarningsIntelPanel intel={data.earnings_intel} /> : <NotRecorded what="no earnings history" />}{data.sentiment ? <SentimentPanel sentiment={data.sentiment} /> : <NotRecorded what="no sentiment read" />}</> : failed ?? loading),
  };
  const freshBody: Record<TradePanelId, ReactNode> = {
    kpi: null,
    options: !sym ? <AnalyzeEmptyState /> : failed ?? (!data ? loading : (
      <>
        {stale}
        {view === "page" ? null : data.recommendation ? <RecommendationCard rec={data.recommendation} ticker={data.ticker} /> : <NotRecorded what="no recommendation in this read" />}
        <Group title="Top scored spread" meta={`${data.spread_count ?? data.top_spreads?.length ?? 0} scored`}>
          {data.top_spreads?.[0] ? (
            <>
              {spreadAgainstRead(data.recommendation?.action, data.top_spreads[0].type) ? <p className="vt-h-note" data-testid="spread-against-read">{spreadAgainstRead(data.recommendation?.action, data.top_spreads[0].type)}</p> : null}
              <SpreadCard spread={data.top_spreads[0]} rank={1} />
            </>
          ) : (() => {
            // why nothing is ranked (spreadsEmpty.ts): no live two-sided quotes, or no buildable spread
            const m = spreadsEmptyMessage(data.ticker, !!data.vol_surface?.length);
            return <div data-testid="spreads-empty"><Notice title={m.title}>{m.body}</Notice></div>;
          })()}
        </Group>
        <Group title="Volatility">
          {data.vrp_signal ? <p className="vt-h-body" style={{ marginTop: 0 }}>{plainWords(data.vrp_signal)}</p> : null}
          {/* the bars below draw the same four figures when the metrics came */}
          {data.vol_metrics ? null : (
            <Facts items={[
              { label: "10 days", value: `${fmtPx(data.rv10, 1)}%` },
              { label: "20 days", value: `${fmtPx(data.rv20, 1)}%` },
              { label: "30 days", value: `${fmtPx(data.rv30, 1)}%` },
              { label: "Implied", value: `${fmtPx(data.atm_iv, 1)}%` },
            ]} />
          )}
        </Group>
        {data.vol_surface?.length ? <VolSurfaceChart data={data.vol_surface} /> : null}
        {ef ? <EdgeFactorsPanel ef={ef} spot={data.spot} expiry={data.positioning_expiry} /> : null}
        {data.vol_metrics ? <VolMetricsPanel metrics={data.vol_metrics} skew={data.skew} atm_iv={data.atm_iv} rv20={data.rv20} expiry={data.positioning_expiry} /> : null}
        {(data.top_spreads?.length ?? 0) > 1 ? (
          <Group title="More ranked spreads">
            {data.top_spreads.slice(1).map((s, i) => <SpreadCard key={i + 1} spread={s} rank={i + 2} />)}
          </Group>
        ) : null}
        <p className="vt-h-legal">For educational purposes only. Not financial advice. Options trading involves substantial risk of loss. Always consult a licensed financial professional before trading.</p>
      </>
    )),
    stock: !sym ? needsSym("The stock") : (
      <>
        <Tabs value={stockTab} onChange={setStockTab} items={[{ id: "research", label: "Research" }, { id: "fundamentals", label: "Fundamentals" }, { id: "events", label: "Earnings and sentiment" }]} />
        {stockBody[stockTab]}
      </>
    ),
    smart: !sym ? needsSym("Smart money") : isRequested(heavy, "insights", sym) ? <InsightsView ticker={sym} filter="smart-money" /> : onRequest("insights", `Load smart money for ${sym}`, `Insiders, institutions and options flow for ${sym}. Loading this fills Structure too.`),
    structure: !sym ? needsSym("Structure") : isRequested(heavy, "insights", sym) ? <InsightsView ticker={sym} filter="structure" /> : onRequest("insights", `Load structure for ${sym}`, `Float, short interest, support and resistance for ${sym}. Loading this fills Smart money too.`),
    // the sector heatmap needs room: dropped in the column slot, back when the screener is zoomed (the Scanner tab) or a window
    screener: <ScannerBody onSelectTicker={pick} compact={!roomy("screener")} />,
    watchlist: <WatchlistBody onSelectTicker={pick} authenticated={authenticated} />,
    news: <NewsBody ticker={sym} onSelectTicker={pick} />,
    plan: (
      <>
        <Tabs value={planTab} onChange={setPlanTab} items={[{ id: "plan", label: "Trade plan" }, { id: "taxes", label: "Taxes" }]} />
        <KeptForms open={planTab} sym={sym} plan={PlannerBody} taxes={TaxesBody} />
      </>
    ),
    etf: !sym ? needsSym("The ETF builder") : isRequested(heavy, "etf", sym) ? <ETFBuilderView ticker={sym} /> : onRequest("etf", `Load ETF holdings for ${sym}`, `Holdings, cost drag and replication, if ${sym} is an ETF. It takes several seconds.`),
  };
  const body = L.heldBodies(freshBody, now);

  const metaFor = (id: TradePanelId): ReactNode => {
    if (!data) return undefined;
    if (id === "options") return data.data_source ?? undefined;
    if (id === "stock") return data.company_name && data.company_name !== data.ticker ? data.company_name : undefined;
    return undefined;
  };
  const panelEl = (id: TradePanelId, extraStyle?: React.CSSProperties): ReactNode => {
    if (id === "kpi") return null;
    // no pane route for the Trade world yet (the shell renders #/bot/pane/* only), so no pop-out control
    const c = { ...L.chrome(id, now), canPop: false };
    // the SLOT carries the column share and any cap (maxHeight); the panel fills its slot — a cap on
    // both left a hole under the panel (the bot page found the same, harness 2026-10-21/22)
    // the age is the analyze query's, so only the panels that read it show it (Smart Money and Structure read
    // insights, loaded on request by their own body: they claim no age rather than borrow this one)
    const common = { chrome: c, ageMs: id === "options" || id === "stock" ? ageMs : null, style: { ...extraStyle, flex: "1 1 auto", minHeight: 0, maxHeight: undefined } };
    const title = id === "options" && sym ? `${TRADE_TITLES[id]}, ${sym}` : TRADE_TITLES[id];
    // the look-up box lives in the hero panel's header on the desktop grid; the phone stack gives it its
    // own row above the panels (the header there has the touch-size controls and no room), and the zoomed
    // view carries it in its bar — a tool tab zooms a panel that needs a symbol (Research's Stock, the ETF
    // Builder), so the box must stay reachable there. One box in every layout.
    const status = id === "options" && !tpl.scrolls && !L.flags.zoomed ? lookupBox : undefined;
    // one body's render error stays in its panel (PanelBoundary); a new symbol retries
    return <Panel {...common} title={title} status={status} meta={metaFor(id)} scroll><PanelBoundary resetKey={sym ?? ""}>{body(id)}</PanelBoundary></Panel>;
  };
  const slot = (id: TradePanelId, extraStyle?: React.CSSProperties): ReactNode => L.flags.floating.includes(id)
    ? <div key={id} ref={L.slotRef(id)} className="vt-bot-ghost" role="button" tabIndex={0} onClick={() => L.onDock(id)} onKeyDown={(e) => { if (e.key === "Enter") L.onDock(id); }} style={extraStyle}>{TRADE_TITLES[id]} is open as a window. Click to put it back.</div>
    : <div key={id} ref={L.slotRef(id)} style={{ display: "flex", flexDirection: "column", minHeight: 0, minWidth: 0, ...extraStyle }}>{panelEl(id, extraStyle)}</div>;

  /** a section of the page: the same body the panel of that name shows. Plan and Taxes are always in it, hidden
   *  once another section is open, so what was typed there is still there on the way back. */
  const sectionBody = (id: SectionId): ReactNode => (
    <>
      {id === "plan" || id === "taxes" ? null : id === "fundamentals" ? stockBody.fundamentals : id === "earnings" ? stockBody.events
        : id === "research" ? stockBody.research : id === "screener" ? <ScannerBody onSelectTicker={pick} /> : freshBody[id]}
      <KeptForms open={id === "plan" || id === "taxes" ? id : null} sym={sym} plan={PlannerBody} taxes={TaxesBody} />
    </>
  );
  const status = <LookupStatus sym={sym} loading={q.isLoading} price={data?.spot ?? null} />;

  const layoutKey = `${tier}|${L.flags.zoomed ?? ""}|${L.flags.floating.join(",")}`;
  useFlip(layoutKey, L.slots);

  const kpi = (
    <div className="vt-bot-kpi vt-bot-area-kpi" data-testid="trade-kpi" data-empty={sym ? undefined : "true"}>
      <Tile label={sym ? <>{sym}{data?.company_name && data.company_name !== sym ? `, ${data.company_name}` : null}</> : "Symbol"} hero
        value={sym ? (data ? <>${fmtPx(data.spot)} <span style={{ fontSize: 14 }}><Figure tone={(change ?? 0) < 0 ? "down" : change ? "up" : undefined}>{fmtSignedPct(change)}</Figure></span></> : q.isLoading ? "…" : "—") : "—"}
        sub={problem ? <span role="alert" className="vt-bot-r">{problem}</span> : sym ? (data ? (priceAsOfLabel(data) || `${data.data_source ?? "chain"}${ageMs !== null ? `, ${Math.round(ageMs / 1000)} s ago` : ""}`) : "Type a symbol, or press /") : "One symbol fills every panel"} />
      <Tile label="Verdict" value={rec ? <Direction tone={verdictTone(rec.action)} size={18}>{actionWords(rec.action)}</Direction> : "—"} sub={rec ? signalWords(rec.signal) : undefined} />
      <Tile label="Implied volatility" value={data ? `${fmtPx(atmIv, 1)}%` : "—"} sub={data ? atExpiry(`realized ${fmtPx(rv20, 1)}% over 20 days`, data.atm_iv_expiry) : undefined} />
      <Tile label="Volatility premium" value={vrp !== null ? `${vrp < 0 ? MINUS : "+"}${Math.abs(vrp).toFixed(1)}` : "—"} sub={data ? `${vrpWord ?? "—"}, skew ${fmtPx(data.skew, 1)}` : undefined} />
      <Tile label="Put/call ratio" value={ef ? fmtPx(ef.put_call_ratio) : "—"} sub={ef ? `${atExpiry(plainWords(ef.put_call_signal ?? "").toLowerCase(), ef.put_call_ratio != null ? data?.positioning_expiry : null)}${ef.gamma_pin ? `, most open interest at ${ef.gamma_pin}` : ""}` : undefined} />
      <Tile label="52-week range" value={data ? `${fmtPx(data.low_52, 0)}\u2013${fmtPx(data.high_52, 0)}` : "—"}
        sub={range !== null ? <span style={{ display: "block", marginTop: 8 }} title={`${range.toFixed(0)}% of the way from the low to the high`}><Meter pct={range} label={`${range.toFixed(0)}% of the way from the low to the high`} /></span> : undefined} />
    </div>
  );

  if (view === "page") {
    const grid = !tpl.scrolls; // the width the ten panels were made for
    return (
      <TradeSheet sym={sym} data={data} loading={q.isLoading} failed={failed} asOf={data ? priceAsOfLabel(data) : ""}
        section={sheet} onSection={openSection} lookup={lookup} onLookup={typeLookup} onSubmit={() => runLookup(lookup)} busy={q.isLoading} problem={problem} status={status}
        inputRef={lookupRef as React.RefObject<HTMLInputElement>} touch={touch} body={sectionBody}
        rail={grid ? <><section><h2>Watchlist</h2>{freshBody.watchlist}</section><section><h2>Screener</h2><ScannerBody onSelectTicker={pick} compact /></section></> : null}
        onPanels={grid ? () => { window.location.hash = routeForSection("options", sym); setView("panels"); } : undefined}
        dossierHref={isOwner && sym ? `#/dossier/${sym}` : undefined} />
    );
  }

  return (
    <div ref={rootRef} className="vt-bot-page" data-world="trade" data-touch={touch ? "true" : undefined} data-tier={tier} tabIndex={-1} data-testid="trade-cockpit">
      <h1 className="sr-only">{sym ? `${sym}, all panels` : "Trade, all panels"}</h1>
      {status}
      {L.flags.zoomed ? (
        // the strip at its natural height, as on the bot page: its tiles carry an 86 px minimum from the l tier up, which a fixed 76 px track clipped
        <div className="vt-bot-grid" style={{ gridTemplateColumns: "minmax(0, 1fr)", gridTemplateRows: "auto minmax(0, 1fr)", gridTemplateAreas: '"kpi" "centre"' }} data-scrolls={tpl.scrolls ? "true" : undefined}>
          {kpi}
          <div className="vt-bot-col vt-bot-area-centre">
            <div className="vt-bot-row" style={{ padding: "0 2px", flexWrap: "wrap" }}><button type="button" className="vt-bot-wbtn" onClick={() => L.onZoom(L.flags.zoomed!)}>{ICONS.dock} Back to all panels</button><span className="vt-h-note vt-h-key">Esc returns</span><span style={{ marginLeft: "auto" }}>{lookupBox}</span></div>
            {slot(L.flags.zoomed, { flex: "1 1 auto" })}
          </div>
        </div>
      ) : tpl.scrolls ? (
        <div className="vt-bot-stack" data-tier={tier}>
          {kpi}
          <div className="vt-bot-panel vt-bot-row vt-trade-lookup" style={{ padding: "8px 12px", gap: 10 }}><span className="vt-bot-eb">Look up</span>{lookupBox}</div>
          {slot("options", { flex: "0 0 auto" })}
          {slot("stock", { flex: "0 0 auto" })}
          {tier === "m" ? <div className="vt-bot-pair">{slot("smart", { flex: "0 0 auto" })}{slot("structure", { flex: "0 0 auto" })}</div> : <>{slot("smart", { flex: "0 0 auto" })}{slot("structure", { flex: "0 0 auto" })}</>}
          {slot("screener", { flex: "0 0 auto" })}
          {slot("watchlist", { flex: "0 0 auto" })}
          {slot("news", { flex: "0 0 auto" })}
          {slot("plan", { flex: "0 0 auto" })}
          {slot("etf", { flex: "0 0 auto" })}
        </div>
      ) : (
        <div className="vt-bot-grid" style={gridStyle(tpl)}>
          {kpi}
          <div className="vt-bot-col vt-bot-area-left">{slot("screener", { flex: "1 1 auto", minHeight: 160 })}{slot("watchlist", { flex: "0 1 auto", maxHeight: "30%", minHeight: 120 })}{slot("news", { flex: "0 1 auto", maxHeight: "32%", minHeight: 120 })}</div>
          <div className="vt-bot-col vt-bot-area-centre">{slot("options", { flex: "1.5 1 0", minHeight: 240 })}{slot("stock", { flex: "1 1 0", minHeight: 180 })}</div>
          <div className="vt-bot-col vt-bot-area-right">{slot("smart", { flex: "1 1 0", minHeight: 140 })}{slot("structure", { flex: "1 1 0", minHeight: 140 })}{slot("plan", { flex: "0 1 auto", maxHeight: "34%", minHeight: 120 })}{slot("etf", { flex: "0 0 auto" })}</div>
        </div>
      )}
      {L.flags.floating.map((id) => <FloatWin key={id} title={TRADE_TITLES[id]} rect={L.rects[id] ?? { x: 80, y: 80, w: 760, h: 480 }} page={{ w: pageW, h: pageH }} onRect={(r) => L.setRect(id, r)} onDock={() => L.onDock(id)} onZoom={() => L.onZoom(id)} onPop={() => L.onDock(id)}>{panelEl(id, { flex: "1 1 auto", maxHeight: "none" })}</FloatWin>)}
      <button type="button" className="vt-bot-wbtn vt-trade-toview" onClick={() => setView("page")}>Page view</button>
      {isOwner && sym ? <a className="vt-bot-wbtn vt-trade-dossier" href={`#/dossier/${sym}`} title="The owner's dossier: market, sector, stock, options and events, with the bot's own score">{ICONS.arrow} {sym} dossier</a> : null}
    </div>
  );
}
