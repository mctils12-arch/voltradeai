// The Trade page as one page (2026-12-27, human: "Can we make this look more
// modern this page this is some old stuff to match the site"): the landing
// page's type, spacing and buttons, one stock at the top, one section at a
// time under it. It draws nothing of its own from the network: TradePage owns
// the look-up and hands over the same bodies the panels show, so there is
// still one implementation of each. The panel view stays one press away.
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useRef, type ReactNode, type RefObject } from "react";
import { LayoutGrid, Search } from "lucide-react";
import { Direction, Figure, Meter, Notice } from "@/components/house";
import { actionWords, atExpiry, fundWords, plainWords, signalWords, whatToDo } from "@/lib/tradeWords";
import { walkTabs } from "@/lib/tabKeys";
import { verdictTone } from "@/lib/verdictTone";
import type { useAnalyze } from "@/pages/analyze";
import { PanelBoundary } from "@/cockpit/PanelBoundary";
import { VolYear } from "./VolYear";
import { needsSymbolLine, sectionsFor, type SectionId } from "./tradeSections";
import "../house.trade.css";

type Analysis = NonNullable<ReturnType<typeof useAnalyze>["data"]>;

export interface TradeSheetProps {
  sym: string | null;
  data: Analysis | undefined;
  loading: boolean;
  failed: ReactNode;
  asOf: string;
  section: SectionId;
  onSection: (id: SectionId) => void;
  lookup: string;
  onLookup: (v: string) => void;
  onSubmit: () => void;
  busy: boolean;
  /** what was typed is not a symbol */
  problem: string | null;
  /** the line a screen reader hears about the look-up */
  status: ReactNode;
  inputRef: RefObject<HTMLInputElement>;
  body: (id: SectionId) => ReactNode;
  /** watchlist and screener beside the section, where there is width for them */
  rail: ReactNode;
  touch: boolean;
  onPanels?: () => void;
  dossierHref?: string;
}

const pct = (n: number | null | undefined, d = 1) => (n === null || n === undefined || !Number.isFinite(n) ? "n/a" : `${n.toFixed(d)}%`);
const money = (n: number, d = 2) => `$${n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })}`;

function Stat({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return <div className="vt-t-stat"><dt>{label}</dt><dd>{value}</dd>{note ? <dd className="note">{note}</dd> : null}</div>;
}

export default function TradeSheet(p: TradeSheetProps) {
  const { sym, data } = p;
  const top = useRef<HTMLDivElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const items = sectionsFor(sym);
  const needs = needsSymbolLine(p.section, sym);
  const active = items.some((s) => s.id === p.section) ? p.section : items[0].id;
  const wide = active === "screener" || active === "watchlist" || active === "news" || active === "etf" || active === "taxes";
  // a new symbol opens at its price; a new section opens at its first line, not halfway down
  useEffect(() => { if (top.current) top.current.scrollTop = 0; }, [sym]);
  const nav = useRef<HTMLElement>(null);
  const first = useRef(true);
  useEffect(() => {
    const box = top.current, bar = nav.current;
    if (!box || !bar) return;
    const tab = bar.querySelector<HTMLElement>('[aria-selected="true"]');
    const row = tab?.parentElement;
    if (tab && row) row.scrollLeft = tab.offsetLeft - row.offsetLeft - (row.clientWidth - tab.offsetWidth) / 2;
    if (first.current) { first.current = false; return; }
    const at = body.current ? body.current.offsetTop - bar.offsetHeight : 0;
    if (box.scrollTop > at) box.scrollTop = at;
  }, [active]);
  const rec = data?.recommendation;
  const tone = verdictTone(rec?.action);
  const change = data?.price_change_pct ?? null;
  const ef = data?.edge_factors;
  const hi = data?.high_52 ?? null, lo = data?.low_52 ?? null;
  const at = data && hi !== null && lo !== null && hi > lo ? Math.max(0, Math.min(100, ((data.spot - lo) / (hi - lo)) * 100)) : null;
  const series = (data?.vol_metrics as { hv_series?: number[] } | undefined)?.hv_series ?? [];

  const search = (
    <form className="vt-t-search" role="search" onSubmit={(e) => { e.preventDefault(); p.onSubmit(); }}>
      <Search size={18} strokeWidth={1.75} aria-hidden="true" />
      <input ref={p.inputRef} value={p.lookup} onChange={(e) => p.onLookup(e.target.value.toUpperCase())} placeholder="Stock or ETF symbol" aria-label="Look up a stock" spellCheck={false} autoComplete="off" autoCapitalize="characters" maxLength={21}
        aria-invalid={p.problem ? true : undefined} aria-describedby={p.problem ? "vt-t-problem" : undefined} />
      <button type="submit" className="vt-t-btn" data-kind="primary" disabled={!p.lookup.trim()}>{p.busy ? "Loading" : "Look up"}</button>
    </form>
  );
  const problem = p.problem ? <p className="vt-t-problem" id="vt-t-problem" role="alert">{p.problem}</p> : null;

  return (
    <div className="vt-t" data-touch={p.touch ? "true" : undefined} data-testid="trade-page" ref={top}>
      {p.status}
      <div className="vt-t-in">
        {!sym ? (
          <header className="vt-t-start">
            <h1>Look up<br /><span>any US stock.</span></h1>
            <p>Its options, insiders, fundamentals and news on one page.</p>
            {search}
            {problem}
          </header>
        ) : (
          <>
            <div className="vt-t-bar">{search}{p.dossierHref ? <a className="vt-t-btn" href={p.dossierHref}>{sym} dossier</a> : null}<CopyLink className="vt-t-btn" /></div>
            {problem}
            <header className="vt-t-hero" data-testid="trade-hero">
              <div>
                <p className="vt-t-name"><b>{sym}</b>{data?.company_name && data.company_name !== sym ? ` ${data.company_name}` : ""}</p>
                {data ? (
                  <>
                    <h1><span className="sr-only">{sym} </span>{money(data.spot)}</h1>
                    <p className="vt-t-change"><Figure tone={(change ?? 0) < 0 ? "down" : change ? "up" : undefined}>{change === null ? "n/a" : `${change < 0 ? "−" : "+"}${Math.abs(change).toFixed(2)}%`}</Figure>{p.asOf ? <span>{p.asOf}</span> : null}</p>
                    {at !== null ? (
                      <div className="vt-t-year"><Meter pct={at} label={`${at.toFixed(0)}% of the way from the 52-week low to the high`} /><p><span>{money(lo!, 0)}</span><span>52 weeks</span><span>{money(hi!, 0)}</span></p></div>
                    ) : null}
                  </>
                ) : p.failed ? <><h1 className="sr-only">{sym}</h1>{p.failed}</> : <h1 className="vt-t-wait"><span className="sr-only">{sym} </span>{p.loading ? "Loading" : "n/a"}</h1>}
              </div>
              {rec ? (
                <div className="vt-t-read" data-testid="section-recommendation-page">
                  <h2><Direction tone={tone} size={34}>{actionWords(rec.action)}</Direction></h2>
                  <p className="lead">{plainWords(rec.reasoning)}</p>
                  <p>{whatToDo(rec.action)}</p>
                  <p className="quiet">{signalWords(rec.signal)}. Horizon {rec.horizon[0]?.toLowerCase()}{rec.horizon.slice(1)}.
                    {rec.funds?.length ? ` Funds on it, reset daily: ${fundWords(rec.funds)}.` : ""}</p>
                </div>
              ) : null}
            </header>
            {data ? (
              <dl className="vt-t-stats" data-testid="trade-stats">
                <Stat label="Implied volatility" value={pct(data.atm_iv)} note={atExpiry(`against ${pct(data.rv20)} realized`, data.atm_iv === null ? null : data.atm_iv_expiry)} />
                <Stat label="Volatility premium" value={data.vrp === null ? "n/a" : `${data.vrp < 0 ? "−" : "+"}${Math.abs(data.vrp).toFixed(1)}`} note={data.vrp_regime ?? undefined} />
                <Stat label="Put/call ratio" value={ef?.put_call_ratio != null ? ef.put_call_ratio.toFixed(2) : "n/a"} note={ef?.put_call_signal ? atExpiry(plainWords(ef.put_call_signal).toLowerCase(), data.positioning_expiry) : undefined} />
                <Stat label="Skew" value={pct(data.skew)} note="downside against upside" />
              </dl>
            ) : null}
          </>
        )}
      </div>

      <nav ref={nav} className="vt-t-nav" aria-label="Sections">
        <div className="vt-t-in">
          <div className="vt-t-tabs" role="tablist" aria-label="Sections" onKeyDown={walkTabs}>
            {items.map((s) => <button key={s.id} type="button" role="tab" aria-selected={active === s.id} tabIndex={active === s.id ? 0 : -1} onClick={() => p.onSection(s.id)}>{s.label}</button>)}
          </div>
          {p.onPanels ? <button type="button" className="vt-t-btn" data-kind="quiet" onClick={p.onPanels}><LayoutGrid size={16} strokeWidth={1.75} aria-hidden="true" />All panels</button> : null}
        </div>
      </nav>

      <div ref={body} className="vt-t-in vt-t-body" data-wide={wide || !p.rail ? "true" : undefined}>
        <div className="vt-t-main" role="tabpanel" aria-label={items.find((s) => s.id === active)!.label} data-section={active}>
          {active === "options" && series.length ? <VolYear series={series} implied={data?.atm_iv ?? null} /> : null}
          {needs && <Notice>{needs}</Notice>}
          <PanelBoundary resetKey={`${sym ?? ""}|${active}`}>{p.body(active)}</PanelBoundary>
        </div>
        {!wide && p.rail ? <aside>{p.rail}</aside> : null}
      </div>
    </div>
  );
}
