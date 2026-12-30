import { type ReactNode, useState } from "react";
import { getActiveTicker, setActiveTicker } from "@/lib/activeTicker";
import { useQuery, useIsFetching } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay } from "@/lib/queryClient";
import { ON_FOCUS } from "@/lib/liveRefresh";
import { staleLine } from "@/lib/refreshWords";
import { extractErrorMessage } from "@/lib/errorText";
import { filingWords, moveBasis, oldPriceLine, priceLine, tidyText } from "@/lib/insightWords";
import { dayWords, stripPictographs } from "@/lib/tradeWords";
import type { VerdictTone } from "@/lib/verdictTone";
import { Button, Direction, Facts, Figure, Group, Meter, Notice, type Tone } from "@/components/house";
import { ExternalLink } from "lucide-react";
import "../house.insights.css";

// Types (mirror alphadesk JSON contract)

interface Factor {
  name: string;
  score: number;
  weight: number;
  detail: string;
}

interface Pillar {
  name: string;
  score: number | null; // null when the engine had no data for this part
  factors: Factor[];
  note?: string;
}

interface Horizon {
  label: string;
  horizon_days: number;
  expected_return: number;
  tax_rate: number;
  after_tax_return: number;
  note: string;
}

interface FilingRead {
  summary: string;
  sentiment: string;
  red_flags: string[];
  catalysts: string[];
  source: string;
}

interface OptionsView {
  snapshot: {
    iv_rank?: number | null;
    expected_move_30d?: number | null;
    expected_move_basis?: string | null;
    hv_30d?: number | null;
    iv_30d?: number | null;
    put_call_skew?: number | null;
  };
  strategy: {
    structure: string;
    direction: string;
    rationale: string;
    legs: string[];
    max_risk_note: string;
  };
}

interface NewsItem {
  headline: string;
  summary?: string;
  url?: string;
  source?: string;
  date?: string;
}

interface CatalystView {
  catalyst: { kind: string; headline?: string; url?: string; deal_price?: number | null; cash?: boolean; status?: string };
  current_price?: number | null;
  upside_pct?: number | null;
  downside_pct?: number | null;
  downside_price?: number | null;
  implied_close_prob?: number | null;
  assessment?: string;
  news?: NewsItem[];
}

interface ResearchReport {
  ticker: string;
  as_of: string;
  price: number;
  price_stale?: boolean;
  verdict: string;
  conviction: number;
  composite_score: number;
  pillars: Pillar[];
  options?: OptionsView | null;
  catalyst?: CatalystView | null;
  supply_demand_read: string;
  filing_read: FilingRead | null; // null when no filing could be read
  market_note: string;
  horizons: Horizon[];
  best_horizon: string;
  thesis: string;
  risks: string[];
  data_completeness: number;
  provider: string;
  disclaimer: string;
  error?: string;
}

// Helpers

/** Buy is up, sell is down; a report without a verdict reads as neutral, never throws. */
function wordTone(words: string | undefined): VerdictTone {
  const v = (words ?? "").toLowerCase();
  return /buy|bull/.test(v) ? "up" : /sell|bear/.test(v) ? "down" : "flat";
}

/** "Strong Buy" as "Strong buy". */
const sentence = (s: string) => (s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s);

const scoreTone = (score: number): Tone | undefined => (score >= 66 ? "good" : score >= 45 ? undefined : "bad");

// Sub-components

/** One weighted part of the verdict: its score, then what made it. */
function PillarPart({ pillar, note }: { pillar: Pillar; note?: string }) {
  return (
    <Group title={pillar.name.replace(" / ", " and ").replace(/ [A-Z]/g, (m) => m.toLowerCase())}
      meta={pillar.score == null ? "no data" : <><Figure tone={scoreTone(pillar.score)}>{pillar.score.toFixed(0)}</Figure> / 100</>}>
      {pillar.factors.map((f) => (
        <div key={f.name} className="vt-h-row">
          <span className="vt-h-k">{f.name}</span>
          <span className="vt-h-v">{f.score.toFixed(0)}</span>
          <Meter pct={f.score} />
          <p className="vt-h-note">{tidyText(f.detail).replace(/ \(mapped \d+\/100\)$/, "")}</p>
        </div>
      ))}
      {note && <p className="vt-h-body">{note}</p>}
    </Group>
  );
}

function ReadRow({ label, value, sub }: { label: ReactNode; value?: string; sub?: string }) {
  if (!value) return null;
  return (
    <div className="vt-h-read">
      <span>{label}</span>
      <div>{value}{sub && <p className="vt-h-note">{sub}</p>}</div>
    </div>
  );
}

// Body
// 2026-10-29: the report is its own component with its own /api/research
// query so the cockpit can place it in a panel; the page below is header +
// input + body. No input here — the host owns the symbol.

export function ResearchBody({ ticker }: { ticker: string | null }) {
  const { data, isFetching, error, dataUpdatedAt } = useQuery<ResearchReport>({
    queryKey: ["/api/research", ticker],
    queryFn: async () => {
      const r = await apiRequest("GET", `/api/research/${encodeURIComponent(ticker ?? "")}`);
      const json = await r.json();
      if (!r.ok) throw new Error(json?.error || "Research failed");
      return json;
    },
    enabled: !!ticker,
    staleTime: 5 * 60 * 1000,
    ...ON_FOCUS, // 2026-11-11: re-read on returning to the tab (the Trade page keeps this panel mounted)
    retry: retryTransient, // deploy/restart blips retry; real errors don't
    retryDelay: transientRetryDelay,
  });

  if (error && !data) return <Notice tone="bad">{extractErrorMessage(error, "The research report could not be loaded. Try again in a moment.")}</Notice>;
  // In flight: a panel has no submit button to say so
  if (ticker && isFetching && !data) return <div role="status"><Notice>Analyzing {ticker}…</Notice></div>;
  if (!ticker && !isFetching) return <Notice>Enter a symbol to get a research verdict and the reasons for it.</Notice>;
  // A 200 without a verdict (an empty or partial report) is not a report:
  // say so instead of rendering fields that are not there (2026-10-29,
  // the cockpit renders this body for every symbol at once).
  if (data && !data.verdict && !isFetching) return <Notice>No research report came back for {ticker}.</Notice>;
  if (!data?.verdict) return null;

  const deal = data.catalyst?.catalyst.kind === "pending_acquisition" ? data.catalyst : null;
  const news = data.catalyst?.news ?? [];
  const filing = data.filing_read;
  const opts = data.options;
  const oldPrice = oldPriceLine(data.price_stale, data.as_of);
  // The engine repeats some part notes in its reads: each is shown once, the filing summary under Filings
  const partNotes = data.pillars.map((p) => p.note).filter(Boolean);
  const unlessNoted = (text: string) => (partNotes.includes(text) ? undefined : tidyText(text));

  return (
    <div>
      {error && <Notice tone="warn">{staleLine(dataUpdatedAt)}</Notice>}
      {deal && (
        <Notice tone="warn" title="Special situation: pending acquisition"
          action={deal.catalyst.url ? <a className="vt-h-link inline-flex items-center gap-1" href={deal.catalyst.url} target="_blank" rel="noopener noreferrer">Source <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" /></a> : undefined}>
          <p style={{ margin: "0 0 10px" }}>{tidyText(deal.assessment)}</p>
          <Facts items={[
            ...(deal.catalyst.deal_price != null ? [{ label: "Deal price", value: `$${deal.catalyst.deal_price.toFixed(2)}` }] : []),
            ...(deal.upside_pct != null ? [{ label: "Upside", value: `${(deal.upside_pct * 100).toFixed(0)}%`, tone: (deal.upside_pct < 0 ? "down" : "up") as Tone }] : []),
            ...(deal.downside_pct != null ? [{ label: "Downside", value: `${(deal.downside_pct * 100).toFixed(0)}%`, tone: "down" as Tone }] : []),
            ...(deal.implied_close_prob != null ? [{ label: "Odds it closes, from the price", value: `~${(deal.implied_close_prob * 100).toFixed(0)}%` }] : []),
          ]} />
        </Notice>
      )}

      <Group title={data.ticker} meta={priceLine(data.price, data.as_of)}>
        {oldPrice && <Notice tone="warn" title="This price is old">{oldPrice}</Notice>}
        <div className="vt-h-verdict"><Direction tone={wordTone(data.verdict)} size={22}>{sentence(data.verdict)}</Direction></div>
        <p className="vt-h-note" style={{ marginTop: 4 }}>
          Model conviction {data.conviction?.toFixed(0)}/100, overall score {data.composite_score?.toFixed(0)}/100
        </p>
        <p className="vt-h-lead">{tidyText(data.thesis)}</p>
      </Group>

      {news.length > 0 && (
        <Group title="Recent news">
          <ul className="vt-h-list" style={{ marginTop: 0 }}>
            {news.slice(0, 5).map((n, i) => (
              <li key={i}>
                {n.url
                  ? <a className="vt-h-link" href={n.url} target="_blank" rel="noopener noreferrer">{stripPictographs(n.headline)}</a>
                  : <span>{stripPictographs(n.headline)}</span>}
                {n.date && <p className="vt-h-note">{dayWords(n.date)}</p>}
              </li>
            ))}
          </ul>
        </Group>
      )}

      <Group title="What the score is made of" meta={`${data.pillars.length} weighted parts, each out of 100`}>
        <div className="vt-h-parts">
          {data.pillars.map((p) => (
            <PillarPart key={p.name} pillar={p} note={p.note && p.note === filing?.summary ? "See Filings and context below." : tidyText(p.note)} />
          ))}
        </div>
      </Group>

      {opts && (
        <Group title="Options strategy">
          <Facts items={[
            ...(opts.snapshot.iv_rank != null ? [{ label: "IV rank", value: opts.snapshot.iv_rank.toFixed(0) }] : []),
            ...(opts.snapshot.expected_move_30d != null ? [{ label: "Expected move, 30 days", value: `~${(opts.snapshot.expected_move_30d * 100).toFixed(1)}%`, sub: moveBasis(opts.snapshot.expected_move_basis) }] : []),
            ...(opts.snapshot.hv_30d != null ? [{ label: "Realized volatility, 30 days", value: `${(opts.snapshot.hv_30d * 100).toFixed(0)}%` }] : []),
          ]} />
          <p className="vt-h-lead">{opts.strategy.structure}, <Direction tone={wordTone(opts.strategy.direction)}>{opts.strategy.direction}</Direction></p>
          <p className="vt-h-body">{tidyText(opts.strategy.rationale)}</p>
          {opts.strategy.legs.length > 0 && (
            <ul className="vt-h-list">{opts.strategy.legs.map((leg, i) => <li key={i}>{tidyText(leg)}</li>)}</ul>
          )}
          {opts.strategy.max_risk_note && <p className="vt-h-note" style={{ marginTop: 8 }}>{tidyText(opts.strategy.max_risk_note)}</p>}
        </Group>
      )}

      <Group title="Filings and context">
        {!filing && <ReadRow label="Filings" value="Not available right now" />}
        {filing && <ReadRow label="Filings" value={filingWords(filing.summary)}
          sub={`Sentiment ${filing.sentiment}, from -1 to 1. Source: ${filing.source === "heuristic" ? "a count of key words" : "an AI reading of the filings"}.`} />}
        {filing && filing.catalysts?.length > 0 && <ReadRow label="Catalysts" value={tidyText(filing.catalysts.join("; "))} />}
        {filing && filing.red_flags?.length > 0 && <ReadRow label={<Figure tone="bad">Red flags</Figure>} value={tidyText(filing.red_flags.join("; "))} />}
        <ReadRow label="Supply and demand" value={unlessNoted(data.supply_demand_read)} />
        <ReadRow label="Market" value={unlessNoted(data.market_note)} />
      </Group>

      {data.risks?.length > 0 && (
        <Group title="Risks">
          <ul className="vt-h-list" style={{ marginTop: 0 }}>{data.risks.map((r, i) => <li key={i}>{tidyText(r)}</li>)}</ul>
        </Group>
      )}

      <div className="vt-h-legal">
        <p style={{ margin: "0 0 6px" }}>Data source: {data.provider}. Completeness: {(data.data_completeness * 100).toFixed(0)}%.</p>
        <p style={{ margin: 0 }}>{data.disclaimer}</p>
      </div>
    </div>
  );
}

// Page

export default function ResearchPage({ onSelectTicker }: { onSelectTicker?: (t: string) => void }) {
  // One symbol across the Trade world (lib/activeTicker): open on whatever
  // the user last searched in Options & Volatility, and write back on submit.
  const [input, setInput] = useState(() => getActiveTicker() ?? "");
  const [ticker, setTicker] = useState<string>(() => getActiveTicker() ?? "");
  // The body owns the query; the button only needs to know it is in flight.
  // useIsFetching observes the same key without a second fetch.
  const isFetching = useIsFetching({ queryKey: ["/api/research", ticker] }) > 0;

  const submit = (e?: React.FormEvent) => {
    e?.preventDefault();
    const t = input.trim().toUpperCase();
    if (t) { setTicker(t); setActiveTicker(t); }
  };

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: "8px 0 48px" }}>
      <h1 className="vt-h-verdict" style={{ margin: 0 }}>Research</h1>
      <p className="vt-h-body">
        A buy or sell verdict and the reasons for it, from six weighted parts: fundamentals, valuation, supply and demand,
        market context, SEC filings and options. It also looks for special situations such as a pending acquisition.
      </p>

      <form onSubmit={submit} className="vt-h-bar" style={{ alignItems: "flex-end", margin: "16px 0 20px" }}>
        <label className="vt-h-field" style={{ flex: "1 1 160px", maxWidth: 320 }}>
          Symbol
          <input className="vt-h-input" value={input} onChange={(e) => setInput(e.target.value)} placeholder="AAPL" />
        </label>
        <Button kind="primary" type="submit" disabled={isFetching}>{isFetching ? "Analyzing…" : "Research"}</Button>
      </form>

      <ResearchBody ticker={ticker || null} />
    </div>
  );
}
