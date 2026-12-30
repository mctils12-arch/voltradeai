import { type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiRequest, retryTransient, transientRetryDelay } from "@/lib/queryClient";
import { ON_FOCUS } from "@/lib/liveRefresh";
import { staleLine } from "@/lib/refreshWords";
import { extractErrorMessage } from "@/lib/errorText";
import { pctOrNa, squeezeTone } from "@/lib/panelFigures";
import { insightWords, missingLine } from "@/lib/insightWords";
import { actionWords, dayWords } from "@/lib/tradeWords";
import { Direction, Explain, Facts, Figure, Group, Notice, Row, type Tone } from "@/components/house";
import "../house.insights.css";

// Types — match insights.py output

interface InsiderSection {
  available: boolean;
  reason?: string;       // populated when available=false (API/network error)
  no_data?: boolean;     // populated when available=true but ticker has no insider activity
  mspr?: number;
  change?: number;
  signal?: "bullish" | "bearish" | "neutral" | "no_data";
  total_buys?: number;
  total_sells?: number;
  plain_english?: string;
}

interface InstitutionalSection {
  available: boolean;
  reason?: string;
  no_data?: boolean;
  // A count of filings whose text mentions the ticker, not of shares or holders.
  direction?: "increasing" | "decreasing" | "stable";
  filings_more?: number;
  filings_fewer?: number;
  plain_english?: string;
}

interface FloatSection {
  available: boolean;
  reason?: string;
  // null = the source did not give the figure (shown as "n/a", never as 0)
  shares_outstanding?: number | null;
  float_shares?: number | null;
  insider_locked_pct?: number | null;
  held_insiders_pct?: number | null;
  held_institutions_pct?: number | null;
  short_count?: number | null;
  short_prior?: number | null;
  short_pct_float?: number | null;
  short_ratio_days?: number | null;
  squeeze_setup?: "low" | "moderate" | "high" | null;
  /** the day the short interest was counted (ISO), when Yahoo gives it */
  short_date?: string | null;
  short_trend?: "rising_fast" | "rising" | "stable" | "covering" | "covering_fast" | null;
  plain_english?: string;
}

interface FlowSection {
  available: boolean;
  reason?: string;
  obv_signal?: "accumulation" | "distribution" | "neutral";
  mfi?: number;
  volume_ratio?: number;
  up_down_volume_ratio?: number;
  plain_english?: string;
}

interface SRLevel {
  label: string;
  price: number;
  kind: "support" | "resistance" | "pivot";
  distance_pct: number;
}

interface SRSection {
  available: boolean;
  reason?: string;
  spot?: number;
  levels?: SRLevel[];
  nearest_support?: SRLevel | null;
  nearest_resistance?: SRLevel | null;
  poc?: number;
  poc_volume_pct?: number;
  plain_english?: string;
}

interface OptionsSection {
  available: boolean;
  reason?: string;
  expiration?: string;
  spot?: number;
  gamma_pin?: number;
  gamma_pin_oi?: number;
  gamma_pin_dist_pct?: number;
  max_pain?: number;
  max_pain_dist_pct?: number;
  put_call_ratio?: number;
  put_call_signal?: string;
  put_call_interp?: string;
  total_call_oi?: number;
  total_put_oi?: number;
  plain_english?: string;
}

interface InsightsResult {
  ticker: string;
  company_name?: string;
  spot?: number;
  generated_at?: string;
  insider: InsiderSection;
  institutional: InstitutionalSection;
  float: FloatSection;
  flow: FlowSection;
  support_resistance: SRSection;
  options: OptionsSection;
  error?: string;
}

// Helpers

function fmtBig(n?: number | null): string {
  if (n === undefined || n === null) return "n/a";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toLocaleString();
}

function fmtPct(n: number, decimals = 1): string {
  return `${n >= 0 ? "+" : ""}${n.toFixed(decimals)}%`;
}

// Which state a signal word is in. The page paints with the house tones
// (toneOf), so no colour below reaches the screen as written.
function signalColor(signal?: string): string {
  if (!signal) return "#94a3b8";
  const s = signal.toLowerCase();
  if (s.includes("bull") || s.includes("accumulat") || s.includes("increas")) return "#30d158";
  if (s.includes("bear") || s.includes("distribut") || s.includes("decreas")) return "#ff453a";
  if (s.includes("greed") || s.includes("fear")) return "#ff9f0a";  // an extreme either way
  return "#94a3b8";
}

const TONES: Record<string, Tone> = { "#30d158": "up", "#ff453a": "down", "#ff9f0a": "warn" };
const toneOf = (color: string): Tone | undefined => TONES[color];

/** A signal in words; up and down also carry the arrow. */
function SignalWord({ signal, children }: { signal?: string; children?: ReactNode }) {
  const tone = toneOf(signalColor(signal));
  const words = children ?? (signal ? actionWords(signal) : "n/a");
  return tone === "up" || tone === "down" ? <Direction tone={tone}>{words}</Direction> : <Figure tone={tone}>{words}</Figure>;
}

/** Share purchase ratio on its own scale, -100 to +100, filled from the middle. */
function MsprGauge({ value }: { value: number }) {
  const pct = Math.max(0, Math.min(100, ((value + 100) / 200) * 100));
  return (
    <div className="vt-h-diverge" role="img" aria-label={`${value.toFixed(1)} on a scale from -100, all selling, to +100, all buying`}>
      <span className="vt-h-diverge-track">
        <i data-tone={value > 20 ? "up" : value < -20 ? "down" : undefined} style={{ left: value >= 0 ? "50%" : `${pct}%`, width: `${Math.abs(pct - 50)}%` }} />
      </span>
      <span className="vt-h-diverge-scale"><span>-100, selling</span><span>0</span><span>+100, buying</span></span>
    </div>
  );
}

/** What the section comes to, in a sentence or two. The signal's colour is on its own row. */
function Callout({ text, signal }: { text: string; signal?: string }) {
  const words = insightWords(text);
  return words ? <p className="vt-h-body" data-signal={signal}>{words}</p> : null;
}

// Sections

const INSIDER_META = "Form 4 filings, last 12 months";

function InsiderCard({ data }: { data: InsiderSection }) {
  // An error says so; it is never shown as "neutral"
  if (!data?.available) {
    return (
      <Group title="Insider activity" meta={INSIDER_META}>
        <Notice tone="warn" title="Insider data is not available">
          {data?.reason || "The insider data could not be loaded right now. Try again in a few minutes."}
        </Notice>
      </Group>
    );
  }
  // The source answered and has no insider activity (small caps and the like)
  if (data.no_data) {
    return (
      <Group title="Insider activity" meta={INSIDER_META}>
        <Notice title="No insider transactions in this period">{data.plain_english}</Notice>
      </Group>
    );
  }
  const mspr = data.mspr ?? 0;
  return (
    <Group title="Insider activity" meta={INSIDER_META}>
      <Row label="Monthly share purchase ratio (MSPR)" value={`${mspr >= 0 ? "+" : ""}${mspr.toFixed(1)}`} tone={toneOf(signalColor(data.signal))} />
      <MsprGauge value={mspr} />
      <Row label="Signal" value={<SignalWord signal={data.signal} />} />
      <Row label="Shares added in net buying months (12 months)" value={fmtBig(data.total_buys)} tone="up" />
      <Row label="Shares sold in net selling months (12 months)" value={fmtBig(data.total_sells)} tone="down" />
      <Row label="Net change in shares, latest month" value={fmtBig(data.change)} />
      {data.plain_english && <Callout text={data.plain_english} signal={data.signal} />}
    </Group>
  );
}

function FilingsGroup({ children }: { children: ReactNode }) {
  return <Group title="13F filings that mention this stock" meta="A text search of SEC filings by large investors">{children}</Group>;
}

function InstitutionalCard({ data }: { data: InstitutionalSection }) {
  if (!data?.available) {
    return (
      <FilingsGroup>
        <Notice tone="warn" title="The filing search could not be loaded">
          {data?.reason || "The SEC did not answer. Try again in a few minutes."}
        </Notice>
      </FilingsGroup>
    );
  }
  // The search worked and matched nothing
  if (data.no_data) return <FilingsGroup><Notice title="No filings found">{data.plain_english}</Notice></FilingsGroup>;
  return (
    <FilingsGroup>
      <Row label="Filings found, against the filing period before" value={
        <SignalWord signal={data.direction}>
          {data.direction === "increasing" ? `${data.filings_more ?? 0} more`
            : data.direction === "decreasing" ? `${data.filings_fewer ?? 0} fewer`
            : "About the same"}
        </SignalWord>
      } />
      {data.plain_english && <Callout text={data.plain_english} signal={data.direction} />}
    </FilingsGroup>
  );
}

function FloatCard({ data }: { data: FloatSection }) {
  if (!data?.available) return <Group title="Shares and short interest"><Notice>{missingLine(data?.reason, "No float figures for this stock.")}</Notice></Group>;
  const squeezeColor = signalColor(squeezeTone(data.squeeze_setup));
  const trendTone: Tone | undefined = data.short_trend?.startsWith("rising") ? "bad"
    : data.short_trend?.startsWith("covering") ? "good" : undefined;
  return (
    <>
      <Group title="Shares">
        <Row label="Outstanding" value={fmtBig(data.shares_outstanding)} />
        <Row label="Public float" value={fmtBig(data.float_shares)} />
        <Row label="Not in the float" value={pctOrNa(data.insider_locked_pct, 1)} />
        <Row label="Held by insiders" value={pctOrNa(data.held_insiders_pct)} />
        <Row label="Held by institutions" value={pctOrNa(data.held_institutions_pct)} />
      </Group>
      <Group title="Short interest" meta={data.short_date ? `as of ${dayWords(data.short_date)}` : undefined}>
        <Row label="Shares sold short" value={fmtBig(data.short_count)} />
        <Row label="Share of the float" value={pctOrNa(data.short_pct_float)} />
        <Row label="Days to cover" value={data.short_ratio_days ?? "n/a"} />
        <Row label="Against the month before" value={data.short_trend ? actionWords(data.short_trend.replace(/_/g, " ")) : "n/a"} tone={trendTone} />
        <Row label="Squeeze setup" value={data.squeeze_setup ? actionWords(data.squeeze_setup) : "n/a"} tone={toneOf(squeezeColor)} />
        {data.plain_english && <Callout text={data.plain_english} signal={squeezeTone(data.squeeze_setup)} />}
        <Explain>
          <p><b>Not in the float</b>: shares held by insiders or restricted, as a percentage of all shares.</p>
          <p><b>Days to cover</b>: how many days of normal volume it would take short sellers to buy back their shares.</p>
          <p><b>Covering</b>: short sellers are buying back, so short interest is falling.</p>
          <p><b>Squeeze setup</b>: whether short interest is high enough, on a small enough float, that a rise could force short sellers to buy.</p>
        </Explain>
      </Group>
    </>
  );
}

function FlowCard({ data }: { data: FlowSection }) {
  if (!data?.available) return <Group title="Buying and selling pressure"><Notice>{missingLine(data?.reason, "Not enough price history.")}</Notice></Group>;
  const mfi = data.mfi ?? null;
  return (
    <Group title="Buying and selling pressure" meta="from daily prices and volume">
      <Row label="On-balance volume, last 5 days against the 5 before" value={<SignalWord signal={data.obv_signal} />} />
      <Row label="Money flow index, 14 days" value={mfi === null ? "n/a" : <>{mfi.toFixed(1)}<Figure tone="quiet"> {mfi > 80 ? "overbought" : mfi < 20 ? "oversold" : "neutral"}</Figure></>}
        tone={mfi === null ? undefined : mfi > 80 ? "bad" : mfi < 20 ? "good" : undefined} />
      <Row label="Volume in the last full session against the 20-day average" value={data.volume_ratio != null ? `${data.volume_ratio.toFixed(2)}x` : "n/a"} />
      <Row label="Up-day volume divided by down-day volume, 30 days" value={data.up_down_volume_ratio != null ? `${data.up_down_volume_ratio.toFixed(2)}x` : "n/a"} />
      {data.plain_english && <Callout text={data.plain_english} signal={data.obv_signal} />}
      <Explain>
        <p><b>On-balance volume (OBV)</b> adds the day's volume when the price rises and subtracts it when the price falls. Accumulation means it is rising, distribution that it is falling.</p>
        <p><b>Money flow index (MFI)</b> measures momentum from 0 to 100 with volume counted in. Above 80 is overbought, below 20 oversold.</p>
      </Explain>
    </Group>
  );
}

const KINDS: Record<SRLevel["kind"], string> = { support: "Support", resistance: "Resistance", pivot: "Pivot" };
const levelName = (label: string) => (label === "POC (60d)" ? "Most traded" : label);

function SRCard({ data, spot }: { data: SRSection; spot?: number }) {
  if (!data?.available) return <Group title="Support and resistance"><Notice>{missingLine(data?.reason, "Not enough price history.")}</Notice></Group>;
  const refSpot = data.spot ?? spot;
  const near = (label: string, l?: SRLevel | null) => (l ? [{ label, value: `$${l.price.toFixed(2)}`, sub: `${levelName(l.label)}, ${fmtPct(l.distance_pct)}` }] : []);
  const levels = data.levels ?? [];
  return (
    <Group title="Support and resistance" meta="from daily prices">
      <Facts items={[
        ...near("Nearest support", data.nearest_support),
        ...(refSpot ? [{ label: "Price", value: `$${refSpot.toFixed(2)}` }] : []),
        ...near("Nearest resistance", data.nearest_resistance),
      ]} />
      {levels.length > 0 && (
        <div className="vt-h-scroll" style={{ marginTop: 12 }}>
          <table className="vt-h-table">
            <thead><tr><th scope="col">Level</th><th scope="col">Kind</th><th scope="col">Price</th><th scope="col">Distance</th></tr></thead>
            <tbody>
              {levels.map((lvl, i) => (
                <tr key={i}><td>{levelName(lvl.label)}</td><td>{KINDS[lvl.kind] ?? lvl.kind}</td><td>${lvl.price.toFixed(2)}</td><td>{fmtPct(lvl.distance_pct)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data.poc != null && (
        <Row label="Most traded price, 60 days" value={`$${data.poc.toFixed(2)}`} note={data.poc_volume_pct != null ? `${data.poc_volume_pct.toFixed(0)}% of volume traded around it.` : undefined} />
      )}
      {data.plain_english && <Callout text={data.plain_english} />}
      <Explain>
        <p><b>Support</b> is a price where falls have stopped before, <b>resistance</b> one where rises have.</p>
        <p><b>Pivot</b> is the average of the last full session's high, low and close. <b>R1 and R2</b> are the resistance levels worked out from it, <b>S1 and S2</b> the support levels.</p>
        <p><b>Most traded price</b>, also called the point of control (POC), comes from the volume at each price over 60 days.</p>
      </Explain>
    </Group>
  );
}

function OptionsCard({ data }: { data: OptionsSection }) {
  if (!data?.available) return <Group title="Options positioning"><Notice>{missingLine(data?.reason, "No options data for this stock.")}</Notice></Group>;
  const strike = (price?: number, dist?: number) => (price
    ? <>${price.toFixed(2)}{dist != null && <Figure tone="quiet"> {fmtPct(dist)}</Figure>}</> : "n/a");
  return (
    <Group title="Options positioning" meta={data.expiration ? `${dayWords(data.expiration)} expiry only` : undefined}>
      <Row label="Gamma pin, the strike with the most open interest" value={strike(data.gamma_pin, data.gamma_pin_dist_pct)} />
      <Row label="Open interest at that strike" value={fmtBig(data.gamma_pin_oi)} />
      <Row label="Max pain" value={strike(data.max_pain, data.max_pain_dist_pct)} />
      <Row label="Put/call ratio, open interest" value={data.put_call_ratio != null ? data.put_call_ratio.toFixed(2) : "n/a"} />
      <Row label="Sentiment from that ratio" value={<SignalWord signal={data.put_call_signal} />} />
      <Row label="Open calls" value={fmtBig(data.total_call_oi)} />
      <Row label="Open puts" value={fmtBig(data.total_put_oi)} />
      {data.plain_english && <Callout text={data.plain_english} signal={data.put_call_signal} />}
      <Explain>
        <p>Percentages are the distance from the current price.</p>
        <p><b>Gamma pin</b>: market makers' hedging can pull the price toward this strike at expiry.</p>
        <p><b>Max pain</b>: the price at expiry where option sellers pay out the least.</p>
        <p><b>Put/call ratio</b>: open puts divided by open calls. Contrarians read extreme fear as a reason to buy and extreme greed as a reason to sell.</p>
      </Explain>
    </Group>
  );
}

// Main view component

// FILTER 2026-05-23: original InsightsView rendered all cards together as
// one combined "Smart Money & Structure" sub-tab. The new top-nav dropdown
// splits that into two separate sections, so InsightsView now accepts a
// `filter` prop:
//   - undefined / "all": render every card (back-compat)
//   - "smart-money": Insider, Institutional, Flow, Options
//   - "structure": Float, Support & Resistance
export type InsightsFilter = "all" | "smart-money" | "structure";

export interface InsightsViewProps {
  ticker: string | null;
  filter?: InsightsFilter;
}

export default function InsightsView({ ticker, filter = "all" }: InsightsViewProps) {
  const { data, isLoading, isError, error, dataUpdatedAt } = useQuery<InsightsResult>({
    queryKey: ["/api/insights", ticker],
    queryFn: async () => {
      const res = await apiRequest("GET", `/api/insights/${ticker}`);
      return res.json();
    },
    enabled: !!ticker,
    retry: retryTransient, // deploy/restart blips retry; real errors don't
    retryDelay: transientRetryDelay,
    staleTime: 60_000,  // Cache 1 min — insights data isn't real-time
    ...ON_FOCUS, // 2026-11-11: re-read on returning to the tab (the Trade page keeps this panel mounted)
  });

  if (!ticker) return <Notice>Look up a symbol to see its insiders, filings, float and options.</Notice>;

  if (isLoading) return <div role="status"><Notice>Loading {ticker}…</Notice></div>;

  // a refresh that fails leaves the figures that are there, with their age
  if (data?.error || (isError && !data)) {
    return <Notice tone="bad">{data?.error || extractErrorMessage(error, "This data could not be loaded. Try again in a moment.")}</Notice>;
  }

  if (!data) return null;

  const showSmartMoney = filter === "all" || filter === "smart-money";
  const showStructure = filter === "all" || filter === "structure";

  return (
    <div data-testid="section-insights">
      {isError && <Notice tone="warn">{staleLine(dataUpdatedAt)}</Notice>}
      <div className="vt-h-parts">
        {showSmartMoney && <InsiderCard data={data.insider} />}
        {showSmartMoney && <InstitutionalCard data={data.institutional} />}
        {showStructure && <FloatCard data={data.float} />}
        {showSmartMoney && <FlowCard data={data.flow} />}
        {showStructure && <SRCard data={data.support_resistance} spot={data.spot} />}
        {showSmartMoney && <OptionsCard data={data.options} />}
      </div>
      <div className="vt-h-legal">
        Not real time. Each source is kept for 1 to 24 hours.
        <Explain label="Sources">
          <p><b>Insiders</b>: Finnhub, from Form 4 filings.</p>
          <p><b>13F filings</b>: a text search of SEC filings, not a list of holdings.</p>
          <p><b>Float and short interest</b>: Yahoo Finance.</p>
          <p><b>Pressure, support and resistance</b>: worked out from Yahoo daily prices.</p>
          <p><b>Options</b>: Yahoo options chain, the first expiry 14 to 60 days away.</p>
        </Explain>
      </div>
    </div>
  );
}
