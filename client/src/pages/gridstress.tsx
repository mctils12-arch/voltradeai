// Grid stress, Texas (#/data/grid-stress): how high demand and the weather were
// against the same month (server/gridStress.ts). A description and not a signal:
// the index failed both of its tests, and the page says so first. Forecast
// strain is withheld by the server's rule; its words are in lib/gridWords.ts.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, Zap, AlertTriangle, RefreshCw } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { STRAIN_WITHHELD_WORDS, noWeatherLine, refreshFailedLine } from "@/lib/gridWords";
import { dayWords } from "@/lib/dayWords";

interface GridStressReading {
  date: string;
  respondent: string;
  demand_peak_mw: number | null;
  demand_percentile: number | null;
  demand_sample_days: number;
  forecast_strain_pct: number | null;
  strain_percentile: number | null;
  strain_sample_days: number;
  /** why strain is not served (2026-12-05: the archived forecast is a partial sum for aggregates) */
  strain_withheld?: string | null;
  weather_degree_days: number | null;
  weather_percentile: number | null;
  weather_sample_days: number;
  composite_percentile: number | null;
  composite_ingredients?: string[];
  composite_note?: string | null;
}
interface GridStressPayload {
  kind: string;
  enabled?: boolean;
  reason?: string;
  warming_up?: boolean;
  predictive: false;
  validation_status?: string;
  time?: number;
  history_depth_days?: number;
  reading: GridStressReading | null;
}

function fmtMw(v: number | null): string {
  return v == null ? "—" : `${Math.round(v).toLocaleString()} MW`;
}
function fmtPct(v: number | null, digits = 1): string {
  return v == null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(digits)}%`;
}
function ordinal(n: number): string {
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`;
  switch (n % 10) {
    case 1: return `${n}st`;
    case 2: return `${n}nd`;
    case 3: return `${n}rd`;
    default: return `${n}th`;
  }
}
function fmtPercentile(v: number | null): string {
  return v == null ? "not enough history yet" : `${ordinal(v)} percentile`;
}
function barColor(v: number | null): string {
  if (v == null) return "var(--text-tertiary)";
  if (v >= 90) return "var(--accent-red)";
  if (v >= 70) return "var(--accent-orange)";
  return "var(--accent-blue, #4d9fff)";
}

/** A withheld figure says so, and why. Never a blank or a dash. */
export function WithheldTile({ label, reason }: { label: string; reason: string }) {
  return (
    <div className="vt-gridstress-tile vt-gridstress-tile-withheld" data-vt-gridstress-withheld>
      <div className="vt-gridstress-tile-label">{label}</div>
      <div className="vt-gridstress-tile-value">Withheld</div>
      <div className="vt-gridstress-bar vt-gridstress-bar-withheld" role="img" aria-label={`${label}: withheld`} />
      <div className="vt-gridstress-tile-sub">{reason}</div>
    </div>
  );
}

/** What the combined figure was built from, or what it is missing */
export function compositeWords(r: Pick<GridStressReading, "composite_percentile" | "composite_ingredients" | "composite_note">): string {
  if (r.composite_percentile != null) {
    return `The average of ${(r.composite_ingredients ?? []).join(" and ") || "the available figures"}, each counting the same. Forecast strain is not used.`;
  }
  const have = /available: ([^()]+)/.exec(r.composite_note ?? "")?.[1].trim();
  return have ? `Not worked out. It needs two figures, and this day has ${have === "none" ? "none" : `only ${have}`}.` : "Not worked out for this day.";
}

/** `missing` says why there is no figure, in place of the comparison. */
function Tile({ label, value, percentile, sampleDays, sub, missing }: {
  label: string; value: string; percentile: number | null; sampleDays: number; sub?: string; missing?: string;
}) {
  return (
    <div className="vt-gridstress-tile">
      <div className="vt-gridstress-tile-label">{label}</div>
      <div className="vt-gridstress-tile-value">{value}</div>
      <div className="vt-gridstress-bar" role="img" aria-label={`${label}: ${missing ? "no figure" : fmtPercentile(percentile)}`}>
        <div className="vt-gridstress-bar-fill"
             style={{ width: `${percentile ?? 0}%`, background: barColor(percentile) }} />
      </div>
      <div className="vt-gridstress-tile-sub">
        {missing ?? <>
          {fmtPercentile(percentile)}
          {sub ? ` · ${sub}` : ""}
          {" · "}compared with {sampleDays} day{sampleDays === 1 ? "" : "s"}
        </>}
      </div>
    </div>
  );
}

export default function GridStressView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<GridStressPayload>("/api/data/grid-stress");
  const data = feed.data;
  const reading = data?.reading ?? null;

  return (
    <div className="vt-filings-page" role="region" aria-label="TX/ERCOT grid-stress reading">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Zap size={16} />
        <div>
          <h1 className="vt-filings-title">Grid stress, Texas (ERCOT)</h1>
          <div className="vt-filings-sub">
            {reading ? `Reading for ${dayWords(reading.date)}. We hold ${data?.history_depth_days ?? 0} days in all.` : "How busy the Texas grid is for the time of year."}
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh reading" onClick={feed.retry}
                style={{ marginLeft: "auto" }} disabled={feed.loading}>
          <RefreshCw size={15} className={feed.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body">
        <div className="vt-gridstress-banner" role="note">
          <AlertTriangle size={15} aria-hidden />
          <div>
            <b>This is a description, not a trading signal.</b> We tested twice whether this reading can warn of a strained
            grid. Neither test gave a result that we could trust, so don't use it to predict anything.
          </div>
        </div>

        <FeedBody feed={feed}>
        {refreshFailedLine(feed) && <div className="vt-filings-sub" role="alert">{refreshFailedLine(feed)}</div>}
        {data && data.enabled === false && (
          <div className="vt-filings-state">This feed isn't switched on yet.</div>
        )}
        {data && data.enabled !== false && !reading && (
          <div className="vt-filings-state">The last five days have no complete day of data for Texas.</div>
        )}

        {reading && (
          <>
            <div className="vt-gridstress-grid">
              <Tile label="Demand" value={fmtMw(reading.demand_peak_mw)}
                    percentile={reading.demand_percentile} sampleDays={reading.demand_sample_days}
                    sub="highest hour of the day, against the same month" />
              {reading.strain_withheld
                ? <WithheldTile label="Forecast strain" reason={STRAIN_WITHHELD_WORDS} />
                : <Tile label="Forecast strain" value={fmtPct(reading.forecast_strain_pct)}
                        percentile={reading.strain_percentile} sampleDays={reading.strain_sample_days}
                        sub="demand against the day-ahead forecast" />}
              <Tile label="Weather" value={reading.weather_degree_days == null ? "No figure" : `${Math.round(reading.weather_degree_days)} degree days`}
                    percentile={reading.weather_percentile} sampleDays={reading.weather_sample_days}
                    sub="heating and cooling need where people live"
                    missing={reading.weather_degree_days == null ? noWeatherLine(reading.date) : undefined} />
            </div>
            <div className="vt-gridstress-composite">
              <span className="vt-gridstress-composite-label">Combined</span>
              <span className="vt-gridstress-composite-value" style={{ color: barColor(reading.composite_percentile) }}>
                {reading.composite_percentile == null && reading.composite_note ? "Not worked out" : fmtPercentile(reading.composite_percentile)}
              </span>
            </div>
            <div className="vt-filings-sub" data-vt-gridstress-composite-basis>{compositeWords(reading)}</div>
          </>
        )}

        {reading && (
          <div className="vt-filings-sub vt-streams-foot">
            The 80th percentile means higher than on 80 of 100 days of the same month. Source: EIA-930 Hourly Electric Grid
            Monitor and NOAA Climate Prediction Center.
          </div>
        )}
        </FeedBody>
      </div>
    </div>
  );
}
