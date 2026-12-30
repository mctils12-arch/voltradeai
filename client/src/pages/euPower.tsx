// EuPowerView — ENTSO-E EU power markets: load, generation mix, day-ahead
// price (#/data/eu-power). Three RAW pipelines (server/euLoad.ts gate1_pass
// since 2026-07-07, server/euGenerationMix.ts since 2026-07-21,
// server/euDayAheadPrices.ts since 2026-07-27 — all wishlist 9c follow-ups,
// same ENTSOE_API_KEY/ENTSOE_TOKEN gate) had zero client view until now —
// this closes that gap, the same shape as the eu-macro/fred-macro/ats-summary
// precedents. RAW display only (kind:"raw"): realised load/generation and
// day-ahead auction clearing prices as ENTSO-E published them, never
// resampled, never zero-filled for absent zones (see `issues`). No ladder
// gate applies (no predictive claim). Reuses vt-filings-*/vt-gridstress-tile*
// CSS only — no new styles needed.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState, useSyncExternalStore } from "react";
import { ArrowLeft, ExternalLink, Plug } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { entsoeMs, hoursShare, loadMayBePartial, shownPrice, spanWords, type PriceTimes } from "@/lib/euPower";
import { fmtDateTime, getTimeMode, subscribeTimeMode } from "@/lib/timeDisplay";
import { dayWords } from "@/lib/dayWords";

interface LoadStat {
  zone: string; latest_ts: string; latest_mw: number | null; resolution: string;
  points_in_window: number; window_min_mw: number | null; window_max_mw: number | null; window_mean_mw: number | null;
}
interface GenMixStat {
  zone: string; psr: string; psr_name: string; latest_ts: string; latest_mw: number | null; resolution: string;
  points_in_window: number; window_min_mw: number | null; window_max_mw: number | null; window_mean_mw: number | null;
}
interface PriceStat extends PriceTimes {
  zone: string; currency: string; unit: string;
  points_in_window: number; window_min_price: number | null; window_max_price: number | null;
  window_mean_price: number | null; negative_price_points: number;
}
interface EuPayload<T> {
  kind: string; enabled?: boolean; reason?: string; warming_up?: boolean;
  source?: string; attribution?: string; time?: string; note?: string;
  count?: number; zones?: T[]; issues?: Record<string, string>;
}

type TabKey = "load" | "genmix" | "price";

const ZONE_NAMES: Record<string, string> = {
  DE_LU: "Germany–Luxembourg", FR: "France", ES: "Spain", IT: "Italy",
  NL: "Netherlands", PL: "Poland", BE: "Belgium", SE: "Sweden",
  // day-ahead prices exist only per bidding zone: Italy's seven, Sweden's four
  // (server/euDayAheadPrices.ts PRICE_ZONES; names as in ENTSO-E's EIC register)
  IT_NORD: "Italy North", IT_CNOR: "Italy Centre-North", IT_CSUD: "Italy Centre-South", IT_SUD: "Italy South",
  IT_CALA: "Italy Calabria", IT_SICI: "Italy Sicily", IT_SARD: "Italy Sardinia",
  SE1: "Sweden SE1 (Luleå)", SE2: "Sweden SE2 (Sundsvall)", SE3: "Sweden SE3 (Stockholm)", SE4: "Sweden SE4 (Malmö)",
};
const zoneName = (z: string) => ZONE_NAMES[z] || z;

const fmtMw = (v: number | null) => v == null ? "—" : `${Math.round(v).toLocaleString()} MW`;
const fmtPrice = (v: number | null, currency: string, unit: string) =>
  v == null ? "—" : `${v.toFixed(2)} ${currency}${unit ? ` per ${unit === "MWH" ? "MWh" : unit}` : ""}`.trim();
/** In the reader's own clock setting (local or Zulu), zone named. */
const fmtTs = (ts: string) => dayWords(fmtDateTime(entsoeMs(ts)));
const WHEN_WORDS = {
  now: "Price now, for the {span} from {t}.",
  ahead: "Price set in advance, for the {span} from {t}.",
  past: "Last price we have, for the {span} from {t}.",
  unknown: "The time this price is for isn't known.",
} as const;

function IssuesNote({ issues }: { issues?: Record<string, string> }) {
  const zones = Object.keys(issues || {});
  if (!zones.length) return null;
  return (
    <div className="vt-filings-sub">
      No new data at the last check for: {zones.map(zoneName).join(", ")}.
    </div>
  );
}

export default function EuPowerView({ onBack }: { onBack: () => void }) {
  const loadFeed = useFeed<EuPayload<LoadStat>>("/api/data/eu-load");
  const genmixFeed = useFeed<EuPayload<GenMixStat>>("/api/data/eu-generation-mix");
  const priceFeed = useFeed<EuPayload<PriceStat>>("/api/data/eu-day-ahead-prices");
  const load = loadFeed.data, genmix = genmixFeed.data, price = priceFeed.data;
  const [tab, setTab] = useState<TabKey>("load");
  const [genmixZone, setGenmixZone] = useState<string | null>(null);
  useSyncExternalStore(subscribeTimeMode, getTimeMode, getTimeMode);
  const now = Date.now();

  const genmixZones = useMemo(() => {
    const seen = new Set<string>();
    (genmix?.zones || []).forEach((s) => seen.add(s.zone));
    return Array.from(seen).sort();
  }, [genmix]);
  const activeGenmixZone = genmixZone && genmixZones.includes(genmixZone) ? genmixZone : genmixZones[0] ?? null;
  const genmixRows = useMemo(
    () => (genmix?.zones || [])
      .filter((s) => s.zone === activeGenmixZone)
      .slice()
      .sort((a, b) => (b.latest_mw ?? -1) - (a.latest_mw ?? -1)),
    [genmix, activeGenmixZone],
  );

  // one key serves all three, so one "off" answer speaks for the page
  const off = [load, genmix, price].some((d) => d?.enabled === false);

  return (
    <div className="vt-filings-page" role="region" aria-label="EU power markets (ENTSO-E)">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Plug size={16} />
        <div>
          <h1 className="vt-filings-title">Power in Europe</h1>
          <div className="vt-filings-sub">
            How much power eight countries use and what makes it, and the price set a day ahead in 17 price areas. Italy and
            Sweden are split into several price areas.{" "}
            <a href="https://transparency.entsoe.eu" target="_blank" rel="noreferrer">Source: ENTSO-E Transparency Platform <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      {off && <div className="vt-filings-state">This feed isn't switched on yet.</div>}
      {!off && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-filters" role="group" aria-label="EU power views">
            <button type="button" className="vt-filings-filter" aria-pressed={tab === "load"}
                    data-on={tab === "load" ? "true" : undefined}
                    onClick={() => setTab("load")}>
              Power use
            </button>
            <button type="button" className="vt-filings-filter" aria-pressed={tab === "genmix"}
                    data-on={tab === "genmix" ? "true" : undefined}
                    onClick={() => setTab("genmix")}>
              Power sources
            </button>
            <button type="button" className="vt-filings-filter" aria-pressed={tab === "price"}
                    data-on={tab === "price" ? "true" : undefined}
                    onClick={() => setTab("price")}>
              Prices
            </button>
          </div>

          {tab === "load" && (
            <FeedBody feed={loadFeed}>
              <div className="vt-filings-sub">
                Power used, in megawatts (MW). Grid operators publish it one to two hours late, and some raise the newest
                figure afterwards.
              </div>
              {(load?.zones ?? []).length === 0 && <div className="vt-filings-state">No power use has come in yet.</div>}
              <div className="vt-gridstress-grid">
                {(load?.zones ?? []).map((s) => (
                  <div className="vt-gridstress-tile" key={s.zone}>
                    <div className="vt-gridstress-tile-label">{zoneName(s.zone)}</div>
                    <div className="vt-gridstress-tile-value">{fmtMw(s.latest_mw)}</div>
                    <div className="vt-gridstress-tile-sub">
                      For the {spanWords(s.resolution)} from {fmtTs(s.latest_ts)}.
                      {loadMayBePartial(s.latest_mw, s.window_mean_mw) ? " This may be an unfinished figure: it is less than half the two-day average." : ""}{" "}
                      Last two days: {fmtMw(s.window_min_mw)} to {fmtMw(s.window_max_mw)}, average {fmtMw(s.window_mean_mw)}.
                    </div>
                  </div>
                ))}
              </div>
              <IssuesNote issues={load?.issues} />
            </FeedBody>
          )}

          {tab === "genmix" && (
            <FeedBody feed={genmixFeed}>
              <div className="vt-filings-sub">
                Power made by each source, in megawatts (MW), published one to two hours late. A source missing from the list
                has no published figure, which does not always mean it made nothing.
              </div>
              <div className="vt-filings-filters" role="group" aria-label="Generation mix zone">
                {genmixZones.map((z) => (
                  <button key={z} type="button" className="vt-filings-filter" aria-pressed={activeGenmixZone === z}
                          data-on={activeGenmixZone === z ? "true" : undefined}
                          onClick={() => setGenmixZone(z)}>
                    {zoneName(z)}
                  </button>
                ))}
              </div>
              {genmixRows.length > 0 ? (
                <div className="vt-filings-tablewrap">
                  <table className="vt-filings-table">
                    <thead>
                      <tr><th>Source of power</th><th className="num">Latest</th><th className="num">Two-day average</th><th>Time</th></tr>
                    </thead>
                    <tbody>
                      {genmixRows.map((r) => (
                        <tr key={r.psr}>
                          <td data-l="Source">{r.psr_name}</td>
                          <td data-l="Latest" className="num">{fmtMw(r.latest_mw)}</td>
                          <td data-l="Two-day average" className="num">{fmtMw(r.window_mean_mw)}{hoursShare(r.points_in_window, genmixRows.map((x) => x.points_in_window))}</td>
                          <td data-l="Time">{fmtTs(r.latest_ts)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <div className="vt-filings-state">No power sources have come in yet.</div>}
              {genmixRows.some((r) => hoursShare(r.points_in_window, genmixRows.map((x) => x.points_in_window))) ? (
                <div className="vt-filings-sub">
                  Some sources, above all pumped storage and batteries, have no figure for many hours. Their average covers
                  only the hours that have one.
                </div>
              ) : null}
              <IssuesNote issues={genmix?.issues} />
            </FeedBody>
          )}

          {tab === "price" && (
            <FeedBody feed={priceFeed}>
              <div className="vt-filings-sub">
                Wholesale prices are set in an auction the day before, so tomorrow's appear around midday. This is what power
                companies pay each other, not a household bill. A price below zero is real: there was more power than
                buyers wanted.
              </div>
              {(price?.zones ?? []).length === 0 && <div className="vt-filings-state">No prices have come in yet.</div>}
              <div className="vt-gridstress-grid">
                {(price?.zones ?? []).map((s) => {
                  const p = shownPrice(s, now);
                  return (
                    <div className="vt-gridstress-tile" key={s.zone}>
                      <div className="vt-gridstress-tile-label">{zoneName(s.zone)}</div>
                      <div className="vt-gridstress-tile-value">{fmtPrice(p.price, s.currency, s.unit)}</div>
                      <div className="vt-gridstress-tile-sub">
                        {WHEN_WORDS[p.when].replace("{span}", p.span).replace("{t}", dayWords(fmtDateTime(p.startMs)))}{" "}
                        Prices published for yesterday to tomorrow run from {fmtPrice(s.window_min_price, s.currency, s.unit)} to{" "}
                        {fmtPrice(s.window_max_price, s.currency, s.unit)}.
                        {s.negative_price_points > 0 ? ` ${s.negative_price_points} of them ${s.negative_price_points === 1 ? "is" : "are"} below zero.` : ""}
                      </div>
                    </div>
                  );
                })}
              </div>
              <IssuesNote issues={price?.issues} />
            </FeedBody>
          )}

          <div className="vt-filings-sub vt-streams-foot">
            Source: {load?.attribution || genmix?.attribution || price?.attribution || "ENTSO-E Transparency Platform"}. Credit the source if you reuse these figures. They are the published figures, not a forecast.
          </div>
        </div>
      )}
    </div>
  );
}
