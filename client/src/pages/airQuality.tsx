// AirQualityView — current air-quality readings at our 16 strategic sites
// (#/data/air-quality). server/airQuality.ts shipped the API-only route with
// no client view — the same "shipped-data-no-UI" gap class as drought/midas/
// fires-near-facilities before it, and the next of the 3 named in the
// 2026-08-20 fires session's own NEXT note. RAW display only (gate-0
// observation): no predictive claim is made or implied here — the
// air-quality-at-industrial-sites → activity hypothesis stays filed and
// ladder-gated in open_questions.md. Not a spatial map layer (a per-site
// reading table over the strategic-sites list, not its own
// registry entry), so it launches from the panel-top "Streams inventory"
// list like drought/fires-near-facilities. Reuses the generic .vt-filings-*
// table CSS — no new styles.
//
// The two AQI columns run in OPPOSITE directions and are never combined or
// ramped by us; see client/src/lib/aqIndex.ts for the evidence and the
// provider-color decode that keeps that honest.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Wind } from "lucide-react";
import { indexColorCss, indexTextColor, unitSymbol, readingAge, type AqIndexColor } from "@/lib/aqIndex";
import { siteInfo } from "@/lib/cameoEvents";
import { FeedBody, useFeed } from "@/lib/feed";
import { airReadingLines } from "@/lib/dataPageWords";

interface AqIndexRec {
  code?: string;
  displayName?: string;
  aqi?: number | null;
  aqiDisplay?: string;
  color?: AqIndexColor;
  category?: string;
  dominantPollutant?: string;
}
interface AqReading {
  siteId: string;
  dateTime: string;
  uaqi: number | null;
  uaqi_category: string | null;
  uaqi_dominant: string | null;
  epa_aqi: number | null;
  epa_category: string | null;
  epa_dominant: string | null;
  pm25: number | null;
  pm25_units: string | null;
  no2: number | null;
  no2_units: string | null;
  indexes?: AqIndexRec[];
  rt: string;
}
interface AqBudget {
  monthly_free_tier?: number;
  daily_call_budget?: number;
  calls_today?: number;
  refresh_minutes?: number;
  site_count?: number;
  sites_this_cycle?: number;
  rotating_subset?: boolean;
}
interface AqPayload {
  kind?: string;
  enabled?: boolean;
  awaiting_key?: boolean;
  warming_up?: boolean;
  awaiting_enable?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  note?: string;
  count?: number;
  budget?: AqBudget;
  sites?: AqReading[];
  issues?: Record<string, string>;
}

/** The site's name from our own site list; its id when the list has none. */
const siteName = (id: string) => siteInfo(id)?.name ?? id;

const conc = (v: number | null, units: string | null) =>
  v == null ? "—" : `${v.toFixed(2)} ${unitSymbol(units)}`.trim();

/** The provider's own color for one index code, when it sent one. */
const colorFor = (r: AqReading, code: string): AqIndexColor | null =>
  (r.indexes ?? []).find((x) => x?.code === code)?.color ?? null;

function AqiChip({ value, color }: { value: number | null; color: AqIndexColor | null }) {
  if (value == null) return <span>—</span>;
  const bg = indexColorCss(color);
  return (
    <span
      style={{
        display: "inline-block",
        minWidth: 34,
        padding: "1px 7px",
        borderRadius: 5,
        fontVariantNumeric: "tabular-nums",
        fontWeight: 600,
        background: bg ?? "var(--surface-2, rgba(255,255,255,0.08))",
        color: bg ? indexTextColor(color) : "var(--text-primary)",
      }}
    >
      {value}
    </span>
  );
}

export default function AirQualityView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<AqPayload>("/api/data/air-quality");
  const data = feed.data;

  const sites = data?.sites ?? [];
  const said = airReadingLines(data?.issues, sites.length, data?.awaiting_enable === true, siteName);
  const now = Date.now();
  const budget = data?.budget;
  const inactive = data ? data.enabled === false || data.awaiting_key === true : false;

  return (
    <div className="vt-filings-page" role="region" aria-label="Air quality at strategic sites">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Wind size={16} />
        <div>
          <h1 className="vt-filings-title">Air quality at strategic sites</h1>
          <div className="vt-filings-sub">
            Recent air readings at the ports, hubs and mills we track.
            {data?.attribution ? ` ${data.attribution}.` : ""}{" "}
            <a href="https://developers.google.com/maps/documentation/air-quality" target="_blank" rel="noreferrer">
              Google Maps Air Quality API <ExternalLink size={11} />
            </a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {inactive && <div className="vt-filings-state">This feed isn't switched on yet.</div>}
      {data && !inactive && data.awaiting_enable && (
        <div className="vt-filings-state">
          Readings aren't available right now. The provider isn't sending them to us yet, and they will appear here once it does.
        </div>
      )}
      {data && !inactive && !data.awaiting_enable && data.warming_up && (
        <div className="vt-filings-state">The first readings are on their way. Open this page again in a minute.</div>
      )}

      {data && !inactive && !data.warming_up && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            The two air quality indexes run in <strong>opposite directions</strong>, so we never combine them.
            On the Universal AQI (0 to 100), <strong>higher is cleaner</strong>. On the US EPA AQI (0 to 500),{" "}
            <strong>higher is dirtier</strong>. Each color is the one the provider sent with that reading.
          </div>
          <div className="vt-filings-sub">
            This shows the reported readings. It is not a forecast.
            {budget?.refresh_minutes != null && (
              <> We ask for new readings when this page is open, {budget.refresh_minutes} minutes apart at the soonest{budget.rotating_subset ? ", a few sites at a time" : ""}.</>
            )}
          </div>
          {said.missing && <div className="vt-filings-sub">{said.missing}</div>}

          {sites.length > 0 ? (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Site</th>
                    <th>Observed</th>
                    <th className="num">Universal AQI</th>
                    <th className="num">US EPA AQI</th>
                    <th>Main pollutant</th>
                    <th className="num">PM2.5</th>
                    <th className="num">NO2</th>
                  </tr>
                </thead>
                <tbody>
                  {sites.map((s) => {
                    const age = readingAge(s.dateTime, now);
                    const dom = s.epa_dominant ?? s.uaqi_dominant;
                    const domAlt =
                      s.uaqi_dominant && s.epa_dominant && s.uaqi_dominant !== s.epa_dominant
                        ? ` / ${s.uaqi_dominant} (Universal)`
                        : "";
                    return (
                      <tr key={s.siteId}>
                        <td data-l="Site">{siteName(s.siteId)}</td>
                        <td data-l="Observed" title={s.dateTime}>{age ?? "—"}</td>
                        <td data-l="Universal AQI" className="num">
                          <AqiChip value={s.uaqi} color={colorFor(s, "uaqi")} />
                          <div className="vt-filings-sub">{s.uaqi_category ?? ""}</div>
                        </td>
                        <td data-l="US EPA AQI" className="num">
                          <AqiChip value={s.epa_aqi} color={colorFor(s, "usa_epa")} />
                          <div className="vt-filings-sub">{s.epa_category ?? ""}</div>
                        </td>
                        <td data-l="Main pollutant">{dom ? dom + domAlt : "—"}</td>
                        <td data-l="PM2.5" className="num">{conc(s.pm25, s.pm25_units)}</td>
                        <td data-l="NO2" className="num">{conc(s.no2, s.no2_units)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : said.empty ? (
            <div className="vt-filings-state">{said.empty}</div>
          ) : null}
        </div>
      )}
      </FeedBody>
    </div>
  );
}
