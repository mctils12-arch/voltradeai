// CropConditionsView — USDA NASS weekly crop condition ratings
// (#/data/crop-conditions). DATACORE MAXIMUS Phase 0b shipped the
// API-only route (/api/data/crop-conditions, server/cropConditions.ts,
// v1.0.164, 2026-07-06) with no client view; GATE 1 PASSED same-day
// 2026-08-04 (v1.0.589, 10/10 exact match vs USDA's own published Crop
// Progress bulletin) — this is that follow-up, named directly in
// experiments.md's NEXT queue ("best suited to a chart/table view
// rather than a map point layer"). RAW display of NASS's own weekly
// national condition percentages — no predictive claim; the
// condition-delta-vs-futures hypothesis stays gate-2-locked (see the
// module docstring in cropConditions.ts). Reuses the .vt-filings-*
// shell (ATS/grid-stress precedent) — only the bar-chart classes below
// are new.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, ExternalLink, Sprout } from "lucide-react";
import HistoryChart, { HistorySection, useTrend } from "@/components/HistoryChart";
import { goodExcellentSeries, type CropTrendWeek } from "@/lib/historySeries";
import { FeedBody, useFeed } from "@/lib/feed";
import { cropMissingLine, cropsToShow } from "@/lib/dataPageWords";
import { goodExcellentText } from "@/lib/figureWords";

interface ConditionRow {
  commodity: string;      // CORN | SOYBEANS
  week_ending: string;    // YYYY-MM-DD
  item: string;           // short_desc verbatim, carries the condition class
  pct: number | null;
  rt: string;
}
interface CropConditionsPayload {
  kind: string;
  enabled?: boolean;
  reason?: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: string;
  latest_week?: string;
  count: number;
  note?: string;
  rows: ConditionRow[];
}

// Worst-to-best, matching NASS's own published bulletin ordering.
const CLASSES = ["VERY POOR", "POOR", "FAIR", "GOOD", "EXCELLENT"] as const;
type ConditionClass = typeof CLASSES[number];
// Diverging red -> green ramp (worst -> best); not a map symbol, a
// chart color scale, so SYMBOLS NOT DOTS doesn't apply here.
const CLASS_COLOR: Record<ConditionClass, string> = {
  "VERY POOR": "#ff5a6e",
  "POOR": "#ff8a5a",
  "FAIR": "#fbb24c",
  "GOOD": "#a3d977",
  "EXCELLENT": "#4ade80",
};

// "VERY POOR" must be checked before "POOR" (substring collision).
function classOf(item: string): ConditionClass | null {
  const up = item.toUpperCase();
  for (const c of CLASSES) {
    if (up.includes(c)) return c;
  }
  return null;
}

const cropName = (c: string) => c.charAt(0) + c.slice(1).toLowerCase();

function CommodityBar({ commodity, rows }: { commodity: string; rows: ConditionRow[] }) {
  const byClass = new Map<ConditionClass, number>();
  for (const r of rows) {
    if (r.pct == null) continue;
    const c = classOf(r.item);
    if (c) byClass.set(c, r.pct);
  }
  const total = CLASSES.reduce((s, c) => s + (byClass.get(c) ?? 0), 0);
  return (
    <div className="vt-cropcond-commodity">
      <div className="vt-cropcond-commodity-head">
        <span className="vt-cropcond-commodity-name">{cropName(commodity)}</span>
        <span className="vt-cropcond-commodity-gpe">
          {byClass.size ? goodExcellentText(byClass.get("GOOD"), byClass.get("EXCELLENT")) : "no reading"}
        </span>
      </div>
      <div className="vt-cropcond-bar" role="img"
           aria-label={`${cropName(commodity)} condition: ${CLASSES.map((c) => `${c.toLowerCase()} ${byClass.has(c) ? `${byClass.get(c)!.toFixed(0)}%` : "not available"}`).join(", ")}`}>
        {CLASSES.map((c) => {
          const v = byClass.get(c) ?? 0;
          if (v <= 0) return null;
          return (
            <div key={c} className="vt-cropcond-seg" style={{ width: `${v}%`, background: CLASS_COLOR[c] }}
                 title={`${c}: ${v}%`} />
          );
        })}
      </div>
      <div className="vt-cropcond-legend">
        {CLASSES.map((c) => (
          <span key={c} className="vt-cropcond-legend-item">
            <i className="vt-cropcond-legend-swatch" style={{ background: CLASS_COLOR[c] }} />
            {c.charAt(0) + c.slice(1).toLowerCase()}
            <b className="vt-cropcond-legend-val">{byClass.has(c) ? `${byClass.get(c)!.toFixed(0)}%` : "—"}</b>
          </span>
        ))}
      </div>
      {byClass.size === CLASSES.length && Math.abs(total - 100) > 1.5 && (
        <div className="vt-cropcond-note">
          The classes add up to {total.toFixed(0)}% because the USDA rounds each one separately.
        </div>
      )}
    </div>
  );
}

export default function CropConditionsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<CropConditionsPayload>("/api/data/crop-conditions");
  const data = feed.data;

  // The archive's weekly history (2026-11-20, UI coverage batch C): the
  // panel showed the latest week only, which is an empty page out of season.
  const hist = useTrend<CropTrendWeek>("/api/data/crop-conditions/history?weeks=52");
  const showHistory = !!data && data.enabled !== false;

  const commodities = Array.from(new Set((data?.rows ?? []).map((r) => r.commodity)));

  return (
    <div className="vt-filings-page" role="region" aria-label="USDA crop condition ratings">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Sprout size={16} />
        <div>
          <h1 className="vt-filings-title">Crop conditions (USDA)</h1>
          <div className="vt-filings-sub">
            How US corn and soybean fields are rated each week during the growing season.
            {data?.latest_week ? ` Newest rating is for the week ending ${data.latest_week}.` : ""}{" "}
            <a href="https://quickstats.nass.usda.gov" target="_blank" rel="noreferrer">Source: USDA NASS QuickStats <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data?.enabled === false && <div className="vt-filings-state">This feed isn't switched on yet.</div>}
      {data && data.enabled !== false && commodities.length === 0 && (
        <div className="vt-filings-state">There is no rating for this week. The USDA rates these crops only in the growing season, about April to November.</div>
      )}

      {showHistory && (
        <div className="vt-shortvol-body">
          {commodities.length > 0 && (
            <div className="vt-cropcond-body">
              {cropsToShow(commodities).map(({ crop, hasRating }) => hasRating ? (
                <CommodityBar key={crop} commodity={crop} rows={(data!.rows ?? []).filter((r) => r.commodity === crop)} />
              ) : (
                <div key={crop} className="vt-cropcond-commodity">
                  <div className="vt-cropcond-commodity-head"><span className="vt-cropcond-commodity-name">{cropName(crop)}</span></div>
                  <div className="vt-cropcond-note">{cropMissingLine(cropName(crop))}</div>
                </div>
              ))}
            </div>
          )}
            <HistorySection heading="Share rated good or excellent, week by week (up to 52 weeks we have saved)" state={hist.state} retry={hist.retry} reason="This feed isn't switched on yet.">
              {(["corn", "soybeans"] as const).map((c) => (
                <HistoryChart key={c} unit="week"
                  title={c === "corn" ? "Corn" : "Soybeans"}
                  points={goodExcellentSeries(hist.trend ?? [], c)}
                  format={(v) => `${v.toFixed(0)}%`}
                  footnote="The USDA rates crops only in the growing season. Weeks without a rating are left as gaps." />
              ))}
            </HistorySection>
          <div className="vt-filings-sub vt-streams-foot">
            These are the USDA's national ratings, usually published on Mondays. They are not a forecast of harvests or prices.
            {data?.attribution ? ` Source: ${data.attribution}.` : ""}
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
