// Methane hotspots (#/data/methane-hotspots): satellite methane plumes grouped
// by the nearest known mine or oil and gas site (server/gemMethaneProximity.ts).
// A count and a rate per site, not a claim that the site is the source.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState, useSyncExternalStore } from "react";
import { fmtKm, getUnits, subscribeUnits } from "@/lib/units";
import { ArrowLeft, Cloud, ExternalLink } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { dayWords } from "@/lib/dayWords";

interface AssetStat {
  assetId: string;
  kind: "oil_gas_extraction" | "coal_mine";
  name: string | null;
  operator: string | null;
  owner: string | null;
  parent: string | null;
  detectionCount: number;
  firstObservedAt: string | null;
  lastObservedAt: string | null;
  spanDays: number | null;
  ratePerYear: number | null;
  meanEmissionsKgHr: number | null;
}

interface AssetStatsPayload { warming_up?: boolean; match_radius_km?: number; assetStats?: AssetStat[] }

type SortKey = "detectionCount" | "ratePerYear" | "meanEmissionsKgHr";
const SORT_OPTIONS: Array<{ key: SortKey; label: string }> = [
  { key: "detectionCount", label: "Most detections" },
  { key: "ratePerYear", label: "Highest repeat rate" },
  { key: "meanEmissionsKgHr", label: "Highest average emissions" },
];

const KIND_LABEL: Record<AssetStat["kind"], string> = { oil_gas_extraction: "Oil/gas extraction", coal_mine: "Coal mine" };
const day = (iso: string | null) => dayWords(iso?.slice(0, 10)) || "—";
const rate = (n: number | null) => (n == null ? "—" : `${n < 10 ? n.toFixed(2) : n.toFixed(1)}/yr`);
const kgHr = (n: number | null) => (n == null ? "—" : `${n.toLocaleString(undefined, { maximumFractionDigits: 1 })} kg/hr`);

export default function MethaneHotspotsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<AssetStatsPayload>("/api/data/methane-plumes/asset-stats");
  const stats = feed.data?.assetStats ?? null;
  const radius = feed.data?.match_radius_km;
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  const [sortKey, setSortKey] = useState<SortKey>("detectionCount");

  const ranked = useMemo(() => {
    if (!stats) return [];
    // nulls sort last: a site with no rate or emissions figure is unmeasured, not better or worse
    return [...stats].sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      if (av == null && bv == null) return b.detectionCount - a.detectionCount;
      if (av == null) return 1;
      if (bv == null) return -1;
      return bv - av;
    });
  }, [stats, sortKey]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Methane plume repeat-detection hotspots">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Cloud size={16} />
        <div>
          <h1 className="vt-filings-title">Methane hotspots: plumes seen near each site</h1>
          <div className="vt-filings-sub">
            Methane plumes seen by satellite, grouped by the nearest known mine or oil and gas site.{" "}
            {stats && !feed.warming ? `${stats.length} site${stats.length === 1 ? "" : "s"}. ` : ""}
            <a href="https://globalenergymonitor.org/" target="_blank" rel="noreferrer">Global Energy Monitor <ExternalLink size={11} /></a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {stats && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            A plume is matched to a site only when the site is close{radius ? ` (within ${fmtKm(radius, 1, units)})` : ""} and there is no
            other candidate nearby. A match means the two are near each other. It does not prove that the site is the source.
          </div>
          <div className="vt-filings-sub">
            A high count can also mean that satellites look at a place more often. This is not a ranking of polluters and
            not a forecast. We tested whether stocks of companies with nearby plumes do worse. On a small sample they did
            not (July 2026).
          </div>
          <div className="vt-filings-sub">
            The repeat rate is how often a plume was seen again on another day, per year. It needs at least 3 different days
            over at least 30 days, because fewer say little about a year. Sites with less show a dash and come last.
          </div>

          <div className="vt-filings-filters" role="group" aria-label="Sort sites by">
            {SORT_OPTIONS.map((o) => (
              <button
                key={o.key}
                type="button"
                className="vt-filings-filter"
                aria-pressed={sortKey === o.key}
                data-on={sortKey === o.key ? "true" : undefined}
                onClick={() => setSortKey(o.key)}
              >
                {o.label}
              </button>
            ))}
          </div>

          {ranked.length === 0 && <div className="vt-filings-state">No plume has been matched clearly to a single site yet.</div>}
          {ranked.length > 0 && (
            <div className="vt-filings-tablewrap">
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    <th>Site</th>
                    <th>Kind</th>
                    <th>Operator / owner</th>
                    <th className="num">Detections</th>
                    <th>First seen</th>
                    <th>Last seen</th>
                    <th className="num">Repeat rate</th>
                    <th className="num">Average emissions</th>
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((s) => (
                    <tr key={s.assetId}>
                      <td data-l="Site">{s.name || s.assetId}</td>
                      <td data-l="Kind">{KIND_LABEL[s.kind]}</td>
                      <td data-l="Operator / owner">{s.operator || s.owner || s.parent || "—"}</td>
                      <td data-l="Detections" className="num">{s.detectionCount}</td>
                      <td data-l="First seen">{day(s.firstObservedAt)}</td>
                      <td data-l="Last seen">{day(s.lastObservedAt)}</td>
                      <td data-l="Repeat rate" className="num">{rate(s.ratePerYear)}</td>
                      <td data-l="Average emissions" className="num">{kgHr(s.meanEmissionsKgHr)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="vt-filings-sub vt-streams-foot">
            Source: Global Energy Monitor, Methane Emitters Tracker, Oil &amp; Gas Extraction Tracker and Global Coal Mine
            Tracker, CC BY 4.0. The tracker is updated about twice a year.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
