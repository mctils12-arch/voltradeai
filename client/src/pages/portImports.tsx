// US port imports (#/data/imports): Census monthly import values by port.
// Reported numbers only. The national total, the month to month change, 0
// against a missing figure, and the check of the sum are in lib/portImports.ts
// (tested).
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useState, useSyncExternalStore, type CSSProperties } from "react";
import { ArrowLeft, ExternalLink, Ship } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import {
  splitNational, monthsOf, joinMonths, reconcile, sortRows, filterRows,
  type ImportObs, type SortKey,
} from "@/lib/portImports";
import { fmtKilograms, getUnits, subscribeUnits } from "@/lib/units";

interface ImportsResponse {
  kind?: string;
  enabled?: boolean;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  count?: number;
  imports?: ImportObs[];
}

// USD, not unit-switched (currency is not a measurement system) — compact,
// because a port column spans $600K to $317B.
const usd = (n: number | null | undefined): string => {
  if (n == null) return "—";
  const a = Math.abs(n);
  if (a >= 1e9) return `$${(n / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `$${(n / 1e3).toFixed(1)}K`;
  return `$${n.toFixed(0)}`;
};

const exact = (n: number | null | undefined): string =>
  n == null ? "no figure published" : `$${n.toLocaleString("en-US")}`;

// Signed, uncoloured on purpose: a rise in imports is not "good" and a fall is
// not "bad" — painting this column green/red would assert a directional read
// this page has no validated basis for. The sign carries the direction.
const pct = (d: number | null): string => (d == null ? "—" : `${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}%`);

const monthLabel = (m: string): string => {
  const [y, mo] = m.split("-");
  const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const name = names[Number(mo) - 1];
  return name ? `${name} ${y}` : m;
};

const DEFAULT_LIMIT = 50;

// Native <select>/<input> inherit the page font and colour globally
// (index.css) but keep the UA's own background, which reads as light-on-light
// in some browsers against this dark surface. Themed here with the existing
// surface/border tokens rather than by adding global CSS for three controls.
const CONTROL: CSSProperties = {
  background: "var(--surface-2)",
  border: "1px solid var(--border)",
  borderRadius: 5,
  color: "var(--text-primary)",
  padding: "3px 6px",
};

export default function PortImportsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<ImportsResponse>("/api/data/imports");
  const data = feed.data;
  const [month, setMonth] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("gen_val");
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);
  // The unit preference is a live store, so the weight column re-renders when
  // the user flips imperial/metric in the layers panel without a reload.
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);


  const { ports, national } = useMemo(() => splitNational(data?.imports), [data]);
  const months = useMemo(() => monthsOf(data?.imports), [data]);
  const selected = month && months.includes(month) ? month : months[0] ?? null;
  const prevMonth = selected ? months[months.indexOf(selected) + 1] ?? null : null;

  const rows = useMemo(
    () => (selected ? joinMonths(ports, selected, prevMonth) : []),
    [ports, selected, prevMonth],
  );
  const check = useMemo(
    () => (selected ? reconcile(rows, national, selected) : null),
    [rows, national, selected],
  );
  const shown = useMemo(() => sortRows(filterRows(rows, query), sortKey), [rows, query, sortKey]);
  const visible = showAll ? shown : shown.slice(0, DEFAULT_LIMIT);

  const nat = selected ? national.find((r) => r.month === selected) ?? null : null;
  const natPrev = prevMonth ? national.find((r) => r.month === prevMonth) ?? null : null;
  const natDelta =
    nat?.gen_val != null && natPrev?.gen_val ? (nat.gen_val - natPrev.gen_val) / natPrev.gen_val : null;

  const inactive = data ? data.enabled === false : false;
  const weightUnitNote = units === "imperial" ? "US short tons" : "metric tonnes";

  return (
    <div className="vt-filings-page" role="region" aria-label="US port imports">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Ship size={16} />
        <div>
          <h1 className="vt-filings-title">US port imports by month</h1>
          <div className="vt-filings-sub">
            What each port brought in, by value and by container weight.{" "}
            {months.length > 0 ? `${months.length} month${months.length === 1 ? "" : "s"} on file. ` : ""}
            Source: {data?.attribution ?? "U.S. Census Bureau (USA Trade Online / FT920)"}.{" "}
            <a href="https://www.census.gov/foreign-trade/data/index.html" target="_blank" rel="noreferrer">
              Census trade data <ExternalLink size={11} />
            </a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && inactive && <div className="vt-filings-state">This feed isn't switched on yet.</div>}
      {data && !inactive && !selected && (
        <div className="vt-filings-state">No month is on file yet.</div>
      )}

      {data && !inactive && selected && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub">
            The Census Bureau publishes each month about <strong>45 days</strong> after it ends, so the newest month here is
            not the current one. Figures can be revised later. This shows the reported numbers. It is not a forecast.
          </div>

          <div className="vt-filings-sub" style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <label>
              Month{" "}
              <select style={CONTROL} value={selected} onChange={(e) => { setMonth(e.target.value); setShowAll(false); }}>
                {months.map((m) => <option key={m} value={m}>{monthLabel(m)}</option>)}
              </select>
            </label>
            <label>
              Sort by{" "}
              <select style={CONTROL} value={sortKey} onChange={(e) => setSortKey(e.target.value as SortKey)}>
                <option value="gen_val">Value of all imports</option>
                <option value="cnt_val">Value in containers</option>
                <option value="cnt_wgt">Container weight</option>
                <option value="delta">Change from the month before</option>
                <option value="port_name">Port name</option>
              </select>
            </label>
            <label>
              Find{" "}
              <input
                type="search"
                style={CONTROL}
                value={query}
                placeholder="port name or code"
                onChange={(e) => { setQuery(e.target.value); setShowAll(false); }}
              />
            </label>
          </div>

          {nat && (
            <div className="vt-filings-sub">
              <strong>All ports, {monthLabel(selected)}:</strong>{" "}
              <span title={exact(nat.gen_val)}>{usd(nat.gen_val)}</span> of imports
              {natDelta != null && <span> ({pct(natDelta)} vs {monthLabel(prevMonth!)})</span>}
              {" · "}
              <span title={exact(nat.cnt_val)}>{usd(nat.cnt_val)}</span> in containers
              {" · "}
              <span title={nat.cnt_wgt == null ? "no figure published" : `${nat.cnt_wgt.toLocaleString("en-US")} kg`}>
                {fmtKilograms(nat.cnt_wgt, units)}
              </span>{" "}
              of container freight. This is the Census Bureau's own national total. It is not a row in the table below.
            </div>
          )}

          {check && (
            <div className="vt-filings-sub">
              {check.published == null
                ? "The Census Bureau published no national total for this month, so we could not check that the ports add up."
                : check.exact
                  ? `Checked: the ${rows.length} ports add up to ${exact(check.sum)}, exactly the national total for ${monthLabel(selected)}.`
                  : `The ${rows.length} ports add up to ${exact(check.sum)}, but the national total is ${exact(check.published)}, a difference of ${exact(check.diff)}. Treat the list of ports as incomplete for this month.`}
            </div>
          )}

          <div className="vt-filings-sub">
            A <strong>0</strong> in a container column is a real figure: airports, inland ports and land crossings move no
            container ships. A dash means no figure was published. The change column is blank where the port has no figure for
            the month before, or where that figure was $0. A port without a name in the source is listed by its Census code.
            Weights are in {weightUnitNote}, following your unit setting.
          </div>

          {shown.length === 0 ? (
            <div className="vt-filings-state">
              {query ? `No port matches "${query}" in ${monthLabel(selected)}.` : "No ports are listed for this month."}
            </div>
          ) : (
            <>
              <div className="vt-filings-tablewrap">
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      <th>Port</th>
                      <th>Code</th>
                      <th className="num">All imports</th>
                      <th className="num">In containers</th>
                      <th className="num">Container weight</th>
                      <th className="num">vs {prevMonth ? monthLabel(prevMonth) : "prior month"}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visible.map((r) => (
                      <tr key={r.port}>
                        <td data-l="Port">{r.port_name ?? <em>no name given</em>}</td>
                        <td data-l="Code">{r.port}</td>
                        <td data-l="All imports" className="num" title={exact(r.gen_val)}>{usd(r.gen_val)}</td>
                        <td data-l="In containers" className="num" title={exact(r.cnt_val)}>{usd(r.cnt_val)}</td>
                        <td
                          data-l="Container weight"
                          className="num"
                          title={r.cnt_wgt == null ? "no figure published" : `${r.cnt_wgt.toLocaleString("en-US")} kg`}
                        >
                          {r.cnt_wgt == null ? "—" : fmtKilograms(r.cnt_wgt, units)}
                        </td>
                        <td data-l="Change" className="num">{pct(r.delta)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {shown.length > visible.length && (
                <button type="button" className="vt-streams-launch" onClick={() => setShowAll(true)}>
                  Show all {shown.length} ports
                  <span className="vt-streams-launch-sub">
                    Showing the first {visible.length} in the order you chose
                  </span>
                </button>
              )}
            </>
          )}

          <div className="vt-filings-sub">Source: US Census Bureau, FT920 monthly import statistics, public domain.</div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
