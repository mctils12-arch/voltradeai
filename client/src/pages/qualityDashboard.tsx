// Data quality (#/data/quality): how fresh each source and map layer is, how
// much position data was checked against pictures, one archive compared with its
// source's own record, and what we hold. Five separate reads, so one that fails
// says so in its own section and leaves the others up.
import { CopyLink } from "@/components/CopyLink";
import { fmtAgeH, layerHealthSummary, shownLayerRows, SOURCE_LABEL, type LayerHealthEntry } from "@/lib/layerContractView";
import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ShieldCheck, RefreshCw, Database } from "lucide-react";
import { FeedBody, fetchJson, useFeed } from "@/lib/feed";
import { firesCheckLines, type FiresCheck } from "@/lib/archiveChecks";
import { archiveRows, fmtBytes, offsiteLines, type ArchiveStats, type OffloadStatus } from "@/lib/archiveView";
import {
  FRESH_ALARM, FRESH_COLOR, FRESH_LABEL, FRESH_GROUP_LABEL, fmtCadence, fmtHours, fmtUtc, freshnessSummary, isFreshnessTable, shownFreshRows, type FreshnessTable,
} from "@/lib/freshnessView";

interface StreamHealthSummary {
  total: number;
  live: number;
  recent: number;
  stale: number;
  no_data: number;
}
interface ArchiveKindSummary { kind: string; files: number; bytes: number }
interface ArchiveSummary { total_bytes: number; total_files: number; kinds: ArchiveKindSummary[] }
interface VerificationCategory { verified: number; total: number; method: string }
interface VerificationCoverage { sites: VerificationCategory; ports: VerificationCategory; plants: VerificationCategory }
interface QualityPayload {
  generated_at: string;
  streams_warming_up: boolean;
  streams: StreamHealthSummary;
  archive: ArchiveSummary;
  verification: VerificationCoverage;
}

const HEALTH_COLOR: Record<"live" | "recent" | "stale" | "no_data", string> = {
  live: "var(--accent-green)",
  recent: "var(--accent-blue, #4d9fff)",
  stale: "var(--accent-orange)",
  no_data: "var(--text-tertiary)",
};
// these groups hold the freshness table's verdicts, so they are named in its words
const HEALTH_LABEL: Record<"live" | "recent" | "stale" | "no_data", string> = {
  live: "on time", recent: "not judged", stale: "late or stale", no_data: "no data",
};

function pct(verified: number, total: number): number {
  return total > 0 ? Math.round((verified / total) * 1000) / 10 : 0;
}

/** archives listed before "show all": the largest, where the bytes are */
const ARCHIVES_SHOWN = 12;

export default function QualityDashboardView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<QualityPayload>("/api/data/quality-dashboard");
  const data = feed.data;
  // Archive checks (2026-11-20): an archive compared with its source's own
  // record. Its own request and its own failure: the panel above does not
  // depend on it.
  const [firesCheck, setFiresCheck] = useState<FiresCheck | null>(null);
  const [firesCheckError, setFiresCheckError] = useState(false);
  // Archive files and the off-site copy (UI coverage batch C, second part):
  // two more reads, each allowed to fail without taking the panel down.
  const [stats, setStats] = useState<ArchiveStats | null>(null);
  const [offload, setOffload] = useState<OffloadStatus | null>(null);
  const [archiveError, setArchiveError] = useState({ stats: false, offload: false });
  const [allArchives, setAllArchives] = useState(false);
  // Freshness (G.3, 2026-12-06): one table for every archive, FAA cycle and
  // scheduled job, the same one /api/health carries. Its own read.
  const [fresh, setFresh] = useState<FreshnessTable | null>(null);
  const [freshError, setFreshError] = useState(false);
  const [allFresh, setAllFresh] = useState(false);
  const [allLayers, setAllLayers] = useState(false);
  const loadFresh = async () => {
    try {
      const body: unknown = await fetchJson("/api/data/freshness");
      // a 200 that is not the table (a bare {} did this, 2026-12-07) is "did not load", never a crash
      if (!isFreshnessTable(body)) throw new Error("not a freshness table");
      setFresh(body);
      setFreshError(false);
    } catch {
      setFreshError(true);
    }
  };
  const loadArchive = async () => {
    const [st, off] = await Promise.allSettled([fetchJson("/api/data/archive/stats"), fetchJson("/api/data/archive/offload-status")]);
    if (st.status === "fulfilled") setStats(st.value);
    if (off.status === "fulfilled") setOffload(off.value);
    setArchiveError({ stats: st.status === "rejected", offload: off.status === "rejected" });
  };
  const loadChecks = async () => {
    try {
      setFiresCheck(await fetchJson("/api/data/fires/completeness"));
      setFiresCheckError(false);
    } catch {
      setFiresCheckError(true);
    }
  };

  const loadParts = () => { void loadChecks(); void loadArchive(); void loadFresh(); };
  useEffect(() => { loadParts(); }, []);
  // a part that failed again keeps its last figures; the page names it
  const oldParts = [
    freshError && fresh ? "the freshness table" : "", firesCheckError && firesCheck ? "the fires check" : "",
    archiveError.stats && stats ? "the list of files" : "", archiveError.offload && offload ? "the off-site copy" : "",
  ].filter(Boolean);
  const rows = useMemo(() => archiveRows(stats, offload, Date.now()), [stats, offload]);
  const shownRows = allArchives ? rows : rows.slice(0, ARCHIVES_SHOWN);

  const healthRows = useMemo(() => {
    if (!data) return [];
    const s = data.streams;
    return (["live", "recent", "stale", "no_data"] as const).map((k) => ({
      key: k, label: HEALTH_LABEL[k], color: HEALTH_COLOR[k],
      count: s[k], pct: s.total > 0 ? Math.round((s[k] / s.total) * 100) : 0,
    }));
  }, [data]);

  const verifTiles = useMemo(() => {
    if (!data) return [];
    const v = data.verification;
    return [
      { name: "Strategic sites", cat: v.sites },
      { name: "Port areas", cat: v.ports },
      { name: "US power plants", cat: v.plants },
    ];
  }, [data]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Data quality dashboard">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <ShieldCheck size={16} />
        <div>
          <h1 className="vt-filings-title">Data quality</h1>
          <div className="vt-filings-sub">
            How fresh our data is, how much of it we have checked, and how much we hold.
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh dashboard" onClick={() => { feed.retry(); loadParts(); }}
                style={{ marginLeft: "auto" }} disabled={feed.loading}>
          <RefreshCw size={15} className={feed.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        <FeedBody feed={feed}>
        {feed.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
        {oldParts.length > 0 && <div className="vt-filings-sub" role="status">Not updated at the last try, so these are from the read before: {oldParts.join(", ")}.</div>}
        {data && (
          <>
            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>Data sources</h2>
                <span className="vt-quality-section-sub">
                  {data.streams_warming_up
                    ? "the server is still counting them after a restart"
                    : `${data.streams.total} sources that we record`}
                </span>
              </div>
              <div className="vt-quality-grid">
                {!data.streams_warming_up && healthRows.map((h) => (
                  <div key={h.key} className="vt-quality-tile" data-vt-quality-health={h.key}>
                    <div className="vt-quality-tile-value" style={{ color: h.color }}>{h.count}</div>
                    <div className="vt-quality-tile-label">{h.label}</div>
                    <div className="vt-quality-bar-track">
                      <div className="vt-quality-bar-fill" style={{ width: `${h.pct}%`, background: h.color }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="vt-filings-sub vt-streams-foot">
                Each source is judged against how often it normally updates. The list of{" "}
                <a href="#/data/streams" onClick={(e) => { e.preventDefault(); window.location.hash = "#/data/streams"; }}>
                  data sources
                </a> shows them one by one.
              </div>
            </section>

            <section className="vt-quality-section" data-vt-quality-freshness>
              <div className="vt-quality-section-head">
                <h2>Freshness</h2>
                <span className="vt-quality-section-sub">
                  every source, scheduled job and map dataset, against how often it should update
                </span>
              </div>
              {freshError && !fresh && <div className="vt-filings-sub" role="alert">The freshness table didn't load.{" "}<button type="button" className="vt-feed-retry" onClick={() => void loadFresh()}>Try again</button></div>}
              {!freshError && !fresh && <div className="vt-filings-sub">Loading…</div>}
              {fresh && (
                <>
                  <div className="vt-filings-sub" data-vt-fresh-summary>
                    {freshnessSummary(fresh)}
                    {fresh.missing_inputs.length > 0 && ` · ${fresh.missing_inputs.length} part${fresh.missing_inputs.length === 1 ? "" : "s"} of the table not read yet`}
                  </div>
                  <div className="vt-filings-tablewrap vt-tablewrap-flow">
                    <table className="vt-filings-table">
                      <thead>
                        <tr><th>Source</th><th>Kind</th><th>Newest record</th><th className="num">Should update</th><th className="num">Age</th><th>Status</th></tr>
                      </thead>
                      <tbody>
                        {shownFreshRows(fresh, allFresh).map((r) => (
                          <tr key={r.id} data-vt-fresh={r.id} data-vt-fresh-status={r.status} title={r.note ?? undefined}>
                            <td data-l="Source">
                              {/* one flex item, as in the layers table below: the note ran over the label on a phone */}
                              <div style={{ minWidth: 0, textAlign: "left" }}>
                                {r.label}
                                {/* a problem row says why, readable without hover (390 px has none) */}
                                {FRESH_ALARM.includes(r.status) && r.note && <div className="vt-filings-sub" data-vt-fresh-why style={{ maxWidth: "60ch" }}>{r.note}</div>}
                              </div>
                            </td>
                            <td data-l="Kind">{FRESH_GROUP_LABEL[r.group]}</td>
                            <td data-l="Newest record" style={{ whiteSpace: "nowrap" }}>{fmtUtc(r.newest)}</td>
                            <td data-l="Should update" className="num" style={{ whiteSpace: "nowrap" }}>{fmtCadence(r.cadence_h)}</td>
                            <td data-l="Age" className="num" style={{ whiteSpace: "nowrap" }}>{fmtHours(r.age_h)}</td>
                            <td data-l="Status" style={{ color: FRESH_COLOR[r.status], whiteSpace: "nowrap" }}>{FRESH_LABEL[r.status]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {fresh.rows.length > shownFreshRows(fresh, false).length && (
                    <button type="button" className="vt-pua-more" data-vt-fresh-more onClick={() => setAllFresh((v) => !v)}>
                      {allFresh ? "Show the problems and the first rows only" : `Show all ${fresh.rows.length} sources`}
                    </button>
                  )}
                  <div className="vt-filings-sub vt-streams-foot">
                    Late means more than twice as old as it should be, and stale more than five times. FAA charts and
                    airport data come in cycles: they are on time while their cycle is in effect. Sources that write only
                    when something happens, or that are updated by hand, are listed with their age and not judged. A map
                    dataset, such as cables or pipelines, is stale once its oldest source passes the limit we set for it. A
                    row marked as serving counts how many requests the server answered with an error in the last hour: late above 5%,
                    stale above 25%. A row with a problem says why under its name. Read at {fmtUtc(fresh.evaluated_at)}.
                  </div>
                </>
              )}
            </section>

            {/* Map layers (2026-12-15, server/layerContract.ts): every layer's verdict from the
                table above, through datacore/layer_sources.json — the same verdict its layer row shows */}
            {fresh && Array.isArray((fresh as { layers?: unknown }).layers) && (() => {
              const layers = (fresh as unknown as { layers: LayerHealthEntry[] }).layers;
              return (
                <section className="vt-quality-section" data-vt-quality-layers>
                  <div className="vt-quality-section-head">
                    <h2>Map layers</h2>
                    <span className="vt-quality-section-sub">every layer of the data map, against the source that feeds it</span>
                  </div>
                  <div className="vt-filings-sub" data-vt-layers-summary>{layerHealthSummary(layers)}</div>
                  <div className="vt-filings-tablewrap vt-tablewrap-flow">
                    <table className="vt-filings-table">
                      <thead><tr><th>Layer</th><th>Fed by</th><th className="num">Age</th><th>Status</th></tr></thead>
                      <tbody>
                        {shownLayerRows(layers, allLayers).map((l) => {
                          return (
                            <tr key={l.id} data-vt-layer-health={l.id} data-vt-layer-status={l.status} title={l.note}>
                              <td data-l="Layer">
                                {/* one flex item: on a phone the cell is a label/value flex row, and a
                                    bare name beside its note was squeezed into a one-word column */}
                                <div style={{ minWidth: 0, textAlign: "left" }}>
                                  {l.name}
                                  {(l.alarm || l.status === "unjudged") && <div className="vt-filings-sub" style={{ maxWidth: "60ch" }}>{l.note}</div>}
                                </div>
                              </td>
                              <td data-l="Fed by">{l.row ?? SOURCE_LABEL[l.source] ?? l.source}</td>
                              <td data-l="Age" className="num" style={{ whiteSpace: "nowrap" }}>{fmtAgeH(l.age_h) || "—"}</td>
                              <td data-l="Status" style={{ whiteSpace: "nowrap", color: l.status === "unjudged" ? "var(--text-tertiary)" : FRESH_COLOR[l.status as keyof typeof FRESH_COLOR] }}>
                                {l.status === "unjudged" ? "not judged" : FRESH_LABEL[l.status as keyof typeof FRESH_LABEL] ?? l.status}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  {layers.length > shownLayerRows(layers, false).length && (
                    <button type="button" className="vt-pua-more" data-vt-layers-more onClick={() => setAllLayers((v) => !v)}>
                      {allLayers ? "Show the flagged layers and the first rows only" : `Show all ${layers.length} layers`}
                    </button>
                  )}
                  <div className="vt-filings-sub vt-streams-foot">
                    A layer is as fresh as the source behind it. A layer with a problem is also dimmed and labelled in the
                    layers panel. Layers that your browser loads straight from the provider, and fixed reference maps, are
                    listed as not judged, with the provider's name.
                  </div>
                </section>
              );
            })()}

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>Positions checked</h2>
                <span className="vt-quality-section-sub">how many positions we have compared with satellite pictures so far</span>
              </div>
              <div className="vt-quality-grid">
                {verifTiles.map((t) => (
                  <div key={t.name} className="vt-quality-tile">
                    <div className="vt-quality-tile-value">
                      {t.cat.verified.toLocaleString()}<span className="vt-quality-tile-of">/{t.cat.total.toLocaleString()}</span>
                    </div>
                    <div className="vt-quality-tile-label">{t.name}</div>
                    <div className="vt-quality-bar-track">
                      <div className="vt-quality-bar-fill" style={{ width: `${pct(t.cat.verified, t.cat.total)}%`, background: "var(--accent)" }} />
                    </div>
                    <div className="vt-quality-tile-pct">{pct(t.cat.verified, t.cat.total)}% checked</div>
                  </div>
                ))}
              </div>
            </section>

            <section className="vt-quality-section" data-vt-quality-checks>
              <div className="vt-quality-section-head">
                <h2>Compared with the source</h2>
                <span className="vt-quality-section-sub">our recording against the source's own record, and what we did about the difference</span>
              </div>
              <div className="vt-quality-check">
                <div className="vt-quality-check-name">Active fires (NASA FIRMS)</div>
                {firesCheckError && !firesCheck && <div className="vt-filings-sub" role="alert">This check didn't load.{" "}<button type="button" className="vt-feed-retry" onClick={() => void loadChecks()}>Try again</button></div>}
                {!firesCheckError && !firesCheck && <div className="vt-filings-sub">Loading…</div>}
                {firesCheck && (
                  <ul className="vt-quality-check-lines">
                    {firesCheckLines(firesCheck, Date.now()).map((line) => <li key={line}>{line}</li>)}
                  </ul>
                )}
              </div>
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>How much we hold</h2>
                <span className="vt-quality-section-sub">
                  <Database size={12} style={{ verticalAlign: -2, marginRight: 3 }} />
                  {fmtBytes(data.archive.total_bytes)} across {data.archive.total_files.toLocaleString()} files on our server
                </span>
              </div>
              <div className="vt-quality-kinds">
                {data.archive.kinds.slice(0, 12).map((k) => {
                  const maxBytes = data.archive.kinds[0]?.bytes || 1;
                  return (
                    <div key={k.kind} className="vt-quality-kind-row">
                      <span className="vt-quality-kind-name">{k.kind}</span>
                      <span className="vt-quality-kind-bar-track">
                        <span className="vt-quality-kind-bar-fill" style={{ width: `${Math.max(2, (k.bytes / maxBytes) * 100)}%` }} />
                      </span>
                      <span className="vt-quality-kind-bytes">{fmtBytes(k.bytes)}</span>
                    </div>
                  );
                })}
                {data.archive.kinds.length > 12 && (
                  <div className="vt-filings-sub">+ {data.archive.kinds.length - 12} smaller ones not shown</div>
                )}
                {data.archive.kinds.length === 0 && (
                  <div className="vt-filings-state">Nothing is recorded yet.</div>
                )}
              </div>
            </section>

            <section className="vt-quality-section" data-vt-quality-files>
              <div className="vt-quality-section-head">
                <h2>Archive files</h2>
                <span className="vt-quality-section-sub">
                  how many files each source has, the first and the newest, and what is also held off-site
                </span>
              </div>
              {archiveError.stats && !stats && <div className="vt-filings-sub" role="alert">The list of files didn't load.{" "}<button type="button" className="vt-feed-retry" onClick={() => void loadArchive()}>Try again</button></div>}
              {!archiveError.stats && !stats && <div className="vt-filings-sub">Loading…</div>}
              {stats && rows.length === 0 && <div className="vt-filings-sub">No source has a file yet.</div>}
              {rows.length > 0 && (
                <>
                  <div className="vt-filings-tablewrap vt-tablewrap-flow">
                    <table className="vt-filings-table">
                      <thead>
                        <tr><th>Archive</th><th className="num">Files</th><th className="num">Size</th><th>First file</th><th>Newest file</th><th>Off-site</th></tr>
                      </thead>
                      <tbody>
                        {shownRows.map((r) => (
                          <tr key={r.kind} data-vt-archive={r.kind}>
                            <td data-l="Archive">{r.kind}</td>
                            <td data-l="Files" className="num">{r.files.toLocaleString("en-US")}</td>
                            <td data-l="Size" className="num">{r.files ? fmtBytes(r.bytes) : "—"}</td>
                            <td data-l="First file">{r.first}</td>
                            <td data-l="Newest file">{r.newest}{r.age ? ` (${r.age})` : ""}</td>
                            <td data-l="Off-site">{r.offsite || (offload ? "—" : archiveError.offload ? "not loaded" : "…")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {rows.length > ARCHIVES_SHOWN && (
                    <button type="button" className="vt-pua-more" data-vt-archive-more onClick={() => setAllArchives((v) => !v)}>
                      {allArchives ? `Show the ${ARCHIVES_SHOWN} largest only` : `Show all ${rows.length} archives`}
                    </button>
                  )}
                  <div className="vt-filings-sub vt-streams-foot">
                    The age is counted in days from the date in the file's name. A source that publishes weekly or quarterly is
                    not late because its newest file is days old. A source with no file here and files off-site was moved there,
                    not lost.
                  </div>
                </>
              )}
            </section>

            <section className="vt-quality-section" data-vt-quality-offsite>
              <div className="vt-quality-section-head">
                <h2>Off-site copy</h2>
                <span className="vt-quality-section-sub">a second copy of what we record, kept apart from our server and compared with it</span>
              </div>
              <div className="vt-quality-check">
                {archiveError.offload && !offload && <div className="vt-filings-sub" role="alert">The off-site status didn't load.{" "}<button type="button" className="vt-feed-retry" onClick={() => void loadArchive()}>Try again</button></div>}
                {!archiveError.offload && !offload && <div className="vt-filings-sub">Loading…</div>}
                {offload && (
                  <ul className="vt-quality-check-lines">
                    {offsiteLines(offload, Date.now()).map((line) => <li key={line}>{line}</li>)}
                  </ul>
                )}
              </div>
            </section>
          </>
        )}
        </FeedBody>
      </div>
    </div>
  );
}
