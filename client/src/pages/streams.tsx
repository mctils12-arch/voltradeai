// StreamsView — the streams inventory (#/data/streams). DATACORE MAXIMUS
// Phase 4: every archived stream visible in one place — source, hypothesis,
// recording-since, count, freshness, health, latest-record peek.
// Mobile-first (390px is the primary viewport): stacked cards, no tables.
// Coverage is mechanical: the list renders /api/data/streams verbatim, which
// enumerates datacore/manifests/ at runtime — no hand-picked stream list
// exists anywhere in the client (inventory-coverage ratchet, Phase 5).
// DESIGN.md-governed: reuses the .vt-filings-* shell, theme tokens only,
// designed loading/warming/error/empty states.
import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, Database, RefreshCw, Search } from "lucide-react";
import { parseSwimFeeds, feedAge, feedCounts, feedsSentence, FEED_STATE_WORDS, type FeedsView, type FeedState } from "@/lib/swimFeeds";
import { FRESH_LABEL, type FreshStatus } from "@/lib/freshnessView";

interface StreamRow {
  stream: string;
  source: string;
  attribution: string;
  license: string;
  started: string;
  cadence: string;
  hypothesis: string;
  storage: string;
  written_by: string;
  files: number;
  bytes: number;
  newest_file: string | null;
  age_hours: number | null;
  records_newest_file: number | null;
  latest_peek: string | null;
  peek_note: string | null;
  health: "live" | "recent" | "stale" | "no-data";
  /** the freshness table's word (server/freshnessTable.ts); absent from an
   *  older deploy, null when the keyword fallback judged an unlisted stream */
  status?: FreshStatus | null;
  health_note: string;
}
interface Inventory { time?: number; count: number; streams: StreamRow[]; warming_up?: boolean; }

// 2026-12-16: health is the freshness table's verdict (server/streamsInventory.ts
// judgeStreamHealth), bucketed: fresh -> live, late or stale -> stale, shown-not-
// judged (event, session, off season) -> recent, no record -> no-data. The
// labels say what each bucket now holds, in the table's words.
const HEALTH_LABEL: Record<StreamRow["health"], string> = {
  live: "fresh", recent: "not judged", stale: "late or stale", "no-data": "no data",
};
/** the chip: the table's own word when the server sent one */
const chipLabel = (s: StreamRow): string => (s.status ? FRESH_LABEL[s.status] : HEALTH_LABEL[s.health]);
const HEALTH_COLOR: Record<StreamRow["health"], string> = {
  live: "var(--accent-green)",
  recent: "var(--accent-blue, #4d9fff)",
  stale: "var(--accent-orange)",
  "no-data": "var(--text-tertiary)",
};

function fmtAge(h: number | null): string {
  if (h === null) return "never";
  if (h < 1) return `${Math.round(h * 60)}m ago`;
  if (h < 48) return `${h.toFixed(1)}h ago`;
  return `${(h / 24).toFixed(1)}d ago`;
}
function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(1)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(1)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(0)} KB`;
  return `${b} B`;
}

const FILTERS: Array<"all" | StreamRow["health"]> = ["all", "live", "recent", "stale", "no-data"];

// FAA live feeds (2026-11-20, lib/swimFeeds.ts): the chip colour per state — the same four tokens as the archive health
const FEED_COLOR: Record<FeedState, string> = {
  receiving: "var(--accent-green)", quiet: "var(--accent-orange)", disconnected: "var(--accent-red)",
  not_consumed: "var(--text-tertiary)", not_set_up: "var(--text-tertiary)",
};

export default function StreamsView({ onBack }: { onBack: () => void }) {
  const [inv, setInv] = useState<Inventory | null>(null);
  const [error, setError] = useState(false);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("all");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [refreshing, setRefreshing] = useState(false);
  // the FAA's live feeds: their own read, so a failure here never hides the archive inventory (and the reverse)
  const [feeds, setFeeds] = useState<{ view: FeedsView | null; at: number; failed: boolean } | null>(null);
  const loadFeeds = async () => {
    try {
      const r = await fetch("/api/data/swim/products");
      if (!r.ok) throw new Error(String(r.status));
      const view = parseSwimFeeds(await r.json(), Date.now());
      setFeeds({ view, at: Date.now(), failed: !view });
    } catch (err) {
      console.warn("[streams] FAA feed status not read:", err);
      setFeeds((f) => ({ view: f?.view ?? null, at: f?.at ?? Date.now(), failed: true }));
    }
  };

  const load = async () => {
    setRefreshing(true);
    try {
      const r = await fetch("/api/data/streams");
      // crash-guard (repair 2026-08-06): a JSON-bodied 5xx parsed fine and
      // crashed downstream on missing fields — route errors to the error state.
      if (!r.ok) throw new Error(String(r.status));
      setInv(await r.json());
      setError(false);
    } catch {
      setError(true);
    } finally {
      setRefreshing(false);
    }
  };
  useEffect(() => { void load(); void loadFeeds(); }, []);

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: inv?.streams.length || 0 };
    for (const s of inv?.streams || []) c[s.health] = (c[s.health] || 0) + 1;
    return c;
  }, [inv]);

  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (inv?.streams || [])
      .filter((s) => filter === "all" || s.health === filter)
      .filter((s) => !needle
        || s.stream.includes(needle)
        || s.source.toLowerCase().includes(needle)
        || s.attribution.toLowerCase().includes(needle));
  }, [inv, filter, q]);

  const totalBytes = useMemo(() => (inv?.streams || []).reduce((a, s) => a + s.bytes, 0), [inv]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Streams inventory">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Database size={16} />
        <div>
          <div className="vt-filings-title">Streams inventory</div>
          <div className="vt-filings-sub">
            {inv && !inv.warming_up
              ? `${inv.count} archived streams · ${fmtBytes(totalBytes)} on the volume · every manifested stream listed — nothing hand-picked`
              : inv?.warming_up ? "first archive scan in progress — retry shortly"
              : error ? "inventory unavailable — retry below" : "loading…"}
          </div>
        </div>
        <button className="vt-icon-btn" aria-label="Refresh inventory" onClick={() => { void load(); void loadFeeds(); }}
                style={{ marginLeft: "auto" }} disabled={refreshing}>
          <RefreshCw size={15} className={refreshing ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        <div className="vt-filings-filters" role="tablist" aria-label="Filter by health">
          {FILTERS.map((f) => (
            <button key={f} type="button" role="tab" aria-selected={filter === f}
                    className={`vt-filings-filter${filter === f ? " active" : ""}`}
                    onClick={() => setFilter(f)}>
              {f === "all" ? "all" : HEALTH_LABEL[f]} {counts[f] ? `(${counts[f]})` : "(0)"}
            </button>
          ))}
          <label className="vt-streams-search">
            <Search size={13} aria-hidden />
            <input type="search" className="vt-earnings-search" placeholder="Filter streams…"
                   aria-label="Filter streams by name or source"
                   value={q} onChange={(e) => setQ(e.target.value)} />
          </label>
        </div>

        {error && !inv && (
          <div className="vt-filings-state">
            Could not load the inventory. <button type="button" className="vt-graph-example" onClick={() => void load()}>Retry</button>
          </div>
        )}
        {inv?.warming_up && (
          <div className="vt-filings-state">First archive scan is running on the server — refresh in a few seconds.</div>
        )}
        {inv && !inv.warming_up && shown.length === 0 && (
          <div className="vt-filings-state">No streams match this filter.</div>
        )}

        <div className="vt-streams-list">
          {shown.map((s) => (
            <div key={s.stream} className="vt-streams-card" data-health={s.health}>
              <button type="button" className="vt-streams-cardhead" aria-expanded={!!open[s.stream]}
                      onClick={() => setOpen((o) => ({ ...o, [s.stream]: !o[s.stream] }))}>
                <span className="vt-streams-name">{s.stream}</span>
                <span className="vt-streams-chip" style={{ color: HEALTH_COLOR[s.health], borderColor: HEALTH_COLOR[s.health] }}
                      title={s.health_note} data-status={s.status ?? undefined}>
                  {chipLabel(s)}
                </span>
                <span className="vt-streams-age">{fmtAge(s.age_hours)}</span>
              </button>
              <div className="vt-streams-meta">
                <span>{s.files} file{s.files === 1 ? "" : "s"} · {fmtBytes(s.bytes)}</span>
                {s.records_newest_file !== null && <span>{s.records_newest_file.toLocaleString()} records in newest file</span>}
                <span>since {s.started || "?"}</span>
              </div>
              <div className="vt-streams-attr">{s.attribution}</div>
              {open[s.stream] && (
                <div className="vt-streams-detail">
                  <div><b>Source.</b> {s.source}</div>
                  <div><b>Hypothesis.</b> {s.hypothesis}</div>
                  <div><b>Cadence.</b> {s.cadence}</div>
                  <div><b>Storage.</b> {s.storage}</div>
                  <div><b>Writer.</b> {s.written_by}</div>
                  <div><b>License.</b> {s.license}</div>
                  <div><b>Health.</b> {s.health_note}</div>
                  {s.latest_peek ? (
                    <div className="vt-streams-peek">
                      <div className="vt-streams-peeklabel">Latest record ({s.newest_file})</div>
                      <pre>{s.latest_peek}</pre>
                    </div>
                  ) : (
                    <div><b>Peek.</b> {s.peek_note || "unavailable"}</div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>

        {/* FAA LIVE FEEDS ([PRODUCT] 2026-11-20): connections the server holds open, not files on the volume — kept
            apart from the archive list above so a count of "archived streams" stays a count of archives */}
        {feeds ? (
          <section className="vt-streams-feeds" data-vt-faa-feeds data-state={feeds.view ? (feeds.failed ? "stale" : "ready") : "unreadable"} aria-label="US air traffic feeds">
            <div className="vt-streams-feedshead">
              <span className="vt-streams-name">US air traffic feeds</span>
              <span className="vt-filings-sub" data-vt-faa-feeds-say>
                {feeds.view ? feedsSentence(feeds.view) : "The feed status could not be read just now."}
                {feeds.view && feeds.failed ? " · the last refresh failed; showing the previous reading" : ""}
              </span>
            </div>
            {feeds.view ? (
              <div className="vt-streams-list">
                {feeds.view.feeds.map((f) => (
                  <div key={f.id} className="vt-streams-card" data-vt-faa-feed={f.id} data-state={f.state}>
                    {/* name and state on the first line; the age rides the counts line, so a phone never breaks the name into three */}
                    <div className="vt-streams-cardhead" style={{ cursor: "default", flexWrap: "wrap" }}>
                      <span className="vt-streams-name">{f.name} <span style={{ color: "var(--text-tertiary)", fontWeight: 400 }}>{f.id}</span></span>
                      <span className="vt-streams-chip" style={{ color: FEED_COLOR[f.state], borderColor: FEED_COLOR[f.state], marginLeft: "auto" }}>{FEED_STATE_WORDS[f.state]}</span>
                    </div>
                    <div className="vt-streams-meta">
                      {f.state === "not_set_up" || f.state === "not_consumed" ? null : <span data-vt-feed-age>last message {feedAge(f.lastMessageAt, feeds.at)}</span>}
                      <span data-vt-feed-counts>{feedCounts(f)}</span>
                    </div>
                    {f.use ? <div className="vt-streams-attr">Used for: {f.use}.</div> : null}
                    {f.lastError && f.state === "disconnected" ? <div className="vt-streams-attr" style={{ color: "var(--accent-orange)" }}>Last error: {f.lastError.slice(0, 160)}</div> : null}
                  </div>
                ))}
              </div>
            ) : null}
            <div className="vt-filings-sub vt-streams-foot">
              Source: the US air traffic system's live message feeds, read by this server. These are live connections, not archives: no message is stored,
              and every count starts again when the server restarts. Only the traffic programs, airport runway reports and flight restrictions still in
              force are saved, each minute, so those lists are read back after a restart. Filed flight data for an aircraft on the FAA's privacy (LADD) list is
              not served. Status as of {new Date(feeds.at).toISOString().slice(11, 19)}Z.
            </div>
          </section>
        ) : null}

        {inv && !inv.warming_up && (
          <div className="vt-filings-sub vt-streams-foot">
            Health is derived from newest-file age vs. each stream's cadence (raw age always shown).
            "no data" = key-gated, warming up, or a session-run pipeline that hasn't landed on this
            volume. Record counts shown are for the newest file; files/bytes cover the full archive.
          </div>
        )}
      </div>
    </div>
  );
}
