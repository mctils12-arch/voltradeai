// Data sources (#/data/streams): every source we record, how fresh it is, how
// much we hold and under what terms. The list is the server's own inventory
// (server/streamsInventory.ts); its working text is turned into plain words in
// lib/streamWords.ts (tested).
// Below it, the FAA's live connections (lib/swimFeeds.ts).
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, Database, RefreshCw, Search } from "lucide-react";
import { parseSwimFeeds, feedAge, feedCounts, feedsSentence, FEED_STATE_WORDS, type FeedsView, type FeedState } from "@/lib/swimFeeds";
import { FRESH_LABEL, type FreshStatus } from "@/lib/freshnessView";
import { FeedBody, fetchJson, useFeed } from "@/lib/feed";
import { STATE_GLOSSARY, fileAge, plainCadence, plainField, plainTerms, stateWords, streamName } from "@/lib/streamWords";

interface StreamRow {
  stream: string;
  source: string;
  attribution: string;
  license: string;
  started: string;
  cadence: string;
  files: number;
  bytes: number;
  newest_file: string | null;
  age_hours: number | null;
  records_newest_file: number | null;
  latest_peek: string | null;
  health: "live" | "recent" | "stale" | "no-data";
  /** the freshness table's word (server/freshnessTable.ts); absent from an
   *  older deploy, null when the keyword fallback judged an unlisted stream */
  status?: FreshStatus | null;
}
interface Inventory { time?: number; count: number; streams: StreamRow[]; warming_up?: boolean; }

// The four groups hold the freshness table's verdicts (server/streamsInventory.ts
// judgeStreamHealth), so they are named in its words.
const HEALTH_LABEL: Record<StreamRow["health"], string> = {
  live: "on time", recent: "not judged", stale: "late or stale", "no-data": "no data",
};
/** the chip: the table's own word when the server sent one */
const chipLabel = (s: StreamRow): string => (s.status && s.status !== "fresh" && s.status !== "session" ? FRESH_LABEL[s.status] : HEALTH_LABEL[s.health]);
const HEALTH_COLOR: Record<StreamRow["health"], string> = {
  live: "var(--accent-green)",
  recent: "var(--accent-blue, #4d9fff)",
  stale: "var(--accent-orange)",
  "no-data": "var(--text-tertiary)",
};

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
  const inventory = useFeed<Inventory>("/api/data/streams");
  const inv = inventory.data;
  const streams = useMemo(() => inv?.streams ?? [], [inv]);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("all");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});
  // the FAA's live feeds: their own read, so a failure here never hides the archive inventory (and the reverse)
  const [feeds, setFeeds] = useState<{ view: FeedsView | null; at: number; failed: boolean } | null>(null);
  const loadFeeds = async () => {
    try {
      const view = parseSwimFeeds(await fetchJson("/api/data/swim/products"), Date.now());
      setFeeds({ view, at: Date.now(), failed: !view });
    } catch (err) {
      console.warn("[streams] FAA feed status not read:", err);
      setFeeds((f) => ({ view: f?.view ?? null, at: f?.at ?? Date.now(), failed: true }));
    }
  };

  useEffect(() => { void loadFeeds(); }, []);

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: streams.length };
    for (const s of streams) c[s.health] = (c[s.health] || 0) + 1;
    return c;
  }, [streams]);

  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return streams
      .filter((s) => filter === "all" || s.health === filter)
      .filter((s) => !needle
        || s.stream.includes(needle)
        || streamName(s.stream).toLowerCase().includes(needle)
        || s.source.toLowerCase().includes(needle)
        || s.attribution.toLowerCase().includes(needle));
  }, [streams, filter, q]);

  const totalBytes = useMemo(() => streams.reduce((a, s) => a + s.bytes, 0), [streams]);

  return (
    <div className="vt-filings-page" role="region" aria-label="Streams inventory">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Database size={16} />
        <div>
          <h1 className="vt-filings-title">Data sources</h1>
          <div className="vt-filings-sub">
            {inv && !inventory.warming
              ? `${streams.length} archived streams, ${fmtBytes(totalBytes)} in all. This is every data source we record.`
              : "Every data source we record, and how fresh it is."}
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh inventory" onClick={() => { inventory.retry(); void loadFeeds(); }}
                style={{ marginLeft: "auto" }} disabled={inventory.loading}>
          <RefreshCw size={15} className={inventory.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        <div className="vt-filings-filters" role="group" aria-label="Filter by health">
          {FILTERS.map((f) => (
            <button key={f} type="button" aria-pressed={filter === f}
                    className={`vt-filings-filter${filter === f ? " active" : ""}`}
                    onClick={() => setFilter(f)}>
              {f === "all" ? "all" : HEALTH_LABEL[f]} {streams.length > 0 ? `(${counts[f] ?? 0})` : ""}
            </button>
          ))}
          <label className="vt-streams-search">
            <Search size={13} aria-hidden />
            <input type="search" className="vt-earnings-search" placeholder="Find a source"
                   aria-label="Filter streams by name or source"
                   value={q} onChange={(e) => setQ(e.target.value)} />
          </label>
        </div>

        <FeedBody feed={inventory} warming="The server is counting its files after a restart.">
        {inventory.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
        {shown.length === 0 && (
          <div className="vt-filings-state">{streams.length === 0 ? "The server lists no source right now." : "No source matches this filter."}</div>
        )}

        <div className="vt-streams-list">
          {shown.map((s) => (
            <div key={s.stream} className="vt-streams-card" data-health={s.health}>
              <button type="button" className="vt-streams-cardhead" aria-expanded={!!open[s.stream]}
                      onClick={() => setOpen((o) => ({ ...o, [s.stream]: !o[s.stream] }))}>
                <span className="vt-streams-name" title={s.stream}>{streamName(s.stream)}</span>
                <span className="vt-streams-chip" style={{ color: HEALTH_COLOR[s.health], borderColor: HEALTH_COLOR[s.health] }}
                      title={stateWords(s.status, s.health, s.age_hours)} data-status={s.status ?? undefined}>
                  {chipLabel(s)}
                </span>
                <span className="vt-streams-age">{fileAge(s.age_hours)}</span>
              </button>
              <div className="vt-streams-meta">
                <span>{s.files} file{s.files === 1 ? "" : "s"} · {fmtBytes(s.bytes)}</span>
                {s.records_newest_file !== null && <span>{s.records_newest_file.toLocaleString()} records in the newest file</span>}
                {s.started && <span>since {s.started.split(" ")[0]}</span>}
              </div>
              <div className="vt-streams-attr">{s.attribution}</div>
              {open[s.stream] && (
                <div className="vt-streams-detail">
                  {plainField(s.source) && <div><b>Source.</b> {plainField(s.source)}.</div>}
                  {plainCadence(s.cadence) && <div><b>How often it updates.</b> {plainCadence(s.cadence)}.</div>}
                  {plainTerms(s.license) && <div><b>Terms.</b> {plainTerms(s.license)}.</div>}
                  <div><b>State.</b> {stateWords(s.status, s.health, s.age_hours)}</div>
                  {s.latest_peek && (
                    <div className="vt-streams-peek">
                      <div className="vt-streams-peeklabel">The newest record, as we store it</div>
                      <pre>{s.latest_peek}</pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
        <div className="vt-filings-sub vt-streams-foot">{STATE_GLOSSARY}</div>
        </FeedBody>

        {/* FAA LIVE FEEDS ([PRODUCT] 2026-11-20): connections the server holds open, not files on the volume — kept
            apart from the archive list above so a count of "archived streams" stays a count of archives */}
        {feeds ? (
          <section className="vt-streams-feeds" data-vt-faa-feeds data-state={feeds.view ? (feeds.failed ? "stale" : "ready") : "unreadable"} aria-label="FAA live feeds">
            <div className="vt-streams-feedshead">
              <h2 className="vt-streams-name">FAA live feeds</h2>
              <span className="vt-filings-sub" data-vt-faa-feeds-say>
                {feeds.view ? feedsSentence(feeds.view) : "The feed status could not be read just now."}
                {feeds.view && feeds.failed ? " · the last update didn't load, so this is the one before it" : ""}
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
                    {f.lastError && f.state === "disconnected" ? <div className="vt-streams-attr" style={{ color: "var(--accent-orange)" }}>The connection dropped. The server keeps trying to connect again.</div> : null}
                  </div>
                ))}
              </div>
            ) : null}
            <div className="vt-filings-sub vt-streams-foot">
              Source: FAA System Wide Information Management (SWIM), read by our server. These are live connections, not archives. We don't
              store their messages, and every count starts again when the server restarts. Traffic programs, airport runway reports and flight
              restrictions still in force are saved, each minute, so those lists survive a restart. We don't show FAA data for aircraft on the
              FAA's privacy list (LADD). Status as of {new Date(feeds.at).toISOString().slice(11, 19)}Z.
            </div>
          </section>
        ) : null}

      </div>
    </div>
  );
}
