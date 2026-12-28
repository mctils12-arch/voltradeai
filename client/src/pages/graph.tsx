// Everything Graph (#/data/graph): how companies, insiders, facilities and
// ships are joined (server/entityGraph.ts). The list always shows the direct
// connections of the opened entity; the steps control only widens the count
// under its name. Searching is in lib/graphSearch.ts (tested).
import { CopyLink } from "@/components/CopyLink";
import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Search, Share2, Building2, User, Factory, Ship, Landmark } from "lucide-react";
import { useFeed } from "@/lib/feed";
import { lookupEntity, searchTerm, type GraphAnswer, type GraphRequest } from "@/lib/graphSearch";
import { scrollToDetails } from "@/lib/scrollToDetails";
import { asGraph, nameLast, previousStop, stepBack, stepTo, type GraphStop } from "@/lib/graphTrail";
import { readKept, writeKept } from "@/lib/keptInSession";

type NodeType = "company" | "person" | "facility" | "vessel" | "institution";
type EdgeType = "insider_of" | "operates" | "calls_at" | "owns";

interface GNode { id: string; type: NodeType; label: string; attrs: Record<string, any>; }
interface GEdge {
  type: EdgeType; from: string; to: string; source: string;
  confidence: "high" | "medium" | "low" | "unverified";
  first_seen: string | null; last_seen: string | null; attrs: Record<string, any>;
}
interface Counts {
  nodes: number; edges: number;
  company: number; person: number; facility: number; vessel: number; institution: number;
  insider_of: number; operates: number; calls_at: number; owns: number;
}
interface Summary { kind: string; counts?: Counts; caveat?: string; warming_up?: boolean; }
interface Neighborhood {
  kind: string; entity?: string; hops?: number; caveat?: string;
  nodes?: GNode[]; edges?: GEdge[]; error?: string;
}

const TYPE_ICON: Record<NodeType, any> = { company: Building2, person: User, facility: Factory, vessel: Ship, institution: Landmark };
const TYPE_LABEL: Record<NodeType, string> = { company: "Company", person: "Person", facility: "Facility", vessel: "Vessel", institution: "Institution" };
const REL_LABEL: Record<EdgeType, { fwd: string; rev: string }> = {
  insider_of: { fwd: "insider at", rev: "has as insider" },
  operates: { fwd: "operates", rev: "operated by" },
  calls_at: { fwd: "visits", rev: "visited by" },
  owns: { fwd: "owns", rev: "owned by" },
};
const CONF_COLOR: Record<string, string> = {
  high: "var(--accent-green)", medium: "var(--accent-orange)",
  low: "var(--text-tertiary)", unverified: "var(--text-tertiary)",
};

function facilitySub(attrs: Record<string, any>): string {
  const bits = [attrs.kind, attrs.category, attrs.fuel].filter(Boolean);
  const op = attrs.operator || attrs.owner;
  if (op) bits.push(`run by ${op}`);
  return bits.join(" · ");
}

const REBUILD_RETRY_MS = 15_000;
/** the names opened here, kept for this browser tab */
const KEPT = "vt-lookup-graph";

export default function GraphView({ onBack }: { onBack: () => void }) {
  const summaryFeed = useFeed<Summary>("/api/data/graph");
  const summary = summaryFeed.data;
  const [kept] = useState(() => readKept(KEPT, asGraph));
  const last = kept?.trail[kept.trail.length - 1] ?? null;
  const [query, setQuery] = useState(last?.label ?? "");
  const [hops, setHops] = useState(kept?.hops ?? 1);
  const [request, setRequest] = useState<GraphRequest | null>(last ? { entity: last.entity, hops: kept?.hops ?? 1 } : null);
  /** the names opened one after another, the open one last */
  const [trail, setTrail] = useState<GraphStop[]>(kept?.trail ?? []);
  useEffect(() => { writeKept(KEPT, trail.length ? { trail, hops } : null); }, [trail, hops]);
  const [answer, setAnswer] = useState<GraphAnswer<Neighborhood> | null>(null);
  const [tick, setTick] = useState(0);
  const [opened, setOpened] = useState<{ id: string; label: string } | null>(last ? { id: last.entity, label: last.label } : null);
  const resultRef = useRef<HTMLDivElement>(null);
  const reveal = useRef(false);

  // One request at a time decides the page: a slower, older answer is dropped.
  // While the graph is being built the same search runs again by itself.
  useEffect(() => {
    if (!request) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    setAnswer((a) => (a?.state === "warming" ? a : null));
    void lookupEntity<Neighborhood>(request).then((a) => {
      if (stop) return;
      setAnswer(a);
      if (a.state === "warming") timer = setTimeout(() => setTick((t) => t + 1), REBUILD_RETRY_MS);
    });
    return () => { stop = true; if (timer) clearTimeout(timer); };
  }, [request, tick]);

  const result = answer?.state === "found" ? answer.result : null;
  // a pressed connection can be far down the list; the new entity opens at the top
  useEffect(() => {
    if (result && reveal.current) { reveal.current = false; scrollToDetails(resultRef.current); }
  }, [result]);

  const open = (entity: string, label = entity) => {
    if (!entity.trim()) return;
    // a search that found nothing is no place to go back to
    const found = answer?.state !== "missing" && !(result && !center);
    setTrail((t) => stepTo(found ? t : stepBack(t), { entity: entity.trim(), label: label.trim() }));
    setRequest({ entity: entity.trim(), hops });
  };
  const submit = (e: React.FormEvent) => { e.preventDefault(); open(searchTerm(query, opened), query); };
  const jumpTo = (nodeId: string, label: string) => {
    setQuery(label);
    setOpened({ id: nodeId, label });
    reveal.current = true;
    open(nodeId, label);
  };
  const before = previousStop(trail);
  const goBack = () => {
    if (!before) return;
    setTrail(stepBack(trail));
    setQuery(before.label);
    setOpened({ id: before.entity, label: before.label });
    reveal.current = true;
    setRequest({ entity: before.entity, hops });
  };
  const loading = !!request && !answer;

  const nodesById = new Map((result?.nodes || []).map((n) => [n.id, n]));
  const centerId = result?.entity;
  const center = centerId ? nodesById.get(centerId) : null;
  const centerLabel = center?.label;
  useEffect(() => { if (centerId && centerLabel) setTrail((t) => nameLast(t, { entity: centerId, label: centerLabel })); }, [centerId, centerLabel]);
  const direct = (result?.edges || [])
    .filter((e) => e.from === centerId || e.to === centerId)
    .map((edge) => {
      const isFwd = edge.from === centerId;
      const otherId = isFwd ? edge.to : edge.from;
      return { edge, other: nodesById.get(otherId), otherId, isFwd };
    })
    .filter((c): c is typeof c & { other: GNode } => !!c.other);

  return (
    <div className="vt-filings-page" role="region" aria-label="Everything Graph">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Share2 size={16} />
        <div>
          <h1 className="vt-filings-title">Everything Graph</h1>
          <div className="vt-filings-sub">
            How companies, their insiders, power plants, ports and ships are connected.{" "}
            {summary?.counts
              ? `${summary.counts.nodes.toLocaleString()} names and ${summary.counts.edges.toLocaleString()} connections.`
              : summaryFeed.warming ? "The server is building the graph after a restart. This takes a few minutes."
              : summaryFeed.error ? "The totals didn't load. You can still search." : ""}
          </div>
        </div>
        <CopyLink />
      </div>

      <div className="vt-graph-body">
        {summary?.counts && (
          <div className="vt-graph-counts" role="group" aria-label="Graph entity counts">
            <span><Building2 size={12} /> {summary.counts.company.toLocaleString()} companies</span>
            <span><User size={12} /> {summary.counts.person.toLocaleString()} people</span>
            <span><Factory size={12} /> {summary.counts.facility.toLocaleString()} facilities</span>
            <span><Ship size={12} /> {summary.counts.vessel.toLocaleString()} vessels</span>
            <span><Landmark size={12} /> {(summary.counts.institution ?? 0).toLocaleString()} institutions</span>
          </div>
        )}

        <form className="vt-filings-filters" onSubmit={submit}>
          <input
            type="search" className="vt-earnings-search"
            placeholder="Ticker, ship number (MMSI) or SEC number (CIK)"
            aria-label="Search the Everything Graph"
            value={query} onChange={(e) => { setQuery(e.target.value); if (!e.target.value) writeKept(KEPT, null); }}
          />
          {[1, 2, 3].map((h) => (
            <button key={h} type="button" aria-pressed={hops === h}
                    className={`vt-filings-filter${hops === h ? " active" : ""}`}
                    onClick={() => { setHops(h); if (request) setRequest({ entity: result?.entity ?? request.entity, hops: h }); }}>
              {h} step{h > 1 ? "s" : ""}
            </button>
          ))}
          <button type="submit" className="vt-filings-filter" disabled={loading || !query.trim()}>
            <Search size={13} /> {loading ? "Searching…" : "Search"}
          </button>
          {before && (
            <button type="button" className="vt-filings-filter" onClick={goBack}>
              <ArrowLeft size={13} aria-hidden="true" /> Back to {before.label}
            </button>
          )}
          <p className="sr-only" role="status">
            {result && center ? `${center.label}: ${direct.length.toLocaleString()} direct connection${direct.length === 1 ? "" : "s"}` : ""}
          </p>
        </form>

        {!request && (
          <div className="vt-filings-state">
            Search a company's ticker, an insider's SEC number (CIK) or a ship's number (MMSI) to see everything we have
            joined to it. Try{" "}
            <button type="button" className="vt-graph-example" onClick={() => { setQuery("STLD"); open("STLD"); }}>
              STLD
            </button>.
          </div>
        )}
        {loading && <div className="vt-filings-state" role="status">Searching…</div>}
        {answer?.state === "warming" && (
          <div className="vt-filings-state" role="status">
            The server is building the graph after a restart. Your search runs by itself as soon as it's ready.
          </div>
        )}
        {(answer?.state === "missing" || (result && !center)) && (
          <div className="vt-filings-state">
            We have nothing under "{request?.entity}". Try a company's ticker, an SEC number (CIK) or a ship's number (MMSI).
          </div>
        )}
        {answer?.state === "error" && (
          <div className="vt-filings-state" role="alert">
            The search didn't load. It may be a short outage.{" "}
            <button type="button" className="vt-feed-retry" onClick={() => { setAnswer(null); setTick((t) => t + 1); }}>Try again</button>
          </div>
        )}
        {result && center && (
          <div className="vt-graph-result" ref={resultRef}>
            <div className="vt-graph-center">
              <span className="vt-graph-typebadge" data-type={center.type}>{TYPE_LABEL[center.type]}</span>
              <span className="vt-graph-centerlabel">{center.label}</span>
              {center.type === "facility" && <span className="vt-filings-sub">{facilitySub(center.attrs)}</span>}
              {center.type === "vessel" && <span className="vt-filings-sub">MMSI {center.attrs?.mmsi}</span>}
              {center.type === "person" && <span className="vt-filings-sub">CIK {center.attrs?.cik}</span>}
              {center.type === "company" && center.attrs?.parent && (
                <span className="vt-filings-sub">Owned by {center.attrs.parent}</span>
              )}
              {center.type === "institution" && (
                <span className="vt-filings-sub">
                  {center.attrs?.gem_entity_type}
                  {center.attrs?.headquarters_country ? ` · ${center.attrs.headquarters_country}` : ""}
                  {" · does not report to the SEC"}
                </span>
              )}
            </div>
            <div className="vt-filings-sub">
              {(result.nodes || []).length.toLocaleString()} names and {(result.edges || []).length.toLocaleString()} connections
              within {hops} step{hops > 1 ? "s" : ""}. The list shows the direct connections. Choose one to open it.
            </div>
            {direct.length === 0 && (
              <div className="vt-filings-state">We have no direct connections for this name yet.</div>
            )}
            {direct.length > 0 && (
              <div className="vt-graph-connections">
                {direct.map(({ edge, other, otherId, isFwd }, i) => {
                  const Icon = TYPE_ICON[other.type];
                  const rel = REL_LABEL[edge.type];
                  return (
                    <button key={`${otherId}-${i}`} type="button" className="vt-graph-conn-row"
                            onClick={() => jumpTo(otherId, other.label)}>
                      <Icon size={14} />
                      <span className="vt-graph-conn-main">
                        <span className="vt-graph-conn-label">{other.label}</span>
                        <span className="vt-graph-conn-rel">{isFwd ? rel.fwd : rel.rev}</span>
                      </span>
                      <span className="vt-graph-conn-meta">
                        <span className="vt-graph-conf" style={{ color: CONF_COLOR[edge.confidence] }}>{edge.confidence}</span>
                        {edge.attrs?.filing_count != null && <span>{edge.attrs.filing_count} filings</span>}
                        {edge.attrs?.visit_count != null && <span>{edge.attrs.visit_count} visits</span>}
                        {edge.attrs?.share_pct != null && <span>{edge.attrs.share_pct}% owned</span>}
                        {Array.isArray(edge.attrs?.roles) && edge.attrs.roles.length > 0 && (
                          <span>{edge.attrs.roles.join(", ")}</span>
                        )}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}
        <div className="vt-filings-sub vt-graph-caveat">
          The coloured word on each connection says how sure we are of it. Insiders come from SEC Form 4 filings of the last
          30 days. Who runs a plant comes from our own table, checked against company filings; where we could not tell, there
          is no connection. Ship visits come from position signals our receivers heard, so the real number is higher.
          Ownership comes from the Global Energy Monitor Global Energy Ownership Tracker (CC BY 4.0), where at least one side
          reports to the SEC. This shows recorded facts. It is not a forecast.
        </div>
      </div>
    </div>
  );
}
