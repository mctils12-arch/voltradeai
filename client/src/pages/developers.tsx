import { useEffect, useState } from "react";
import { Link } from "wouter";
import { comingLine, endpointLine, hasFullNotes } from "@/lib/endpointWords";
import { Button, Explain, Group, Notice, Row } from "@/components/house";
import { stripPictographs } from "@/lib/tradeWords";
import "../house.account.css";

/**
 * /developers — the API-product developer page (throughput/API directive
 * 2026-07-04; PLATFORM INTEGRATION P2 premium pass 2026-07-11). Honest docs
 * over the live /api/v1 surface: the endpoint reference and every "try it"
 * sample render straight off /api/v1/meta and the live cache each endpoint
 * actually serves — the page can't drift from reality because it never
 * hardcodes a response. Waitlist capture (email only) and the API pricing
 * draft stay clearly marked NOT FOR SALE YET.
 *
 * MONETIZATION TRIPWIRE: nothing here bills, prices, or gates payment —
 * tiers render as a live preview of /api/v1/meta's own limits for human
 * review; anyone logged in makes free "dev" keys on /apikeys
 * (server/apiKeyAccounts.ts), the higher tiers are set by hand
 * (API_PRODUCT_KEYS). DESIGN.md applies: theme tokens, three
 * widths, designed empty/error states, no bare spinners.
 */

// Types + shape guard live in lib/apiMetaGuard.ts (pure, unit-tested): the page
// renders straight off the live meta document, so everything it trusts about
// that document's shape is enforced in ONE validated gate instead of scattered
// optional-chaining.
import { ERROR_SAMPLE, WRAPPER_SAMPLE, curlLine, isNotReady, previewUrl, sampleText } from "@/lib/apiSamples";
import { parseApiMetaDoc, tierLimit, type ApiMetaDoc, type MetaEndpoint } from "@/lib/apiMetaGuard";

type RunState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; data: any }
  | { status: "error"; err: string };

const TIER_LABEL: Record<string, string> = { dev: "Developer", pro: "Pro", enterprise: "Enterprise" };
const TIER_PRICE: Record<string, string> = { dev: "Free", pro: "TBA", enterprise: "Contact" };

function freshnessLabel(iso: unknown): string {
  // built_at (the graph endpoint's own timestamp field) is an epoch-ms
  // number, not an ISO string like the other endpoints' generated_at —
  // accept both rather than showing a false "unknown" for a value we do have.
  const t = typeof iso === "string" ? Date.parse(iso) : typeof iso === "number" ? iso : NaN;
  if (!Number.isFinite(t)) return "freshness unknown";
  const ms = Date.now() - t;
  if (ms < 0) return "just now";
  const s = Math.floor(ms / 1000);
  if (s < 5) return "just now";
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

// The Everything Graph endpoint is the one live endpoint whose real value
// (a neighborhood around a SPECIFIC entity) can't be shown by a static
// preview fetch — every other endpoint's "Run live example" is meaningful
// with no input. Detected off the live meta doc's own params string rather
// than hardcoded to "/api/v1/graph" so a future query-param endpoint gets
// the same treatment automatically.
const ENTITY_PARAM_RE = /\bentity=/;
const hasEntityParam = (e: MetaEndpoint) => ENTITY_PARAM_RE.test(e.params);
const DEFAULT_ENTITY = "STLD"; // Steel Dynamics — hand-verified to resolve (facility + insider edges)
const DEFAULT_HOPS = "1";

interface GraphQuery { entity: string; hops: string }

function graphPreviewUrl(preview: string, q: GraphQuery): string {
  const entity = q.entity.trim() || DEFAULT_ENTITY;
  const hops = q.hops || DEFAULT_HOPS;
  return `${preview}?entity=${encodeURIComponent(entity)}&hops=${encodeURIComponent(hops)}`;
}

function curlFor(e: MetaEndpoint, query?: GraphQuery): string {
  let examplePath = hasEntityParam(e) ? e.path : e.example ?? e.path;
  if (hasEntityParam(e)) {
    const q = query ?? { entity: DEFAULT_ENTITY, hops: DEFAULT_HOPS };
    examplePath += `?entity=${encodeURIComponent(q.entity.trim() || DEFAULT_ENTITY)}&hops=${encodeURIComponent(q.hops || DEFAULT_HOPS)}`;
  }
  return curlLine(`https://voltradeai.com${examplePath}`, e.path !== "/api/v1/meta");
}

export default function DevelopersPage() {
  const [meta, setMeta] = useState<ApiMetaDoc | null>(null);
  const [metaErr, setMetaErr] = useState<string | null>(null);
  const [runs, setRuns] = useState<Record<string, RunState>>({});
  const [graphQueries, setGraphQueries] = useState<Record<string, GraphQuery>>({});
  const [copied, setCopied] = useState<string | null>(null);
  const [email, setEmail] = useState("");
  const [wlState, setWlState] = useState<"idle" | "sending" | "done" | "dup" | "error">("idle");

  useEffect(() => {
    // parseApiMetaDoc rejects non-2xx responses and wrong shapes (JSON error
    // bodies, version-skewed older meta) so they render the designed
    // "reference unavailable" state instead of crashing the page at the first
    // meta.limits access (the pre-v1.0.290 failure mode).
    fetch("/api/v1/meta")
      .then(async (r) => parseApiMetaDoc(r.ok, await r.json()))
      .then((doc) => {
        if (doc) setMeta(doc);
        else setMetaErr("The API reference is unavailable right now. It is tried again on your next visit.");
      })
      .catch(() => setMetaErr("The API reference is unavailable right now. It is tried again on your next visit."));
  }, []);

  const runEndpoint = async (e: MetaEndpoint) => {
    if (!e.preview) return;
    const url = hasEntityParam(e)
      ? graphPreviewUrl(e.preview, graphQueries[e.path] ?? { entity: DEFAULT_ENTITY, hops: DEFAULT_HOPS })
      : previewUrl(e);
    setRuns((r) => ({ ...r, [e.path]: { status: "loading" } }));
    try {
      const res = await fetch(url);
      const data = await res.json();
      if (!res.ok && !isNotReady(data)) throw new Error(String(res.status)); // an error body is not a sample
      setRuns((r) => ({ ...r, [e.path]: { status: "done", data } }));
    } catch {
      setRuns((r) => ({ ...r, [e.path]: { status: "error", err: "The request failed. The preview may still be warming up, or that entity isn't in the graph yet." } }));
    }
  };

  const copy = (text: string, id: string) => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(id);
      setTimeout(() => setCopied((c) => (c === id ? null : c)), 1600);
    }).catch(() => {});
  };

  const joinWaitlist = async (e: React.FormEvent) => {
    e.preventDefault();
    setWlState("sending");
    try {
      const r = await fetch("/api/waitlist", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ email, source: "developers" }),
      });
      const d = await r.json();
      if (!r.ok) setWlState("error");
      else setWlState(d.status === "duplicate" ? "dup" : "done");
    } catch {
      setWlState("error");
    }
  };

  return (
    <div className="vt-dev-page vt-h-acct">
      <header className="vt-h-acct-head">
        <h1>The physical-economy archive, as an API</h1>
        <p>
          VolTradeAI records aircraft, vessel, and train positions, port dwell,
          SEC filings, fire detections, and satellite readings, continuously,
          from day one. The archive nobody can back-buy is opening as a data
          API. <strong>Anyone with a free account can make a key</strong> on
          the <Link href="/apikeys">API keys page</Link>. The key works right away.
        </p>
        <p>
          We are not a basemap competitor: the atlas layers rest on the same
          open geospatial foundation as any Earth viewer, and we name every
          source. What a static atlas can&apos;t offer is what this API is
          for: live movement, entity fusion, tested signals, and
          programmatic access to all of it. Live vs. coming is stated per
          endpoint below; no claim is made to proprietary imagery.
        </p>
      </header>

      <section className="vt-h-acct-sec">
        <header><h2>Endpoint explorer</h2><span>Version 1, preview</span></header>
        {metaErr && <Notice tone="bad">{metaErr}</Notice>}
        {!meta && !metaErr && <Notice>Loading the live reference from /api/v1/meta…</Notice>}
        {meta && (
          <>
            <div className="vt-h-acct-text">
              <p>
                Send your key in the x-api-key header. This reference is open to
                everyone, and the data calls need a key.{meta.notes ? ` ${meta.notes.browsers}` : null}
              </p>
              <p>
                Two machine-readable specs are generated from this same live
                reference, never from a hand-maintained copy:{" "}
                <a href="/api/v1/openapi.json" target="_blank" rel="noreferrer">OpenAPI 3.0</a>{" "}
                (Postman/Insomnia import, client codegen, Swagger UI) and the{" "}
                <a href="/api/v1/agent-tools" target="_blank" rel="noreferrer">agent tool spec</a>{" "}
                in Anthropic&apos;s format (also{" "}
                <a href="/api/v1/agent-tools?format=openai" target="_blank" rel="noreferrer">for OpenAI</a> and{" "}
                <a href="/api/v1/agent-tools?format=mcp" target="_blank" rel="noreferrer">for MCP</a>).
              </p>
            </div>
            <Group title="What an answer looks like">
              <p className="vt-h-body">
                Every keyed address answers in the same wrapper, and what you asked for is inside data.
                The live examples below show that inside part, from the open copies this site uses.
                Those can carry a few extra fields, such as kind and source.
              </p>
              <pre className="vt-dev-code" style={{ margin: "10px 0" }}>{sampleText(WRAPPER_SAMPLE)}</pre>
            </Group>
            <div className="vt-h-acct-endpoints">
              {meta.endpoints.map((e) => {
                const run = runs[e.path] || { status: "idle" as const };
                const queryable = hasEntityParam(e);
                const query = graphQueries[e.path] ?? { entity: "", hops: DEFAULT_HOPS };
                const curl = curlFor(e, queryable ? { entity: query.entity || DEFAULT_ENTITY, hops: query.hops } : undefined);
                return (
                  <article className="vt-h-acct-endpoint" key={e.path}>
                    <h3><span>GET</span><code>{e.path}</code></h3>
                    <p>{endpointLine(e.path, e.desc)}</p>
                    {hasFullNotes(e.path, e.desc) && <Explain label="Full technical notes"><p>{stripPictographs(e.desc)}</p></Explain>}
                    {e.params !== "-" && <p className="vt-h-note">Parameters: <code>{e.params}</code></p>}
                    <div className="vt-h-acct-code">
                      <pre className="vt-dev-code">{curl}</pre>
                      <Button onClick={() => copy(curl, e.path)}>{copied === e.path ? "Copied" : "Copy"}</Button>
                    </div>
                    {e.preview ? (
                      <div className="vt-h-acct-run">
                        {queryable && (
                          <div className="vt-dev-query-row">
                            <label className="vt-h-field">
                              Entity: ticker, MMSI, CIK, or facility id
                              <input
                                type="text"
                                className="vt-h-input"
                                placeholder={`Try ${DEFAULT_ENTITY}`}
                                aria-label="Entity to query"
                                value={query.entity}
                                onChange={(ev) => setGraphQueries((qs) => ({ ...qs, [e.path]: { entity: ev.target.value, hops: query.hops } }))}
                              />
                            </label>
                            <label className="vt-h-field">
                              Hops
                              <select
                                className="vt-h-input"
                                aria-label="Hops"
                                value={query.hops}
                                onChange={(ev) => setGraphQueries((qs) => ({ ...qs, [e.path]: { entity: query.entity, hops: ev.target.value } }))}
                              >
                                {["0", "1", "2", "3"].map((h) => <option key={h} value={h}>{h} hop{h === "1" ? "" : "s"}</option>)}
                              </select>
                            </label>
                          </div>
                        )}
                        <div>
                          <Button disabled={run.status === "loading"} onClick={() => runEndpoint(e)}>
                            {run.status === "loading" ? "Running…" : run.status === "idle" ? "Run live example" : "Run again"}
                          </Button>
                          {run.status === "done" && !isNotReady(run.data) && <span>The part inside data, {freshnessLabel(run.data?.generated_at ?? run.data?.built_at ?? run.data?.time)}</span>}
                        </div>
                        {run.status === "done" && (isNotReady(run.data)
                          ? <Notice>Not ready yet. The server is still collecting this one. Try again in a minute.</Notice>
                          : <pre className="vt-dev-code vt-h-acct-sample">{sampleText(run.data)}</pre>)}
                        {run.status === "error" && <Notice tone="bad">{run.err}</Notice>}
                      </div>
                    ) : (
                      <p className="vt-h-note">
                        No static preview: this endpoint needs a real id from a live feed (e.g. an ICAO24 hex from
                        the Live Map&apos;s aircraft layer). The curl above shows the exact shape to call.
                      </p>
                    )}
                  </article>
                );
              })}
            </div>
            {meta.status_codes && (
              <Group title="When a call fails">
                <p className="vt-h-body">The answer carries one of these codes and a short reason:</p>
                <pre className="vt-dev-code" style={{ margin: "10px 0" }}>{sampleText(ERROR_SAMPLE)}</pre>
                <div className="vt-h-scroll">
                  <table className="vt-h-table vt-h-acct-table vt-h-acct-licenses" style={{ minWidth: 0 }}>
                    <thead><tr><th>Code</th><th>What it means</th></tr></thead>
                    <tbody>
                      {meta.status_codes.map((s) => <tr key={s.code}><td><code>{s.code}</code></td><td>{s.meaning}</td></tr>)}
                    </tbody>
                  </table>
                </div>
                {meta.notes && <p className="vt-h-note">{meta.notes.limits}</p>}
              </Group>
            )}
            <Group title="Coming, not live yet">
              <ul className="vt-h-list">
                {meta.coming_gated.map((g) => <li key={g}>{comingLine(g)}</li>)}
              </ul>
            </Group>
            <Group title="License marks travel with every response">
              <div className="vt-h-scroll">
                <table className="vt-h-table vt-h-acct-table vt-h-acct-licenses">
                  <thead><tr><th>Data family</th><th>License</th><th>Redistribution</th></tr></thead>
                  <tbody>
                    {Object.entries(meta.license_marks).map(([k, v]) => (
                      <tr key={k}>
                        <td><code>{k}</code></td>
                        <td>{v.license}</td>
                        <td>{v.resell === "ok" ? "Permitted with attribution" : v.resell === "share-alike" ? "ODbL share-alike terms" : "Conditional, ask us"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="vt-h-legal">{meta.disclaimer}</p>
            </Group>
          </>
        )}
      </section>

      <section className="vt-h-acct-sec">
        <header><h2>Pricing</h2><span data-tone="warn">Preview, not for sale yet</span></header>
        <div className="vt-h-acct-text">
          <p>
            Only the free Developer level can be used today, and API access is not
            sold on this site. The limits below are read live from the API&apos;s
            own settings.
          </p>
        </div>
        <div className="vt-h-acct-levels">
          {(["dev", "pro", "enterprise"] as const).map((tier) => {
            const lim = meta ? tierLimit(meta, tier) : null;
            return (
              <Group title={TIER_LABEL[tier]} key={tier}>
                <Row label="Price" value={TIER_PRICE[tier]} />
                {lim ? (
                  <>
                    <Row label="Requests a minute" value={lim.perMinute.toLocaleString()} />
                    <Row label="Requests in a rolling 24 hours" value={lim.perDay.toLocaleString()} />
                    <p className="vt-h-body">{tier === "enterprise" ? "Bulk archive access and custom analytics." : tier === "pro" ? "Every address on this page, higher limits and email support." : "Every address on this page. Attribution required."}</p>
                  </>
                ) : (
                  // meta absent OR this tier missing from the live document:
                  // honest gap, never invented numbers (the copy above promises
                  // these are read live from the API's own configuration).
                  <Notice>{meta ? "Limits unavailable for this tier." : metaErr ? "Limits unavailable right now." : "Loading live limits…"}</Notice>
                )}
              </Group>
            );
          })}
        </div>
      </section>

      <section className="vt-h-acct-sec" id="waitlist">
        <header><h2>Get a free key, or leave your email</h2></header>
        <div className="vt-h-acct-text">
          <p>
            Log in or create a free account, then{" "}
            <Link href="/apikeys">make your own key</Link>. It works right away,
            at the Developer limits shown above. If you would rather hear from us
            about the API, leave an email below. We collect nothing else here,
            and no payment details.
          </p>
        </div>
        {wlState === "done" ? (
          <p className="vt-h-acct-ok" role="status">Your email is on the list.</p>
        ) : wlState === "dup" ? (
          <p className="vt-h-acct-ok" role="status">Your email was already on the list.</p>
        ) : (
          <form className="vt-h-acct-form" onSubmit={joinWaitlist}>
            <label className="vt-h-field">
              Email
              <input
                type="email" required placeholder="you@company.com" value={email}
                className="vt-h-input" aria-label="Email for API waitlist"
                onChange={(e) => setEmail(e.target.value)}
              />
            </label>
            <Button type="submit" kind="primary" disabled={wlState === "sending"}>
              {wlState === "sending" ? "Joining…" : "Join waitlist"}
            </Button>
          </form>
        )}
        {wlState === "error" && <Notice tone="bad">Couldn't save that. Try again in a moment.</Notice>}
      </section>

      <footer className="vt-h-acct-foot">
        <Link href="/app#/data">Explore the live map</Link>
      </footer>
    </div>
  );
}
