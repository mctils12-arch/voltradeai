// Signals (#/data/validated-signals): the patterns that held up on past data,
// from the server's catalog (server/signalProducts.ts), which lists a signal
// only once its test record says so. The words are in lib/signalProductWords.ts
// and lib/signalLadderWords.ts (tested). The page says first that none of them
// is a trading rule. Every card carries the age of its reading, its test record
// and its terms of use.
import { CopyLink } from "@/components/CopyLink";
import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, RefreshCw, Sparkles, ShieldCheck, Copy, Check } from "lucide-react";
import { relativeAge, licensePosture, curlFor } from "@/lib/signalProducts";
import { FeedBody, useFeed } from "@/lib/feed";
import { HOW_TO_READ, productWords, readingWords } from "@/lib/signalProductWords";
import { STAGES, entryWords, lastUpdated } from "@/lib/signalLadderWords";
import { dayWords } from "@/lib/dayWords";

interface LiveReading { state: "live" | "warming_up" | "unavailable" | "unwired"; generated_at: string | null; headline: string }
interface ProductRow {
  root_id: string; product: string; measures: string; validated_channel: string; cadence: string;
  data_route: string; v1_path: string; detail_route: string;
  name: string; category: string; status: string; current_gate: number; last_update_date: string; source_ref: string;
  tradeable: false;
  license: { resell: string; attribution: string; note: string };
  live: LiveReading;
}
interface InValidationRow { id: string; name: string; status: string; current_gate: number; last_update_date: string; note: string }
interface Payload {
  generated_at: string;
  products: ProductRow[];
  unwired: string[];
  in_validation: InValidationRow[];
}

const STATE_LABEL: Record<LiveReading["state"], string> = {
  live: "read", warming_up: "not ready", unavailable: "not available", unwired: "not connected",
};

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  const onCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(text);
      setDone(true);
      window.setTimeout(() => setDone(false), 1400);
    } catch {
      // Clipboard can be denied in insecure contexts / iframes — the endpoint
      // is already selectable text beside the button, so nothing else to do.
      setDone(false);
    }
  }, [text]);
  return (
    <button type="button" className="vt-sigprod-copy" aria-label="Copy endpoint" onClick={() => void onCopy()}>
      {done ? <Check size={13} /> : <Copy size={13} />}
    </button>
  );
}

function ProductCard({ p, now, origin }: { p: ProductRow; now: number; origin: string }) {
  const posture = licensePosture(p.license.resell);
  const words = productWords(p);
  const curl = curlFor(origin, p.v1_path);
  return (
    <article className="vt-sigprod-card" data-vt-sigprod={p.root_id}>
      <div className="vt-sigprod-card-top">
        <div style={{ minWidth: 0 }}>
          <div className="vt-sigprod-name">{words.product}</div>
        </div>
        <span className="vt-ladder-badge vt-ladder-badge-pass">pattern found</span>
      </div>

      <div className="vt-sigprod-live" title={p.live.generated_at ?? undefined}>
        <span className={`vt-sigprod-dot vt-sigprod-dot-${p.live.state}`} aria-hidden="true" />
        <span>{readingWords(p.live.state, p.live.headline)}</span>
        <span className="vt-sigprod-age">{STATE_LABEL[p.live.state]}{p.live.generated_at ? ` ${relativeAge(p.live.generated_at, now)}` : ""}</span>
      </div>

      <div>
        <div className="vt-sigprod-label">What it measures</div>
        <div className="vt-sigprod-text">{words.measures}</div>
      </div>
      <div>
        <div className="vt-sigprod-label">What the test showed, and no more than that</div>
        <div className="vt-sigprod-text">{words.found}</div>
      </div>

      <div className="vt-sigprod-chips">
        <span className={`vt-sigprod-chip vt-sigprod-chip-${posture.cls}`} title={posture.blurb}>{posture.label}</span>
        <span className="vt-sigprod-chip">{p.license.attribution || "credit line missing"}</span>
        <span className="vt-sigprod-chip">not a trading signal · no trading rule passed</span>
      </div>

      <div>
        <div className="vt-sigprod-label">Get it by API, with your key</div>
        <div className="vt-sigprod-endpoint">
          <code>{curl}</code>
          <CopyButton text={curl} />
        </div>
      </div>

      <div className="vt-sigprod-actions">
        <a className="vt-sigprod-btn" href={p.detail_route}>Open the signal →</a>
        <a className="vt-sigprod-btn vt-sigprod-btn-quiet" href={p.data_route} target="_blank" rel="noreferrer">Sample of the data</a>
        <a className="vt-sigprod-btn vt-sigprod-btn-quiet" href="#/data/signals">Test record</a>
        <a className="vt-sigprod-btn vt-sigprod-btn-quiet" href="/developers">API docs</a>
      </div>

      <div className="vt-ladder-row-foot">
        <span>{words.refresh}</span>
        <span>·</span>
        <span>test record updated {dayWords(p.last_update_date)}</span>
      </div>
    </article>
  );
}

export default function ValidatedSignalsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<Payload>("/api/data/signal-products");
  const data = feed.data;
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => { setNow(Date.now()); }, [data]);

  const origin = typeof window !== "undefined" ? window.location.origin : "https://voltradeai.com";
  const recordDate = data ? lastUpdated([...(data.products ?? []), ...(data.in_validation ?? [])]) : null;
  const count = data?.products?.length ?? 0;

  return (
    <div className="vt-filings-page" role="region" aria-label="Validated signal products">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Sparkles size={16} />
        <div>
          <h1 className="vt-filings-title">Signals</h1>
          <div className="vt-filings-sub">
            {data ? `${count} pattern${count === 1 ? "" : "s"} that held up on past data. None of them is a trading rule.`
              : "Patterns that held up when we tested them on past data."}
          </div>
        </div>
        <CopyLink />
        <button className="vt-icon-btn" aria-label="Refresh catalog" onClick={feed.retry}
                style={{ marginLeft: "auto" }} disabled={feed.loading}>
          <RefreshCw size={15} className={feed.loading ? "vt-spin" : undefined} />
        </button>
      </div>

      <div className="vt-streams-body om-sb">
        <FeedBody feed={feed}>
        {feed.error && <div className="vt-filings-sub">The last update didn't load. This is the one before it.</div>}
        {data && !Array.isArray(data.products) && (
          <div className="vt-filings-state" role="alert">
            The server's answer was not complete.{" "}
            <button type="button" className="vt-feed-retry" onClick={feed.retry}>Try again</button>
          </div>
        )}
        {data && Array.isArray(data.products) && (
          <>
            <div className="vt-sigprod-banner" role="note">
              <ShieldCheck size={16} />
              <div><b>How to read this page.</b> {HOW_TO_READ}</div>
            </div>

            {data.unwired.length > 0 && (
              <div className="vt-gridstress-banner" role="alert">
                <ShieldCheck size={16} />
                <div>
                  <b>{data.unwired.length} more passed the pattern test but {data.unwired.length === 1 ? "has" : "have"} no page here yet:</b>{" "}
                  {data.unwired.map((id) => entryWords({ id, name: id.replace(/_/g, " "), status: "gate2_pass" }).name).join(", ")}.
                </div>
              </div>
            )}

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>Signals</h2>
                <span className="vt-quality-section-sub">newest reading, terms of use, and how to get the data</span>
              </div>
              {count === 0 ? (
                <div className="vt-filings-state">No pattern has held up yet. The test record shows what we are testing.</div>
              ) : (
                <div className="vt-sigprod-grid">
                  {data.products.map((p) => <ProductCard key={p.root_id} p={p} now={now} origin={origin} />)}
                </div>
              )}
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>Being tested</h2>
                <span className="vt-quality-section-sub">{data.in_validation.length} with no result yet, so not signals</span>
              </div>
              {data.in_validation.length === 0 ? (
                <div className="vt-filings-state">Nothing is being tested right now.</div>
              ) : (
                <div className="vt-ladder-list">
                  {data.in_validation.map((r) => (
                    <div key={r.id} className="vt-ladder-row" data-vt-sigprod-pending={r.id}>
                      <div className="vt-ladder-row-top">
                        <span className="vt-ladder-row-name">{entryWords(r).name}</span>
                        <span className="vt-ladder-badge vt-ladder-badge-pending">test pending</span>
                      </div>
                      <div className="vt-ladder-row-note">{entryWords(r).result}</div>
                      <div className="vt-ladder-row-foot">
                        <span>updated {dayWords(r.last_update_date)}</span>
                        <span>·</span>
                        <a href="#/data/signals" className="vt-graph-example">full test record →</a>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="vt-quality-section">
              <div className="vt-quality-section-head">
                <h2>The stages of a test</h2>
                <span className="vt-quality-section-sub">a signal on this page has passed stage 2</span>
              </div>
              <div className="vt-sigprod-gates">
                {STAGES.filter((g) => g.gate > 0).map((g) => (
                  <div key={g.gate} className="vt-sigprod-gate">
                    <span className={`vt-sigprod-gate-num${g.gate <= 2 ? " vt-sigprod-gate-num-on" : ""}`}>{g.gate}</span>
                    <span><b>{g.name}.</b> {g.means}</span>
                  </div>
                ))}
              </div>
            </section>

            <div className="vt-filings-sub" style={{ padding: "4px 0 8px" }}>
              {recordDate ? `The newest test result on this page is from ${dayWords(recordDate)}. ` : ""}Each reading shows its own age. The{" "}
              <a href="#/data/signals">full test record</a> also lists everything that failed.
            </div>
          </>
        )}
        </FeedBody>
      </div>
    </div>
  );
}
