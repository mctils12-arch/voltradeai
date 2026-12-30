// FacilityEventsView — world-media unrest/strike event mentions geocoded near
// our tracked facilities (#/data/facility-events). server/gdeltEvents.ts +
// server/routes.ts shipped the API-only route with no client view — the LAST
// of the "shipped-data-no-UI" gaps named in the 2026-08-20 port-imports
// session's own NEXT note, and the one that was held back because it needs a
// CAMEO decode table before it can be surfaced honestly. That table, plus the
// three things this payload will misrepresent if rendered naively, live in
// client/src/lib/cameoEvents.ts with their evidence.
//
// RAW display (gate-0 observation). No predictive claim is made or implied:
// the unrest-burst -> own-sensor-confirmation hypothesis is filed and
// ladder-gated, and nothing here is a validated signal. These are MEDIA
// MENTIONS — an article existing is not an incident occurring.
//
// Not a spatial map layer: the rows carry GDELT's own city/ADM-approximate
// geocoding, which is precise-looking and wrong at facility scale (see the
// distance column), so plotting them as points beside our metre-accurate
// layers would assert a precision the feed does not have. It launches from the
// panel-top list like air-quality/drought instead. Reuses the generic
// .vt-filings-* table CSS — no new styles.
import { CopyLink } from "@/components/CopyLink";
import { useMemo, useSyncExternalStore } from "react";
import { ArrowLeft, ExternalLink, Megaphone } from "lucide-react";
import {
  goldsteinAudit, groupByArticle, typeSummary, decodeCode,
  type GdeltEventRow,
} from "@/lib/cameoEvents";
import { FeedBody, useFeed } from "@/lib/feed";
import { fmtKm, getUnits, subscribeUnits } from "@/lib/units";

interface FacilityEventsPayload {
  kind?: string;
  warming_up?: boolean;
  source?: string;
  attribution?: string;
  time?: number;
  count?: number;
  note?: string;
  events?: GdeltEventRow[];
}

const tone = (t: number | null) => (t == null ? "—" : `${t > 0 ? "+" : ""}${t.toFixed(1)}`);
const dayLabel = (d: string) =>
  /^\d{8}$/.test(d) ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}` : d || "—";

export default function FacilityEventsView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<FacilityEventsPayload>("/api/data/facility-events");
  const data = feed.data;
  // Live store, so the distance column follows the layers-panel unit toggle
  // without a reload (CLAUDE.md UNITS PREFERENCE).
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);

  const events = useMemo(() => data?.events ?? [], [data]);
  const incidents = useMemo(() => groupByArticle(events), [events]);
  const types = useMemo(() => typeSummary(events), [events]);
  const audit = useMemo(() => goldsteinAudit(events), [events]);
  const spread = useMemo(() => {
    const d = incidents.map((i) => i.nearestKm).filter((x): x is number => x != null);
    return d.length ? { min: Math.min(...d), max: Math.max(...d) } : null;
  }, [incidents]);
  const facilities = new Set(events.map((e) => e.site).filter(Boolean)).size;
  const km = (v: number | null) => (v == null ? "—" : fmtKm(v, 1, units));

  return (
    <div className="vt-filings-page" role="region" aria-label="Media events near tracked facilities">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Megaphone size={16} />
        <div>
          <h1 className="vt-filings-title">Media events near tracked facilities</h1>
          <div className="vt-filings-sub">
            News articles from the last 48 hours that mention protests, strikes or violence in the area around the sites we
            track.{" "}
            <a href="https://www.gdeltproject.org/" target="_blank" rel="noreferrer">
              Source: {data?.attribution ?? "The GDELT Project"} <ExternalLink size={11} />
            </a>
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed}>
      {data && (
        <div className="vt-shortvol-body">
          <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
            These are <strong>news mentions, not confirmed events</strong>. A computer reads each article and guesses who did
            what to whom and where. It can be wrong. A match means the article was placed somewhere near a site, not that
            anything happened there. Industrial accidents are not covered.
          </div>

          <div className="vt-filings-sub">
            <strong>{incidents.length.toLocaleString()}</strong> {incidents.length === 1 ? "article" : "articles"} near{" "}
            <strong>{facilities}</strong> {facilities === 1 ? "site" : "sites"}. One article often gives several event
            records (<strong>{events.length.toLocaleString()}</strong> in all), so neither number counts real events.
            This is not a forecast.
          </div>

          {(audit.mismatches.length > 0 || audit.unknownCodes.length > 0) && (
            <div className="vt-filings-sub">
              {audit.mismatches.length > 0 && (
                <>
                  {audit.mismatches.length === 1 ? "One event record carries" : `${audit.mismatches.length} event records carry`} a
                  different conflict score than GDELT's own table lists for that type.{" "}
                </>
              )}
              {audit.unknownCodes.length > 0 && (
                <>We have no name yet for event {audit.unknownCodes.length === 1 ? "type" : "types"} {audit.unknownCodes.join(", ")}, so only the number is shown.</>
              )}
            </div>
          )}

          {incidents.length > 0 && (
            <div className="vt-filings-sub">
              Each distance runs from the place GDELT gave the article to the site. GDELT places articles by city or region,
              and we accept matches up to about {fmtKm(70, 0, units)} away, so "near" can mean the same metro area.
              {spread && (
                <> Right now the distances run from {km(spread.min)} to {km(spread.max)}.</>
              )}
            </div>
          )}

          {incidents.length > 0 ? (
            // .vt-filings-tablewrap is `flex: 1` because every page before this
            // one had exactly ONE table in the flex-column body. With two, the
            // shared space is split and each table scrolls inside its own
            // squeezed box — the first render of this page showed 2 of its 4
            // incidents with no indication the rest existed. Both wraps size to
            // content instead and the page body does the scrolling.
            <div className="vt-filings-tablewrap" style={{ flex: "0 0 auto" }}>
              <table className="vt-filings-table">
                <thead>
                  <tr>
                    {/* Day rides with the article and distance with the
                        facility it measures: eight columns wrapped every
                        numeric cell onto two lines at 768px. */}
                    {/* The shared phone stylesheet suppresses the stacked-card
                        label on the LAST cell, so the last column has to be one
                        that reads without one — a bare signed "-4.6" under no
                        label is not a tone, it is a mystery. Event types goes
                        last for that reason, not for its width. */}
                    <th>Article</th>
                    <th>Site and distance</th>
                    <th className="num">Event records</th>
                    <th className="num">Mentions</th>
                    <th className="num">Tone</th>
                    <th>Event types</th>
                  </tr>
                </thead>
                <tbody>
                  {incidents.map((i) => (
                    <tr key={i.key}>
                      <td data-l="Article">
                        <div>
                        {i.url ? (
                          // Padded to a 44px tap target: these are the only
                          // per-row controls on the page and they are the
                          // whole point of it on a phone.
                          <a href={i.url} target="_blank" rel="noreferrer" style={{ display: "inline-block", padding: "7px 0" }}>
                            {i.host ?? "source"} <ExternalLink size={11} />
                          </a>
                        ) : (
                          <span>No link given</span>
                        )}
                        <span className="vt-filings-role">{dayLabel(i.day)}</span>
                        </div>
                      </td>
                      {/* Multi-value cells wrap their lines in ONE element: at
                          <=639px the td itself becomes a flex row, so bare
                          sibling divs would be laid out side by side instead
                          of stacked. */}
                      <td data-l="Site">
                        <div>
                          {i.sites.map((s) => (
                            <div key={s.id}>
                              {s.name} <span className="vt-filings-role" style={{ display: "inline" }}>{km(s.distanceKm)}</span>
                            </div>
                          ))}
                        </div>
                      </td>
                      <td data-l="Event records" className="num">{i.rows}</td>
                      <td data-l="Mentions" className="num" title="The most mentions GDELT counted for one of this article's event records">
                        {i.maxMentions ?? "—"}
                      </td>
                      {/* nowrap: a signed one-decimal number in a narrow mono
                          column otherwise breaks after the point ("-7." / "5"). */}
                      <td data-l="Tone" className="num" style={{ whiteSpace: "nowrap" }} title="How negative or positive the wording is, from −100 to +100">
                        {tone(i.tone)}
                      </td>
                      <td data-l="Event types">
                        <div>
                          {i.codes.map((c) => {
                            const d = decodeCode(c);
                            return (
                              <div key={c} title={d.rootLabel ?? undefined}>
                                {d.label ?? `Type ${c}`}
                              </div>
                            );
                          })}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="vt-filings-state">
              No article in the last 48 hours matched. We only look for a few kinds of event close to our sites, so quiet
              spells are normal.
            </div>
          )}

          {types.length > 0 && (
            <>
              <div className="vt-filings-sub" style={{ marginTop: 14 }}>
                <strong>Event types on this page.</strong> The conflict score (the Goldstein scale) runs from −10, most
                hostile, to +10, most cooperative. It is the same for every event of a type and says nothing about how
                serious one event was.
              </div>
              <div className="vt-filings-tablewrap" style={{ flex: "0 0 auto" }}>
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      {/* Same last-cell rule as the table above: the phone
                          stylesheet drops the final label, so the self-
                          describing text column goes last. */}
                      <th className="num">Code</th>
                      <th>Group</th>
                      <th className="num">Conflict score</th>
                      <th className="num">Event records</th>
                      <th>Event type</th>
                    </tr>
                  </thead>
                  <tbody>
                    {types.map((t) => (
                      <tr key={t.code}>
                        <td data-l="Code" className="num">{t.code}</td>
                        <td data-l="Group">{t.rootLabel ?? "—"}</td>
                        <td data-l="Conflict score" className="num">{t.goldstein ?? "—"}</td>
                        <td data-l="Event records" className="num">{t.count}</td>
                        <td data-l="Event type">{t.label ?? "No name yet"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          <div className="vt-filings-sub" style={{ marginTop: 12 }}>
            GDELT adds new articles every 15 minutes, and this page shows the last 48 hours. GDELT is free for unlimited use
            including commercial, with attribution to The GDELT Project.
          </div>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
