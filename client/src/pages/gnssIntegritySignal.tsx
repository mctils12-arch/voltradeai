// GPS interference over the Baltic (#/data/gnss-integrity): how often aircraft
// there report lost GPS accuracy against aircraft near New York and Paris
// (server/gnssIntegritySignal.ts). A pattern that held up in tests, not a
// trading signal, and the page gives its limits as plainly as its result.
import { CopyLink } from "@/components/CopyLink";
import { ArrowLeft, Radio } from "lucide-react";
import { FeedBody, useFeed } from "@/lib/feed";
import { gnssResultLine, gnssSinceAugustLine } from "@/lib/pageFigures";
import { relativeAge } from "@/lib/signalProducts";
import { dayWords } from "@/lib/dayWords";

interface BandRow {
  band: string;
  candidate_k: number;
  candidate_n: number;
  control_rate: number;
  expected_under_null: number;
  p_value: number;
  elevated: boolean;
  expected_to_elevate: boolean;
}

interface SignalPayload {
  kind: "signal";
  warming_up?: boolean;
  root_id?: string;
  generated_at?: string;
  verdict?: "PASS" | "FAIL" | "INCONCLUSIVE";
  bands?: BandRow[];
  region?: {
    candidate_label: string; candidate_bbox: number[];
    control_label: string; control_bbox: number[];
  };
  freshness?: {
    writer_live_since: string;
    candidate: { days_read: string[]; days_missing: string[]; rows_scanned: number; truncated: boolean };
    control: { days_read: string[]; days_missing: string[]; rows_scanned: number; truncated: boolean };
  };
}

const BAND_LABEL: Record<string, string> = {
  cruise: "Cruising (above 25,000 ft)", mid: "Middle (10,000 to 25,000 ft)", low: "Low (below 10,000 ft)", ground: "On the ground",
};

function pct(n: number): string {
  return `${(n * 100).toFixed(n < 0.01 ? 3 : 2)}%`;
}
function pval(p: number): string {
  return p < 1e-6 ? "<0.000001" : p.toFixed(6);
}

export default function GnssIntegritySignalView({ onBack }: { onBack: () => void }) {
  const feed = useFeed<SignalPayload>("/api/data/gnss-integrity-signal");
  const data = feed.data;

  const bands = data?.bands ?? [];

  return (
    <div className="vt-filings-page" role="region" aria-label="GPS/GNSS integrity anomaly signal">
      <div className="vt-filings-head">
        <button className="vt-icon-btn" aria-label="Back to map" onClick={onBack}><ArrowLeft size={17} /></button>
        <Radio size={16} />
        <div>
          <h1 className="vt-filings-title">GPS interference over the Baltic Sea</h1>
          <div className="vt-filings-sub">
            Aircraft that lost GPS accuracy near Gdańsk and Gotland, from the signals they send.
          </div>
        </div>
        <CopyLink />
      </div>

      <FeedBody feed={feed} warming="The server is reading its aircraft record. This can take a few minutes.">
      {data && (
        <div className="vt-streams-body om-sb">
          <section className="vt-quality-section">
            <div className="vt-quality-section-head">
              <h2>Result</h2>
              <span className="vt-quality-section-sub">
                {data.region?.candidate_label ?? "Baltic corridor"} compared with New York and Paris
              </span>
            </div>
            <div className="vt-ladder-row">
              <div className="vt-ladder-row-top">
                <span className="vt-ladder-row-name">Aircraft reporting that their GPS position can't be trusted</span>
                <span className={`vt-ladder-badge vt-ladder-badge-${data.verdict === "PASS" ? "pass" : data.verdict === "FAIL" ? "fail" : "pending"}`}>
                  {data.verdict === "PASS" ? "pattern found" : data.verdict === "FAIL" ? "pattern not found" : bands.length > 0 ? "not clear" : "too few flights to say"}
                </span>
              </div>
              <div className="vt-ladder-row-note">
                A jammer on the ground reaches aircraft high up but not those near the ground, so we expected higher rates at
                cruising and middle heights only. {bands.length > 0 ? gnssResultLine(bands) : "There are not enough flights yet to tell."}
              </div>
            </div>
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head">
              <h2>By height</h2>
              <span className="vt-quality-section-sub">higher counts as real only when chance would give it less than 1 time in 100</span>
            </div>
            {bands.length === 0 && (
              <div className="vt-filings-state">There are no flights in both areas for these days yet.</div>
            )}
            {bands.length > 0 && (
              <div className="vt-filings-tablewrap">
                <table className="vt-filings-table">
                  <thead>
                    <tr>
                      <th>Height</th>
                      <th className="num">Reports without GPS accuracy</th>
                      <th className="num">Share, Baltic</th>
                      <th className="num">Share, New York and Paris</th>
                      <th className="num">Odds of chance (p)</th>
                      <th>Higher?</th>
                    </tr>
                  </thead>
                  <tbody>
                    {bands.map((b) => (
                      <tr key={b.band}>
                        <td data-l="Height">{BAND_LABEL[b.band] || b.band}</td>
                        <td data-l="Reports without GPS accuracy" className="num">{b.candidate_k.toLocaleString()} of {b.candidate_n.toLocaleString()}</td>
                        <td data-l="Share, Baltic" className="num">{pct(b.candidate_n ? b.candidate_k / b.candidate_n : 0)}</td>
                        <td data-l="Share, New York and Paris" className="num">{pct(b.control_rate)}</td>
                        <td data-l="Odds of chance (p)" className="num">{pval(b.p_value)}</td>
                        <td data-l="Higher?">
                          <span className={`vt-ladder-badge vt-ladder-badge-${b.elevated ? "pass" : "raw"}`}>
                            {b.elevated ? "higher" : "not higher"}
                          </span>
                          {b.expected_to_elevate && <span className="vt-filings-sub" style={{ marginLeft: 6 }}>(expected to be higher)</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head"><h2>What it is based on</h2></div>
            <div className="vt-filings-sub">
              {data.freshness?.candidate.days_read.length ?? 0} day{data.freshness?.candidate.days_read.length === 1 ? "" : "s"} of flights
              {data.freshness?.candidate.days_missing.length ? `, with ${data.freshness.candidate.days_missing.length} more missing` : ""}
              {" "}and {(data.freshness?.candidate.rows_scanned ?? 0).toLocaleString()} position reports read for the Baltic.
              {data.freshness?.writer_live_since ? ` We have recorded GPS accuracy since ${dayWords(data.freshness.writer_live_since.slice(0, 10))}.` : ""}
              {" "}Worked out {relativeAge(data.generated_at)}.
            </div>
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head"><h2>What to keep in mind</h2></div>
            <div className="vt-filings-sub">
              Only positions that aircraft send themselves are counted. Positions worked out by ground receivers are left out,
              because they say nothing about the aircraft's own GPS. A high rate at every height would point to bad data and
              would count as a failed test.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              A monitoring station of DTU Space on Bornholm, an island just west of this area, confirms that GPS interference
              was real and frequent there in 2026. It does not confirm it for each day shown here.
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              The record is young, and the rates move as more days come in. {gnssSinceAugustLine(bands)}
            </div>
            <div className="vt-filings-sub" style={{ color: "var(--accent-orange)" }}>
              This is not a trading signal. It is not a warning service either. Don't use it to plan a flight.
            </div>
          </section>

          <section className="vt-quality-section">
            <div className="vt-quality-section-head"><h2>Sources</h2></div>
            <div className="vt-filings-sub">
              Aircraft positions come from adsb.lol (ODbL 1.0), with adsb.fi and airplanes.live as backups for
              non-commercial use.
            </div>
            <div className="vt-filings-sub">
              The monitoring station on Bornholm (Tein) is as reported by the Danish broadcaster DR on Aug 15, 2026. It is
              independent of our aircraft data.
            </div>
          </section>
        </div>
      )}
      </FeedBody>
    </div>
  );
}
