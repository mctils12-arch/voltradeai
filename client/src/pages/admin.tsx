import { useCallback, useEffect, useState } from "react";
import { Link } from "wouter";
import { apiRequest } from "@/lib/queryClient";
import { Button, Facts, Group, Notice } from "@/components/house";
import "../house.account.css";
import { dayWords } from "@/lib/dayWords";

/**
 * /admin — owner-only "Signups & visits" (human-directed 2026-10-13).
 * Reads GET /api/admin/site-report (server/siteReport.ts), which sits
 * behind auth.ts requireOwner: account + waitlist emails exist ONLY on
 * this page. One request decides the state — 401 signed out, 403 not the
 * owner, 200 the report — so the page never needs a second auth call.
 */

interface AccountEntry {
  email: string;
  joinedAt: string;
  role: string;
  tier: string;
  subscriptionStatus: string | null;
  isOwner: boolean;
  activeApiKeys: number;
  apiKeyLastUsedAt: number | null;
  signedInLast24h: boolean;
}
interface WaitlistEntry { at: number; email: string; source: string }
interface VisitDay { day: string; views: number; uniques: number; browserViews: number; browserUniques: number; capped: boolean }
interface SiteReport {
  generatedAt: string;
  accounts: AccountEntry[];
  waitlist: WaitlistEntry[];
  visits: {
    /** "history": the persisted daily ledger; "memory": since the last restart. */
    source: "history" | "memory";
    since: string;
    totalPageViews: number;
    uniquesToday: number;
    uniquesByDay: Record<string, number>;
    topPages: Array<{ route: string; count: number }>;
    days?: VisitDay[];
    browserUniquesToday?: number;
  };
  notes: string[];
}

type LoadState =
  | { kind: "loading" }
  | { kind: "signed-out" }
  | { kind: "not-owner" }
  | { kind: "error" }
  | { kind: "ready"; report: SiteReport };

/** apiRequest() throws `"<status>: <body>"`; the status picks the state. */
function statusOf(err: unknown): number {
  const m = /^(\d{3}):/.exec(err instanceof Error ? err.message : "");
  return m ? Number(m[1]) : 0;
}

function fmtDate(v: string | number | null, opts?: Intl.DateTimeFormatOptions): string {
  if (v === null || v === "") return "Unknown";
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? String(v) : d.toLocaleString(undefined, opts);
}
/** Full timestamp — headers and hover titles. */
const fmtWhen = (v: string | number | null) => fmtDate(v);
/** Table cells: "Aug 2, 2026" — the exact time is on hover. */
const fmtDay = (v: string | number | null) => fmtDate(v, { month: "short", day: "numeric", year: "numeric" });
/** Compact moment: "Oct 13, 3:40 AM". */
const fmtShort = (v: string | number | null) => fmtDate(v, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

export default function AdminPage() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [refreshing, setRefreshing] = useState(false);

  const load = useCallback(() => {
    setRefreshing(true);
    apiRequest("GET", "/api/admin/site-report")
      .then((r) => r.json())
      .then((report: SiteReport) => setState({ kind: "ready", report }))
      .catch((err) => {
        const s = statusOf(err);
        setState(s === 401 ? { kind: "signed-out" } : s === 403 ? { kind: "not-owner" } : { kind: "error" });
      })
      .finally(() => setRefreshing(false));
  }, []);

  useEffect(() => { load(); }, [load]);

  if (state.kind === "loading") {
    return (
      <div className="vt-dev-page vt-h-acct">
        <Notice>Loading the signup report…</Notice>
      </div>
    );
  }

  if (state.kind !== "ready") {
    const copy = {
      "signed-out": "Log in with the owner account to see who has signed up and how many people visit.",
      "not-owner": "This page is only available to the site owner.",
      error: "Couldn't load the report because the server didn't answer. Try again in a moment.",
    }[state.kind];
    return (
      <div className="vt-dev-page vt-h-acct">
        <header className="vt-h-acct-head">
          <h1>Signups and visits</h1>
          <p>{copy}</p>
          {state.kind === "signed-out" && <Link href="/login?next=/admin" className="vt-h-btn" data-kind="primary">Log in</Link>}
          {state.kind === "error" && <Button onClick={load} disabled={refreshing}>{refreshing ? "Retrying…" : "Retry"}</Button>}
        </header>
      </div>
    );
  }

  const { report } = state;
  const signups = report.accounts.filter((a) => !a.isOwner);
  const days = Object.keys(report.visits.uniquesByDay).sort();
  const maxDay = Math.max(1, ...days.map((d) => report.visits.uniquesByDay[d]));
  const since = fmtShort(report.visits.since);
  const history = report.visits.source === "history";

  return (
    <div className="vt-dev-page vt-h-acct vt-h-acct-wide">
      <header className="vt-h-acct-head">
        <h1>Signups and visits</h1>
        <p>Who has created an account or joined the API waitlist, and how many people are loading the site. Only you can see this page.</p>
        <div className="vt-h-acct-meta">
          <span>Generated {fmtWhen(report.generatedAt)}</span>
          <Button onClick={load} disabled={refreshing}>{refreshing ? "Refreshing…" : "Refresh"}</Button>
        </div>
      </header>

      <div className="vt-h-acct-stats">
        <Facts items={[
          { label: "Accounts", value: signups.length.toLocaleString(), sub: "Not counting yours" },
          { label: "API waitlist", value: report.waitlist.length.toLocaleString(), sub: "From /developers" },
          {
            label: "Visitors today", value: report.visits.uniquesToday.toLocaleString(),
            sub: report.visits.browserUniquesToday !== undefined
              ? `${report.visits.browserUniquesToday.toLocaleString()} in browsers`
              : "Unique, crawlers included",
          },
          { label: "Page loads", value: report.visits.totalPageViews.toLocaleString(), sub: `Since ${since}` },
        ]} />
      </div>

      <section className="vt-h-acct-sec">
        <header><h2>Accounts</h2><span>{signups.length} signed up</span></header>
        {signups.length === 0 && (
          <Notice>No one else has created an account yet. The only account is yours.</Notice>
        )}
        <div className="vt-h-scroll">
          <table className="vt-h-table vt-h-acct-table vt-h-stack">
            <thead>
              <tr><th>Email</th><th>Joined</th><th>Plan</th><th>API keys</th><th>Signed in (24h)</th></tr>
            </thead>
            <tbody>
              {report.accounts.map((a) => (
                <tr key={a.email}>
                  <td>{a.email}{a.isOwner && <span className="vt-h-quiet"> (you)</span>}</td>
                  <td data-l="Joined" title={fmtWhen(a.joinedAt)}>{fmtDay(a.joinedAt)}</td>
                  <td data-l="Plan">{a.isOwner ? "owner" : a.subscriptionStatus ? `${a.tier}, ${a.subscriptionStatus}` : a.tier}</td>
                  <td data-l="API keys" title={a.apiKeyLastUsedAt ? `Last used ${fmtWhen(a.apiKeyLastUsedAt)}` : undefined}>
                    {a.activeApiKeys > 0
                      ? `${a.activeApiKeys} active${a.apiKeyLastUsedAt ? `, used ${fmtDay(a.apiKeyLastUsedAt)}` : ""}`
                      : <span className="vt-h-quiet">None active</span>}
                  </td>
                  <td data-l="Signed in (24h)">{a.signedInLast24h ? "Yes" : <span className="vt-h-quiet">No</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="vt-h-acct-sec">
        <header><h2>API waitlist</h2><span>{report.waitlist.length} joined</span></header>
        {report.waitlist.length === 0 ? (
          <Notice>No one has joined the /developers waitlist yet.</Notice>
        ) : (
          <div className="vt-h-scroll">
            <table className="vt-h-table vt-h-acct-table">
              <thead><tr><th>Email</th><th>Joined</th><th>Form</th></tr></thead>
              <tbody>
                {report.waitlist.map((w) => (
                  <tr key={`${w.email}-${w.at}`}><td>{w.email}</td><td title={fmtWhen(w.at)}>{fmtDay(w.at)}</td><td>{w.source}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="vt-h-acct-sec">
        <header><h2>Visits</h2></header>
        <div className="vt-h-acct-text">
          <p>
            {history
              ? <>Recorded daily since {since}; nothing earlier exists. </>
              : <>Counted since {since}. This counter resets whenever the site redeploys. </>}
            Visitors are anonymous (IP addresses are hashed before counting) and only full page loads
            count, not clicks inside the app.{" "}
            {history
              ? "“In browsers” leaves out declared bots, headless browsers and scripts, so it is the closest measure of people."
              : "Crawlers are included."}
          </p>
        </div>
        {report.visits.totalPageViews === 0 ? (
          <Notice>No page loads counted yet in this window.</Notice>
        ) : (
          <>
            <Group title="Unique visitors by day">
              <div className="vt-h-acct-bars" role="img"
                aria-label={days.map((d) => `${d}: ${report.visits.uniquesByDay[d]}`).join(", ")}>
                <div>
                  {days.map((d) => (
                    <div key={d} className="vt-h-acct-bar" title={`${d}: ${report.visits.uniquesByDay[d].toLocaleString()} visitors`}>
                      <b>{report.visits.uniquesByDay[d].toLocaleString()}</b>
                      <i><u style={{ height: `${Math.max(2, (report.visits.uniquesByDay[d] / maxDay) * 100)}%` }} /></i>
                      <span>{dayWords(d)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </Group>
            {history && report.visits.days && (
              <Group title="By day">
                <div className="vt-h-scroll">
                  <table className="vt-h-table">
                    <thead><tr><th>Day</th><th>Visitors</th><th>In browsers</th><th>Page loads</th></tr></thead>
                    <tbody>
                      {[...report.visits.days].reverse().slice(0, 14).map((d) => (
                        <tr key={d.day}>
                          <td>{d.day}</td>
                          <td>{d.capped ? "≥ " : ""}{d.uniques.toLocaleString()}</td>
                          <td>{d.capped ? "≥ " : ""}{d.browserUniques.toLocaleString()}</td>
                          <td>{d.views.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Group>
            )}
            <Group title="Most-loaded pages" meta={history ? "Last 7 days" : undefined}>
              <div className="vt-h-scroll">
                <table className="vt-h-table vt-h-acct-table">
                  <thead><tr><th>Page</th><th data-n>Loads</th></tr></thead>
                  <tbody>
                    {report.visits.topPages.map((p) => (
                      <tr key={p.route}><td><code>{p.route}</code></td><td data-n>{p.count.toLocaleString()}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Group>
          </>
        )}
      </section>
    </div>
  );
}
