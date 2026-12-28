import { useEffect, useState } from "react";
import { Link } from "wouter";
import { Button, Notice } from "@/components/house";
import MarketingPage from "./_MarketingPage";

const BEEHIIV_PUBLICATION_URL = "https://voltradeai.beehiiv.com";
const BEEHIIV_SUBSCRIBE_URL = `${BEEHIIV_PUBLICATION_URL}/subscribe`;

interface IssueMeta {
  slug: string;
  title: string;
  subtitle?: string;
  date: string;
  excerpt?: string;
  hero?: string;
}

export default function NewsletterPage() {
  const [issues, setIssues] = useState<IssueMeta[] | null>(null);
  const [archiveError, setArchiveError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/newsletter/issues")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => setIssues(data.issues || []))
      .catch((err) => {
        console.warn("[Newsletter] archive fetch failed:", err);
        setArchiveError("Archive temporarily unavailable.");
        setIssues([]);
      });
  }, []);

  function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget as HTMLFormElement;
    const email = (form.elements.namedItem("email") as HTMLInputElement).value.trim();
    if (!email) return;
    window.location.href = `${BEEHIIV_SUBSCRIBE_URL}?email=${encodeURIComponent(email)}`;
  }

  return (
    <MarketingPage
      title="The VolTradeAI Newsletter"
      subtitle="Information, not advice. What's actually moving the market, with the math behind it."
    >
      <section className="vt-h-doc-part">
        <h2>Subscribe</h2>
        <p>Free forever. No fluff, no spam. One click to unsubscribe, any time.</p>
        <form onSubmit={handleSubmit} className="vt-h-doc-form" data-line="true">
          <label className="vt-h-field">
            Email
            <input className="vt-h-input" type="email" name="email" required placeholder="you@email.com" />
          </label>
          <Button type="submit" kind="primary">Subscribe</Button>
        </form>
      </section>

      <section className="vt-h-doc-part">
        <h2>What you'll get</h2>
        <p>
          Every issue is one short read covering what we're seeing in the
          market, the geopolitical and sector forces actually driving prices,
          and how specific companies are positioned. Built to keep you a step
          ahead, not by predicting the future, but by giving you the context
          most financial news leaves out.
        </p>
        <ul className="vt-h-doc-list">
          <li><strong>Market read</strong> The regime, sector flows, vol environment</li>
          <li><strong>Context, not calls</strong> What's happening to specific companies and why, in plain English</li>
          <li><strong>What's worth watching</strong> The macro print, earnings, or event that could move things</li>
          <li><strong>Short</strong> 5 minutes max. We respect your inbox.</li>
        </ul>
      </section>

      <section className="vt-h-doc-part">
        <h2>What you won't get</h2>
        <p>
          Stock picks. Buy/sell recommendations. Hot tips. "Three stocks you
          must own this week." That's not what we do.
        </p>
        <p>
          VolTradeAI is an information platform. The newsletter is information
          too. We're not a registered investment advisor. We don't manage your
          money. What we share is research and context. What you do with it
          is up to you.
        </p>
      </section>

      {/* ARCHIVE */}
      <section className="vt-h-doc-part">
        <div className="vt-h-doc-title">
          <h2>Past issues</h2>
          {issues && issues.length > 0 && (
            <span>{issues.length} {issues.length === 1 ? "issue" : "issues"}</span>
          )}
        </div>

        {issues === null && <Notice>Loading archive…</Notice>}

        {issues !== null && issues.length === 0 && !archiveError && (
          <Notice>The first issue is coming soon. Subscribe above to be the first to see it.</Notice>
        )}

        {archiveError && <Notice tone="warn">{archiveError}</Notice>}

        {issues && issues.map((issue) => <IssueRow key={issue.slug} issue={issue} />)}
      </section>
    </MarketingPage>
  );
}

function IssueRow({ issue }: { issue: IssueMeta }) {
  const formattedDate = issue.date
    ? new Date(issue.date + "T00:00:00").toLocaleDateString("en-US", {
        month: "short", day: "numeric", year: "numeric",
      })
    : "";

  return (
    <Link href={`/newsletter/${issue.slug}`} className="vt-h-issue">
      <div>
        {formattedDate && <span className="vt-h-issue-date">{formattedDate}</span>}
        <h3>{issue.title}</h3>
        {issue.excerpt && <p>{issue.excerpt}</p>}
        <span className="vt-h-issue-open">Read issue</span>
      </div>
      {issue.hero && <img src={issue.hero} alt="" />}
    </Link>
  );
}
