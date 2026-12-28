import { useEffect, useState } from "react";
import { useRoute, Link } from "wouter";
import { Notice } from "@/components/house";
import MarketingPage from "./_MarketingPage";

interface IssueFull {
  slug: string;
  title: string;
  subtitle?: string;
  date: string;
  excerpt?: string;
  hero?: string;
  html: string;
}

export default function NewsletterIssuePage() {
  const [, params] = useRoute("/newsletter/:slug");
  const slug = params?.slug;
  const [issue, setIssue] = useState<IssueFull | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!slug) return;
    setIssue(null);
    setError(null);
    fetch(`/api/newsletter/issues/${encodeURIComponent(slug)}`)
      .then((r) => {
        if (r.status === 404) throw new Error("not_found");
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: IssueFull) => {
        setIssue(data);
        // Update document title for SEO + better tab labels
        document.title = `${data.title} — VolTradeAI Newsletter`;
      })
      .catch((err) => {
        if (err.message === "not_found") setError("not_found");
        else setError("load_failed");
      });
  }, [slug]);

  // Loading state
  if (!issue && !error) {
    return (
      <MarketingPage title="Loading…" subtitle="">
        <Notice>Loading issue…</Notice>
      </MarketingPage>
    );
  }

  // 404
  if (error === "not_found") {
    return (
      <MarketingPage title="Issue not found" subtitle="The newsletter you're looking for doesn't exist.">
        <p>It may have been moved or the link is wrong.</p>
        <Link href="/newsletter" className="vt-h-btn">Back to all issues</Link>
      </MarketingPage>
    );
  }

  // Error state
  if (error) {
    return (
      <MarketingPage title="Couldn't load this issue" subtitle="">
        <Notice tone="warn">Something went wrong. Try refreshing.</Notice>
      </MarketingPage>
    );
  }

  if (!issue) return null;

  const formattedDate = issue.date
    ? new Date(issue.date + "T00:00:00").toLocaleDateString("en-US", {
        weekday: "long", year: "numeric", month: "long", day: "numeric",
      })
    : "";

  return (
    <MarketingPage title={issue.title} subtitle={issue.subtitle}>
      <div className="vt-h-doc-part">
        <div className="vt-h-doc-bar">
          <Link href="/newsletter" className="vt-h-link">All issues</Link>
          {formattedDate && <span>{formattedDate}</span>}
        </div>

        {issue.hero && <img src={issue.hero} alt="" className="vt-h-doc-hero" />}

        {/* the markdown, rendered by the server; styled by .vt-h-prose */}
        <article className="vt-h-prose" dangerouslySetInnerHTML={{ __html: issue.html }} />
      </div>

      {/* Bottom subscribe nudge for new visitors */}
      <section className="vt-h-doc-part">
        <h2>Get the next one in your inbox</h2>
        <p>Free, no spam, unsubscribe in one click.</p>
        <Link href="/newsletter" className="vt-h-btn" data-kind="primary">Subscribe</Link>
      </section>
    </MarketingPage>
  );
}
