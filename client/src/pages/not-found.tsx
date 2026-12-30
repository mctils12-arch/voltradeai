// An address the site has no page for. It used to show the front page with no
// word, so a mistyped or old link looked like it had worked.
import { Link, useLocation } from "wouter";
import MarketingPage from "./_MarketingPage";

export default function NotFoundPage() {
  const [path] = useLocation();
  return (
    <MarketingPage title="Page not found" subtitle="There is no page at this address. It may have moved, or the link may have a typo.">
      <section className="vt-h-doc-part">
        <p>You asked for <b style={{ overflowWrap: "anywhere" }}>{path}</b></p>
        <p style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
          <Link href="/app" className="vt-h-btn" data-kind="primary">Open the app</Link>
          <Link href="/" className="vt-h-btn">Front page</Link>
        </p>
      </section>
    </MarketingPage>
  );
}
