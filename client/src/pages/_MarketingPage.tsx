import type { ReactNode } from "react";
import { Link } from "wouter";
import "../house.reading.css";

interface MarketingPageProps {
  /** Page title shown in <title> + as H1 */
  title: string;
  /** Optional subtitle shown below the H1 */
  subtitle?: string;
  /** Page-specific content rendered between header and footer */
  children: ReactNode;
}

/**
 * Shared shell for the reading pages (About, Newsletter, Careers, Contact,
 * Credits): top bar, title, one column of content, and a small footer with
 * links to the rest of the site. The look is in client/src/house.reading.css.
 */
export default function MarketingPage({ title, subtitle, children }: MarketingPageProps) {
  return (
    <div className="vt-h-doc">
      <nav className="vt-h-doc-nav" aria-label="Site">
        <div className="vt-h-doc-in">
          <Link href="/" className="vt-h-doc-logo">vol<span>trade</span><small>/AI</small></Link>
          <div className="vt-h-doc-links">
            <Link href="/">Home</Link>
            <Link href="/pricing">Pricing</Link>
            <Link href="/login" className="vt-h-btn" data-kind="primary">Sign in</Link>
          </div>
        </div>
      </nav>

      <header className="vt-h-doc-head">
        <div className="vt-h-doc-in">
          <h1>{title}</h1>
          {subtitle && <p className="vt-h-doc-sub">{subtitle}</p>}
        </div>
      </header>

      <main className="vt-h-doc-main">
        <div className="vt-h-doc-in">{children}</div>
      </main>

      <footer className="vt-h-doc-foot">
        <div className="vt-h-doc-in">
          <span>© {new Date().getFullYear()} VolTradeAI</span>
          <nav aria-label="More pages">
            <Link href="/about">About</Link>
            <Link href="/newsletter">Newsletter</Link>
            <Link href="/careers">Careers</Link>
            <Link href="/contact">Contact</Link>
            <Link href="/credits">Credits</Link>
            {/* /terms is server-rendered (W6), not a SPA route — plain anchor */}
            <a href="/terms">Terms</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
