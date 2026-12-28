import MarketingPage from "./_MarketingPage";

export default function CareersPage() {
  return (
    <MarketingPage
      title="Careers"
      subtitle="Help us build decision intelligence for individual investors."
    >
      <section className="vt-h-doc-part">
        <h2>How we work</h2>
        <p>
          {/* TODO: replace with real values / culture content */}
          Small, distributed team. Async-first. Bias toward shipping. Strong opinions, loosely held, and the math has to back them up.
        </p>
        <p>
          We hire generalists who can move between research, engineering, and design without losing their mind.
        </p>
      </section>

      {/* Open roles list (empty for now — easy to extend later) */}
      <section className="vt-h-doc-part">
        <h2>Open roles</h2>
        <p>No open roles right now. Reach out anyway if you think you should be here.</p>
      </section>

      <section className="vt-h-doc-part">
        <h2>Reach out</h2>
        <p>Send your background, work you're proud of, and what you'd want to do here.</p>
        <a className="vt-h-btn" data-kind="primary" href="mailto:hello@voltradeai.com?subject=Careers%20at%20VolTradeAI">
          hello@voltradeai.com
        </a>
      </section>
    </MarketingPage>
  );
}
