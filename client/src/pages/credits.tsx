// /credits — every data source the site draws from, with its credit line,
// licence and link (Mike, 2026-12-15). Rendered from the one attributions
// registry, datacore/attributions.json (via lib/credits.ts). The /data map's
// compact attribution control links here; credits whose terms require them
// on the map stay there too and are marked "Also shown on the map".
import { Info } from "lucide-react";
import MarketingPage from "./_MarketingPage";
import { plainLicence, plainSourceName, plainWhere } from "@/lib/creditText";
import { CREDIT_SOURCES, SITE_PAGE_CREDITS, CREDITS_UPDATED, type CreditSource, type SitePageCredit } from "@/lib/credits";

function TermsLink({ url }: { url: string }) {
  return <a className="vt-h-link" href={url} target="_blank" rel="noopener noreferrer">Source terms</a>;
}

function SourceRow({ s }: { s: CreditSource }) {
  const { name, off } = plainSourceName(s.name);
  return (
    <div className="vt-h-credit" data-testid={`credit-${s.id}`}>
      <div className="vt-h-credit-name">{name}</div>
      <div className="vt-h-credit-line">{s.credit}</div>
      <div className="vt-h-credit-meta">
        {off && <>This feed isn't switched on yet. </>}
        Licence: {plainLicence(s.license)}
      </div>
      {(s.url || s.on_screen === "required") && (
        <div className="vt-h-credit-foot">
          {s.url && <TermsLink url={s.url} />}
          {s.on_screen === "required" && <span title="This source's credit also stays on the map while its data is showing.">Also shown on the map</span>}
        </div>
      )}
    </div>
  );
}

function PageRow({ s }: { s: SitePageCredit }) {
  return (
    <div className="vt-h-credit" data-testid={`credit-${s.id}`}>
      <div className="vt-h-credit-name">{plainSourceName(s.name).name}</div>
      <div className="vt-h-credit-meta">Shown on: {plainWhere(s.where)}</div>
      <div className="vt-h-credit-meta">Licence: {plainLicence(s.license)}</div>
      {s.url && <div className="vt-h-credit-foot"><TermsLink url={s.url} /></div>}
    </div>
  );
}

export default function CreditsPage() {
  const sorted = [...CREDIT_SOURCES].sort((a, b) => a.name.localeCompare(b.name));
  return (
    <MarketingPage
      title="Credits"
      subtitle="The data, imagery and models the site is built from, with each source's credit and licence."
    >
      <section className="vt-h-doc-part">
        <p>
          Sources whose terms ask for their credit to stay on the map keep a short line in the map's
          small <Info size={15} strokeWidth={1.75} role="img" aria-label="information" /> button and are marked "Also shown on the map" below.
          Everything else is credited here. Updated {CREDITS_UPDATED}.
        </p>
      </section>
      <section className="vt-h-doc-part">
        <h2>Map, imagery and 3D</h2>
        {sorted.map((s) => <SourceRow key={s.id} s={s} />)}
      </section>
      <section className="vt-h-doc-part">
        <h2>Data pages</h2>
        <p>These pages keep their source line next to the numbers, as the terms ask.</p>
        {SITE_PAGE_CREDITS.map((s) => <PageRow key={s.id} s={s} />)}
      </section>
    </MarketingPage>
  );
}
