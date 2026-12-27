// /credits — every data source the site draws from, with its credit line,
// licence and link (Mike, 2026-12-15). Rendered from the one attributions
// registry, datacore/attributions.json (via lib/credits.ts). The /data map's
// compact attribution control links here; credits whose terms require them
// on the map stay there too and are marked "Also shown on the map".
import MarketingPage from "./_MarketingPage";
import { plainLicence, plainSourceName, plainWhere } from "@/lib/creditText";
import { CREDIT_SOURCES, SITE_PAGE_CREDITS, CREDITS_UPDATED, type CreditSource, type SitePageCredit } from "@/lib/credits";

const sectionTitle: React.CSSProperties = {
  fontSize: 22, fontWeight: 700, margin: "40px 0 14px", letterSpacing: "-0.015em", color: "var(--text-primary)",
};
const para: React.CSSProperties = { fontSize: 16, lineHeight: 1.65, color: "var(--text-secondary)", marginBottom: 14 };
const card: React.CSSProperties = {
  padding: "14px 16px", border: "1px solid rgba(120,165,220,0.12)", borderRadius: 10,
  background: "rgba(14,22,36,0.55)", marginBottom: 10, overflowWrap: "anywhere",
};
const nameStyle: React.CSSProperties = { fontSize: 16, fontWeight: 600, color: "var(--text-primary)" };
const meta: React.CSSProperties = { fontSize: 13, color: "#8fa3c0", marginTop: 4, lineHeight: 1.5 };
const creditLine: React.CSSProperties = { fontSize: 14, color: "#c9d6ea", marginTop: 6, lineHeight: 1.55 };
// padded hit area (44px touch target) without changing the line height
const link: React.CSSProperties = { color: "var(--accent)", textDecoration: "none", display: "inline-block", padding: "14px 4px", margin: "-14px -4px" };
const chip = (on: boolean): React.CSSProperties => ({
  display: "inline-block", fontSize: 11, fontWeight: 600, letterSpacing: "0.02em", padding: "2px 8px",
  borderRadius: 999, marginLeft: 8, verticalAlign: "middle",
  color: on ? "#d9e8ff" : "#8fa3c0", background: on ? "rgba(77,159,255,0.18)" : "rgba(120,165,220,0.08)",
});

function SourceCard({ s }: { s: CreditSource }) {
  const { name, off } = plainSourceName(s.name);
  return (
    <div style={card} data-testid={`credit-${s.id}`}>
      <div style={nameStyle}>
        {name}
        {s.on_screen === "required" && <span style={chip(true)} title="This source's credit also stays on the map while its data is showing.">Also shown on the map</span>}
      </div>
      <div style={creditLine}>{s.credit}</div>
      <div style={meta}>
        {off && <>This feed isn't switched on yet. </>}
        Licence: {plainLicence(s.license)}
        {s.url && <> · <a style={link} href={s.url} target="_blank" rel="noopener noreferrer">Source terms</a></>}
      </div>
    </div>
  );
}

function PageCard({ s }: { s: SitePageCredit }) {
  return (
    <div style={card} data-testid={`credit-${s.id}`}>
      <div style={nameStyle}>{plainSourceName(s.name).name}</div>
      <div style={meta}>
        Shown on: {plainWhere(s.where)} · Licence: {plainLicence(s.license)}
        {s.url && <> · <a style={link} href={s.url} target="_blank" rel="noopener noreferrer">Source terms</a></>}
      </div>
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
      <p style={para}>
        Sources whose terms ask for their credit to stay on the map keep a short line in the map's
        small ⓘ button and are marked <span style={chip(true)}>Also shown on the map</span> below.
        Everything else is credited here. Updated {CREDITS_UPDATED}.
      </p>
      <h2 style={sectionTitle}>Map, imagery and 3D</h2>
      {sorted.map((s) => <SourceCard key={s.id} s={s} />)}
      <h2 style={sectionTitle}>Data pages</h2>
      <p style={para}>These pages keep their source line next to the numbers, as the terms ask.</p>
      {SITE_PAGE_CREDITS.map((s) => <PageCard key={s.id} s={s} />)}
    </MarketingPage>
  );
}
