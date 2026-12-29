// The military installations card: a title every reader can read, and only the chips the source filled.
// Reference geography from OpenStreetMap; never joined to live tracking.
//
// Hermetic: no React, no maplibre. `npx tsx --test client/src/lib/militaryCard.test.ts`.

import { chipsAndRows, type KV } from "./cardText";

type Props = Record<string, unknown>;
const str = (v: unknown): string | null => { const s = v == null ? "" : String(v).trim(); return s && s !== "null" ? s : null; };
const hasLatin = (s: string): boolean => /[A-Za-z\u00C0-\u024F]/.test(s);

/** Ten records in the source are named only "мишень", Russian for a target: a thing on a firing range, not an installation. */
export const isInstallation = (p: Props): boolean => str(p.name)?.toLowerCase() !== "мишень";

/** The name, or "Military site, Russia" when the source has it in a script with no Latin letters. */
export function militaryTitle(p: Props): string {
  const name = str(p.name), nation = str(p.operator_nation);
  return name && hasLatin(name) ? name : nation ? `Military site, ${nation}` : "Military site";
}

export interface MilitaryCard { title: string; subtitle: string; stats: KV[]; facts: KV[]; sourceTag: string; body: string; sourceUrl?: string }
export function militaryCard(p: Props): MilitaryCard {
  const title = militaryTitle(p), name = str(p.name), nation = str(p.operator_nation), type = str(p.type) === "other" ? null : str(p.type);
  const local = name && name !== title ? name : null;
  const { stats, facts } = chipsAndRows([
    { label: "Nation", value: nation }, { label: "Branch", value: str(p.branch) }, { label: "Type", value: type }, { label: "Status", value: str(p.status) },
  ]);
  if (local) facts.unshift({ label: "Local name", value: local });
  if (!nation) facts.push({ label: "Nation", value: "not stated in the source" });
  return {
    title,
    subtitle: [local, local && nation ? null : nation, type].filter(Boolean).join(" · ") || "Military installation",
    stats, facts,
    sourceTag: "OSM",
    // no timeline or cross-tie block: this layer is static reference geography and is never correlated with live tracking (his rule)
    body: `Published location, for reference only${str(p.source_retrieved_date) ? `, as of ${str(p.source_retrieved_date)}` : ""}. Not operational information.\n\nSource: ${str(p.source) ?? "not stated"}.`,
    sourceUrl: str(p.source_url) ?? undefined,
  };
}
