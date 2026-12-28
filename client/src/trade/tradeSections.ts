// The sections of the Trade page, their order, and the hash route each one
// answers to (2026-12-27, human: "Can we make this look more modern … to
// match the site"). Pure, tested. The old Trade tabs and the analyze sections
// keep their addresses; fundamentals and earnings share the options address,
// because they read the same look-up.
import type { AnalyzeSectionId, TradeTab } from "./zones";

export type SectionId = "options" | "fundamentals" | "earnings" | "research" | "smart" | "structure" | "etf" | "news" | "plan" | "taxes" | "screener" | "watchlist";

export interface SectionDef { id: SectionId; label: string; tab: TradeTab; section?: AnalyzeSectionId; /** means nothing without a symbol */ needsSymbol: boolean }

export const SECTIONS: readonly SectionDef[] = [
  { id: "options", label: "Options", tab: "analyze", section: "options", needsSymbol: true },
  { id: "fundamentals", label: "Fundamentals", tab: "analyze", section: "options", needsSymbol: true },
  { id: "earnings", label: "Earnings", tab: "analyze", section: "options", needsSymbol: true },
  { id: "research", label: "Research", tab: "research", needsSymbol: true },
  { id: "smart", label: "Smart money", tab: "analyze", section: "smart-money", needsSymbol: true },
  { id: "structure", label: "Structure", tab: "analyze", section: "structure", needsSymbol: true },
  { id: "etf", label: "ETF", tab: "analyze", section: "etf-builder", needsSymbol: true },
  { id: "news", label: "News", tab: "news", needsSymbol: false },
  { id: "plan", label: "Plan", tab: "planner", needsSymbol: false },
  { id: "taxes", label: "Taxes", tab: "taxes", needsSymbol: false },
  { id: "screener", label: "Screener", tab: "scanner", needsSymbol: false },
  { id: "watchlist", label: "Watchlist", tab: "watchlist", needsSymbol: false },
];

export function sectionForRoute(tab: TradeTab, section: AnalyzeSectionId): SectionId {
  const hit = SECTIONS.find((s) => s.tab === tab && (s.section === undefined || s.section === section));
  return hit ? hit.id : "options";
}

export function routeForSection(id: SectionId, sym: string | null): string {
  const s = SECTIONS.find((x) => x.id === id)!;
  if (s.tab !== "analyze") return `#/${s.tab}`;
  return sym ? `#/analyze/${s.section}/${sym}` : `#/analyze/${s.section}`;
}

/** Without a symbol only the sections that stand on their own are offered; the screener is where a name comes from. */
export function sectionsFor(sym: string | null): readonly SectionDef[] {
  if (sym) return SECTIONS;
  const free = SECTIONS.filter((s) => !s.needsSymbol);
  return [...free.filter((s) => s.id === "screener" || s.id === "watchlist"), ...free.filter((s) => s.id !== "screener" && s.id !== "watchlist")];
}

/** Said when a section was chosen that means nothing without a symbol, so the
 *  screener opening in its place has a reason. The page opens on Options, and
 *  its heading already asks for a symbol there. */
export function needsSymbolLine(chosen: SectionId, sym: string | null): string | null {
  const s = SECTIONS.find((x) => x.id === chosen);
  if (sym || !s?.needsSymbol || chosen === "options") return null;
  return `${s.label} needs a symbol. Look one up above, or pick one from the screener.`;
}
