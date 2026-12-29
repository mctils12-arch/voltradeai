// The sections of the Trade page, their order, and the hash route each one
// answers to (2026-12-27, human: "Can we make this look more modern … to
// match the site"). Pure, tested. The old Trade tabs and the analyze sections
// keep their addresses. Every section has its own address and every address can
// carry the symbol ("#/news/AAPL"), so a link, a refresh and the browser's Back
// button open what was on the screen.
import { normalizeTicker } from "@/lib/activeTicker";
import type { AnalyzeSectionId, TradeTab } from "./zones";

export type SectionId = "options" | "fundamentals" | "earnings" | "research" | "smart" | "structure" | "etf" | "news" | "plan" | "taxes" | "screener" | "watchlist";

export interface SectionDef { id: SectionId; label: string; tab: TradeTab; section?: AnalyzeSectionId; /** means nothing without a symbol */ needsSymbol: boolean }

export const SECTIONS: readonly SectionDef[] = [
  { id: "options", label: "Options", tab: "analyze", section: "options", needsSymbol: true },
  { id: "fundamentals", label: "Fundamentals", tab: "analyze", section: "fundamentals", needsSymbol: true },
  { id: "earnings", label: "Earnings", tab: "analyze", section: "earnings", needsSymbol: true },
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
  return tradeHash(s.tab, s.section ?? "options", sym);
}

export function tradeHash(tab: TradeTab, section: AnalyzeSectionId, sym: string | null): string {
  const place = tab === "analyze" ? `#/analyze/${section}` : `#/${tab}`;
  return sym ? `${place}/${sym}` : place;
}

export interface TradeAddress { tab: TradeTab; /** null: an address that names no section, or one we do not have */ section: AnalyzeSectionId | null; sym: string | null }

/** What a Trade address names; null for any other page's address. */
export function readTradeAddress(hash: string): TradeAddress | null {
  const [root, a, b] = hash.replace(/^#?\/?/, "").split("/");
  const tab = SECTIONS.find((s) => s.tab === root)?.tab;
  if (!tab) return null;
  if (tab !== "analyze") return { tab, section: null, sym: normalizeTicker(a) };
  const section = SECTIONS.find((s) => s.tab === "analyze" && s.section === a)?.section ?? null;
  return { tab, section, sym: normalizeTicker(section || b ? b : a) }; // "#/analyze/AAPL" names a stock, no section
}

/** The address names the section on the screen (whatever its symbol). */
export function samePlace(at: TradeAddress | null, tab: string, section: AnalyzeSectionId): boolean {
  return !!at && at.tab === tab && (at.tab !== "analyze" || at.section === null || at.section === section);
}

/** How the address bar follows the page. A step the visitor took is a new
 *  history entry. Completing an address that is already there (the page just
 *  opened, or an old link without the symbol) is not, because Back would only
 *  lead to the short form and straight on to the long one again. */
export function addressStep(hash: string, tab: TradeTab, section: AnalyzeSectionId, sym: string | null, why: "opened" | "moved" | "symbol"): { to: string; how: "push" | "replace" } | null {
  const to = tradeHash(tab, section, sym);
  if (hash === to) return null;
  if (why === "opened") return { to, how: "replace" };
  return { to, how: why === "moved" && samePlace(readTradeAddress(hash), tab, section) ? "replace" : "push" };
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
