// find: which companies match what the person ticks, from records with a named source. No React, no requests (find.test.ts).
// Facts only, about companies we have matched to real sites: no score, no ranking by merit, no pick.
import { countWord } from "./today";
import { dayWords, isNum, money, personName, type InsiderFiling, type InsiderRow, type Site } from "./facts";

/** The companies datacore/entity_map.json matches to the sites they run (find.test.ts keeps the two the same). */
export const COMPANIES = ["AEE", "AEP", "AES", "BRK.B", "CEG", "CMS", "D", "DTE", "DUK", "EMA", "ENB", "ETR", "EVRG", "FE", "NEE", "NI", "NRG", "PAA", "PCG", "PEG", "PNW", "PPL", "SO", "STLD", "TLN", "VST", "XEL"] as const;
export const HALF = 50, LATELY_DAYS = 30, MANY = 25;

export type Tick = "low" | "storm" | "bought" | "nuclear" | "gas" | "coal" | "clean" | "many";
export const NOW: ReadonlyArray<readonly [Tick, string]> = [["low", "A reactor under half power"], ["storm", "A weather warning over a site"], ["bought", `An insider bought in the last ${LATELY_DAYS} days`]];
export const RUNS: ReadonlyArray<readonly [Tick, string]> = [["nuclear", "Nuclear"], ["gas", "Natural gas"], ["coal", "Coal"], ["clean", "Solar, wind or hydro"], ["many", `${MANY} sites or more`]];
const KINDS: Partial<Record<Tick, readonly string[]>> = { nuclear: ["Nuclear"], gas: ["Natural gas"], coal: ["Coal"], clean: ["Solar", "Wind", "Hydro"] };

export interface Company { ticker: string; name: string; sites: readonly Site[]; insiders: readonly InsiderRow[] }
export interface Found { ticker: string; name: string; sites: number; mw: number; mostly: string; why: Array<{ key: string; text: string; url?: string | null }> }

const lowUnits = (c: Company) => c.sites.flatMap((s) => s.units.filter((u) => u.power !== null && u.power < HALF).map((u) => ({ name: s.units.length > 1 ? `${s.name} ${u.name.replace(/^Unit /, "")}` : s.name, power: u.power! }))).sort((a, b) => a.power - b.power || a.name.localeCompare(b.name));
const bought = (c: Company, nowMs: number) => c.insiders.filter((r) => r.kind === "open_market_buy" && nowMs - Date.parse(r.day) <= LATELY_DAYS * 86_400_000);
export function has(c: Company, t: Tick, nowMs: number): boolean {
  if (t === "low") return lowUnits(c).length > 0;
  if (t === "storm") return c.sites.some((s) => s.warning);
  if (t === "bought") return bought(c, nowMs).length > 0;
  if (t === "many") return c.sites.length >= MANY;
  return c.sites.some((s) => KINDS[t]!.includes(s.kind));
}
const list = (names: readonly string[], most = 2): string => {
  const more = names.length - most;
  return more > 0 ? `${names.slice(0, most).join(", ")} and ${more} more` : names.join(" and ");
};
/** How much power, in words: gigawatts from one up. */
export const power = (mw: number): string => (mw <= 0 ? "" : mw >= 1000 ? `${(mw / 1000).toFixed(mw >= 10_000 ? 0 : 1)}\u00a0GW` : `${Math.round(mw)}\u00a0MW`);
/** "Mostly nuclear": the kind that makes up at least half of its power, or its two largest. */
export function mostly(sites: readonly Site[]): string {
  const by = new Map<string, number>();
  for (const s of sites) by.set(s.kind, (by.get(s.kind) ?? 0) + (s.mw ?? 0));
  const ranked = [...by].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])), all = ranked.reduce((n, [, v]) => n + v, 0);
  if (!ranked.length) return "";
  if (!all || ranked.length === 1) return ranked[0][0];
  if (ranked[0][1] >= all / 2) return ranked[0][1] >= all * 0.995 ? ranked[0][0] : `Mostly ${ranked[0][0].toLowerCase()}`;
  return `${ranked[0][0]} and ${ranked[1][0].toLowerCase()}`;
}

/** The companies that match everything ticked, each with the facts that made it match. */
export function find(companies: readonly Company[], ticks: ReadonlySet<Tick>, nowMs: number): Found[] {
  return companies.filter((c) => c.sites.length && [...ticks].every((t) => has(c, t, nowMs))).map((c) => {
    const why: Found["why"] = [];
    if (ticks.has("low")) { const l = lowUnits(c); why.push({ key: "low", text: list(l.map((u) => `${u.name} at ${Math.round(u.power)}% power`), 3) }); }
    if (ticks.has("storm")) {
      const at = new Map<string, string[]>();
      for (const s of c.sites) if (s.warning) at.set(s.warning.event, [...(at.get(s.warning.event) ?? []), s.name]);
      for (const [event, names] of [...at].slice(0, 2)) why.push({ key: event, text: `${event} over ${list(names)}` });
    }
    if (ticks.has("bought")) for (const r of bought(c, nowMs).slice(0, 2)) why.push({ key: r.key, url: r.url, text: `${r.name} bought ${r.shares ? `${Math.round(r.shares).toLocaleString("en-US")} shares` : "shares"}${r.price ? ` at ${money(r.price)}` : ""}, ${dayWords(r.day, nowMs)}` });
    for (const [t, label] of RUNS) {
      const kinds = KINDS[t];
      if (!kinds || !ticks.has(t)) continue;
      const own = c.sites.filter((s) => kinds.includes(s.kind)), mw = own.reduce((n, s) => n + (s.mw ?? 0), 0);
      why.push({ key: t, text: `${label === "Natural gas" ? "Gas" : t === "clean" ? "Solar, wind and hydro" : label}: ${own.length} ${own.length === 1 ? "site" : "sites"}${mw ? `, ${power(mw)}` : ""}` });
    }
    return { ticker: c.ticker, name: c.name, sites: c.sites.length, mw: c.sites.reduce((n, s) => n + (s.mw ?? 0), 0), mostly: mostly(c.sites), why };
  });
}

export type Order = "power" | "sites" | "move" | "name";
export function inOrder(rows: readonly Found[], by: Order, move: (ticker: string) => number | null): Found[] {
  const n = (r: Found) => (by === "power" ? r.mw : by === "sites" ? r.sites : by === "move" ? move(r.ticker) ?? -Infinity : 0);
  return [...rows].sort((a, b) => (by === "name" ? 0 : n(b) - n(a) || 0) || a.ticker.localeCompare(b.ticker));
}

const ONE: Record<Tick, string> = {
  low: "a reactor under half power", storm: "a weather warning over a site", bought: `an insider who bought in the last ${LATELY_DAYS} days`,
  nuclear: "nuclear plants", gas: "gas plants", coal: "coal plants", clean: "solar, wind or hydro", many: `${MANY} sites or more`,
};
export function headline(n: number, ticks: ReadonlySet<Tick>): string {
  const what = [...NOW, ...RUNS].map(([t]) => t).filter((t) => ticks.has(t));
  if (!what.length) return `${n} companies, by the places they run`;
  if (!n) return what.length === 1 ? `No company here has ${ONE[what[0]]}` : "No company here matches all of that";
  return what.length === 1 ? `${countWord(n)} ${n === 1 ? "company has" : "companies have"} ${ONE[what[0]]}` : `${countWord(n)} ${n === 1 ? "company matches" : "companies match"} ${what.length === 2 ? "both" : `all ${countWord(what.length, false)}`}`;
}

// ── any company ─────────────────────────────────────────────────────────────
export interface Buy { key: string; ticker: string; who: string; worth: number; day: string; url: string }
/** The largest purchases on the open market in the newest filings, one line for each filing, any company. */
export function largestBuys(filings: readonly InsiderFiling[], most = 8): Buy[] {
  const out: Buy[] = [];
  for (const f of filings) {
    const t = f.issuerTradingSymbol?.trim().toUpperCase() ?? "", who = f.owners[0]?.name;
    if (!/^[A-Z][A-Z0-9.]{0,7}$/.test(t) || !who || !f.filedAt || out.some((b) => b.key === f.accession)) continue;
    const worth = f.transactions.filter((x) => x.table === "nonDerivative" && x.kind === "open_market_buy").reduce((s, x) => s + (isNum(x.shares) && isNum(x.pricePerShare) ? x.shares * x.pricePerShare : 0), 0);
    if (worth > 0) out.push({ key: f.accession, ticker: t, who: personName(who), worth, day: f.filedAt.slice(0, 10), url: f.indexUrl });
  }
  return out.sort((a, b) => b.worth - a.worth).slice(0, most);
}
