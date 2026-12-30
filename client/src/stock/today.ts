// today: what the Today page says, by fixed rules from records with a named source. No React, no requests (today.test.ts).
// Like the stock page it states facts only: no pick, no score, no direction.
import type { PlantReactorStatus } from "@/lib/nrcReactorStatus";
import { siteName, stillRuns, whatToKnow, type AlertPlants, type GraphReply, type InsiderRow, type Note, type Site } from "./facts";

const WORDS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];
export const countWord = (n: number, first = true): string => { const w = WORDS[n] ?? String(n); return first ? w : w.toLowerCase(); };

// ── your list ───────────────────────────────────────────────────────────────
export interface Mine { ticker: string; name: string; sites: readonly Site[]; insiders: readonly InsiderRow[] }
export interface MyStock { ticker: string; name: string; notes: Note[] }
const WEIGHT: Record<string, number> = { down: 0, low: 1, warn: 2 };
/** Your stocks, the ones with something to know first: a reactor at 0%, then reduced, then a warning, then an insider's trade. The rest keep your own order. */
export function myStocks(mine: readonly Mine[], reactorDay: string | null, nowMs: number): MyStock[] {
  const rows = mine.map((m, at) => {
    const notes = whatToKnow({ nowMs, sites: m.sites, reactorDay, insiders: m.insiders, report: null, avgMove: null, move: null, headlines: [] });
    return { ticker: m.ticker, name: m.name, notes, at, w: notes.length ? Math.min(...notes.map((n) => WEIGHT[n.tone ?? ""] ?? 3)) : 9 };
  });
  return rows.sort((a, b) => a.w - b.w || a.at - b.at).map(({ ticker, name, notes }) => ({ ticker, name, notes }));
}
/** `partial`: a source is missing, so a quiet list isn't called quiet. */
export function headline(rows: readonly MyStock[], partial = false): string {
  const n = rows.filter((r) => r.notes.length).length;
  if (!n && partial) return "Some of today’s reports haven’t loaded yet";
  if (!n) return rows.length === 1 ? `Nothing new for ${rows[0].ticker} today` : "Nothing new on your list today";
  if (rows.length === 1) return `Something to know about ${rows[0].ticker}`;
  return n === rows.length ? n === 2 ? "Both of your stocks have something to know" : `All ${countWord(n, false)} of your stocks have something to know` : `${countWord(n)} of your ${countWord(rows.length, false)} stocks ${n === 1 ? "has" : "have"} something to know`;
}

// ── the reactors ────────────────────────────────────────────────────────────
export const THIRD = 100 / 3;
export interface LowReactor { key: string; plant: PlantReactorStatus; name: string; nrc: string; power: number }
/** Reactors under a third of full power, lowest first. A reactor with no reading is not counted as off. */
export function lowReactors(plants: readonly PlantReactorStatus[]): LowReactor[] {
  const out: LowReactor[] = [];
  for (const p of plants) for (const u of p.units) {
    if (u.power === null || u.power >= THIRD) continue;
    const name = siteName(p.name, true), n = /(\d+)\s*$/.exec(u.unit)?.[1];
    out.push({ key: u.unit, plant: p, nrc: u.unit, power: u.power, name: p.units.length > 1 && n ? `${name} ${n}` : name });
  }
  return out.sort((a, b) => a.power - b.power || a.name.localeCompare(b.name));
}
/** One dot for neighbours with one stock: Salem and Hope Creek share a site. The id is the first of them. */
export function placeOf(low: readonly LowReactor[], tickers: ReadonlyArray<string | null>, i: number): string {
  const p = low[i].plant, at = low.findIndex((r, k) => r.plant.idx === p.idx || (tickers[k] !== null && tickers[k] === tickers[i] && Math.abs(r.plant.lat - p.lat) < 0.1 && Math.abs(r.plant.lon - p.lon) < 0.1));
  return `p${low[at].plant.idx}`;
}
export const reactorCount = (plants: readonly PlantReactorStatus[]): number => plants.reduce((n, p) => n + p.units.filter((u) => u.power !== null).length, 0);

/** The listed company that runs a plant, from the plant's own record. A name the registry has out of date is left out, as on the stock page. */
export function runsPlant(idx: number, g: GraphReply | undefined): string | null {
  const id = `facility:plant:${idx}`;
  const plant = g?.nodes?.find((n) => n.id === id), owner = String(plant?.attrs.owner ?? plant?.attrs.operator ?? "");
  const t = g?.edges?.find((e) => e.type === "operates" && e.to === id && e.from.startsWith("company:"))?.from.slice(8) ?? null;
  return t && stillRuns(t, owner) ? t : null;
}
export interface Run { unit: string; from: string; to: string }
/** The first day of the shutdown a reactor is in now, when the record reaches the latest report. */
export function offSince(nrc: string, runs: readonly Run[] | undefined, day: string | null): string | null {
  return (day && runs?.find((r) => r.unit === nrc && r.to >= day)?.from) || null;
}

// ── the weather over power plants ───────────────────────────────────────────
export interface Warned { event: string; plants: string[] }
export function warnedPlants(alerts: readonly AlertPlants[]): Warned[] {
  const m = new Map<string, Set<string>>();
  for (const a of alerts) { const s = m.get(a.event) ?? new Set<string>(); for (const p of a.plants) s.add(siteName(p.name, true)); m.set(a.event, s); }
  return [...m].map(([event, s]) => ({ event, plants: [...s] })).filter((w) => w.plants.length).sort((a, b) => b.plants.length - a.plants.length || a.event.localeCompare(b.event));
}
