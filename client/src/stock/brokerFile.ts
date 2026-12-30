// brokerFile: the trades in a file a person downloaded from Robinhood or Schwab. It is read in the browser and never sent
// (brokerFile.test.ts). Column names as in Robinhood's activity report and Schwab's transaction history.
import { dayNo, TICKER, type Lot, type Money } from "./trades";

export type Broker = "Robinhood" | "Schwab";
/** option: an option trade; moved: shares in or out with no price. Both are only counted. */
export type Kind = "buy" | "sell" | "split" | "out" | "option" | "moved";
export interface Row { from: Broker; kind: Kind; d: number; t: string; q: number; a: number }
export interface Read { broker: Broker; rows: Row[] }

/** Quoted cells may hold commas, quotes and line breaks; Robinhood's descriptions do. */
export function cells(text: string): string[][] {
  const out: string[][] = [];
  let row: string[] = [], c = "", quoted = false;
  const s = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quoted) { if (ch !== '"') c += ch; else if (s[i + 1] === '"') { c += '"'; i++; } else quoted = false; continue; }
    if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(c); c = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && s[i + 1] === "\n") i++; row.push(c); out.push(row); row = []; c = ""; }
    else c += ch;
  }
  if (c || row.length) { row.push(c); out.push(row); }
  return out;
}
/** "($2,513.60)", "-$12.34" and "1,200" are numbers; "100S" is 100 shares going out. */
export function amount(s: string): number | null {
  const t = s.replace(/[$,\s]/g, ""), m = /^(\()?([-+])?(\d*\.?\d+|\d+\.)(\))?(S)?$/i.exec(t);
  return m ? Number(m[3]) * (m[1] || m[2] === "-" || m[5] ? -1 : 1) : null;
}
/** "3/10/2025", and "03/12/2025 as of 03/10/2025", where the second day is when it took effect. */
export function dateOf(s: string): number | null {
  const m = [...s.matchAll(/(\d{1,2})\/(\d{1,2})\/(\d{4})/g)].pop();
  if (!m) return null;
  const d = dayNo(`${m[3]}-${m[1].padStart(2, "0")}-${m[2].padStart(2, "0")}`);
  return Number.isFinite(d) ? d : null;
}

const KINDS: Record<Broker, { buy: RegExp; sell: RegExp; split: RegExp; out: RegExp; option: RegExp; moved: RegExp }> = {
  Robinhood: { buy: /^buy$/i, sell: /^sell$/i, split: /^(spl|spr)$/i, out: /^(ach|rtp|wire)$/i, option: /^(bto|sto|btc|stc|oexp|oasgn)$/i, moved: /^acat/i },
  Schwab: { buy: /^(buy|reinvest shares)$/i, sell: /^sell$/i, split: /^(stock split|reverse split)$/i, out: /^(moneylink transfer|wire (sent|funds)|funds paid|bank transfer)$/i, option: /^(buy|sell) to |^(expired|assigned|exchange or exercise)$/i, moved: /^(security transfer|journaled shares|stock plan activity|internal transfer)$/i },
};
const WANT = "This page reads the activity report from Robinhood and the transaction history from Schwab, both as CSV files.";

export function readBroker(text: string): Read | { problem: string } {
  const all = cells(text), clean = (r: string[]) => r.map((c) => c.trim().toLowerCase());
  const head = all.slice(0, 30).findIndex((r) => { const h = clean(r); return h.includes("trans code") || (h.includes("action") && h.includes("fees & comm")); });
  if (head < 0) return { problem: `That file isn’t one we can read. ${WANT}` };
  const names = clean(all[head]), broker: Broker = names.includes("trans code") ? "Robinhood" : "Schwab";
  const col = (...n: string[]) => names.findIndex((x) => n.includes(x)), at = { d: col("activity date", "date"), t: col("instrument", "symbol"), act: col("trans code", "action"), q: col("quantity"), p: col("price"), a: col("amount") };
  if (Object.values(at).some((i) => i < 0)) return { problem: `That ${broker} file is missing a column. Download it again without changing it.` };
  const say = KINDS[broker], rows: Row[] = [];
  for (const r of all.slice(head + 1)) {
    const g = (i: number) => (r[i] ?? "").trim(), d = dateOf(g(at.d)), act = g(at.act);
    if (d === null || !act) continue;
    const t = g(at.t).toUpperCase().replace("/", "."), q = amount(g(at.q)), price = amount(g(at.p)), a = amount(g(at.a));
    if (say.option.test(act) || /\d{2}\/\d{2}\/\d{4}|\s[\d.]+\s[CP]$/.test(g(at.t))) { rows.push({ from: broker, kind: "option", d, t: g(at.t) || g(at.act), q: q ?? 0, a: a ?? 0 }); continue; }
    if (say.moved.test(act)) { if (q) rows.push({ from: broker, kind: "moved", d, t, q, a: 0 }); continue; }
    if (say.out.test(act)) { if (a !== null && a < 0) rows.push({ from: broker, kind: "out", d, t: "", q: 0, a: -a }); continue; }
    const kind: Kind | null = say.buy.test(act) ? "buy" : say.sell.test(act) ? "sell" : say.split.test(act) ? "split" : null;
    if (!kind || !q || !TICKER.test(t)) continue;
    if (kind === "split") { rows.push({ from: broker, kind, d, t, q, a: 0 }); continue; }
    const n = Math.abs(q), money = a !== null && a !== 0 ? Math.abs(a) : price !== null ? n * Math.abs(price) : null; // the amount already has the broker's fee in it
    if (money !== null) rows.push({ from: broker, kind, d, t, q: n, a: money });
  }
  if (rows.length > 1 && rows[0].d > rows[rows.length - 1].d) rows.reverse(); // newest first in both files
  if (!rows.some((r) => r.kind === "buy" || r.kind === "sell")) return { problem: rows.some((r) => r.kind === "option") ? "That file has only option trades, and this page covers shares for now." : `There are no stock trades in that ${broker} file. Check the dates you picked when you made it.` };
  return { broker, rows };
}

/** Rows of several files in order. A row that is in two files counts once; two equal trades in one file stay two. */
export function together(files: readonly Row[][]): Row[] {
  const have = new Map<string, number>(), out: Array<[Row, number]> = [];
  for (const rows of files) {
    const here = new Map<string, number>();
    rows.forEach((r, i) => {
      const k = [r.from, r.kind, r.d, r.t, r.q, r.a].join("|"), n = (here.get(k) ?? 0) + 1;
      here.set(k, n);
      if (n > (have.get(k) ?? 0)) { have.set(k, n); out.push([r, i]); }
    });
  }
  return out.sort((x, y) => x[0].d - y[0].d || x[1] - y[1]).map((x) => x[0]);
}

export interface Missing { t: string; q: number; d: number }
/** Purchases matched to sales, the oldest shares sold first in each broker's account. A sale with no purchase in the files is named, never guessed. */
export function matched(rows: readonly Row[]): { lots: Lot[]; outs: Money[]; missing: Missing[] } {
  const lots: Lot[] = [], outs: Money[] = [], missing: Missing[] = [], held = new Map<string, Lot[]>();
  let n = 0;
  for (const r of rows) {
    if (r.kind === "option" || r.kind === "moved") continue;
    if (r.kind === "out") { outs.push({ d: r.d, a: r.a }); continue; }
    const key = `${r.from}|${r.t}`, mine = held.get(key) ?? held.set(key, []).get(key)!;
    if (r.kind === "buy") { const l: Lot = { id: `f${n++}`, t: r.t, q: r.q, b: r.d, bp: r.a / r.q, s: null, sp: null }; mine.push(l); lots.push(l); continue; }
    if (r.kind === "split") {
      const had = mine.reduce((t, l) => t + l.q, 0), k = had > 0 ? (had + r.q) / had : 0;
      if (k > 0) for (const l of mine) { l.q *= k; l.bp /= k; }
      continue;
    }
    let need = r.q;
    while (need > 1e-6 && mine.length) {
      const l = mine[0], k = Math.min(need, l.q);
      if (l.q - k > 1e-6) { lots.push({ ...l, id: `f${n++}`, q: k, s: r.d, sp: r.a / r.q }); l.q -= k; }
      else { l.s = r.d; l.sp = r.a / r.q; mine.shift(); }
      need -= k;
    }
    if (need > 1e-6) missing.push({ t: r.t, q: need, d: r.d });
  }
  return { lots, outs, missing };
}
