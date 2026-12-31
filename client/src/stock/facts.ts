// facts: everything the stock page says, worked out by fixed rules from records with a named source.
// No React and no requests here, so each rule has a test (facts.test.ts).
//
// What this page never says: a pick, a score or a direction. The rule-made "Buy puts" style call in
// /api/analyze has not passed the repo's research gates, so nothing here reads `recommendation`,
// `top_spreads`, `gex` or any "signal" text from it. Option prices are described as what traders pay for.
import type { AnalyzeData } from "@/pages/analyze";
import type { PlantReactorStatus } from "@/lib/nrcReactorStatus";
import type { CompanyFact } from "@/lib/fundamentalsView";

// ── dates and numbers ───────────────────────────────────────────────────────
const MINUS = "\u2212";
const DAY = 86_400_000;
export const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** "Dec 29", with the year when the day is most of a year away or more. Takes a day ("2026-12-29") or a full time. */
export function dayWords(iso: string | null | undefined, nowMs: number): string {
  if (!iso) return "";
  const whole = iso.length === 10;
  const t = Date.parse(whole ? `${iso}T12:00:00Z` : iso);
  if (!Number.isFinite(t)) return "";
  const zone = whole ? "UTC" : "America/New_York";
  const same = Math.abs(t - nowMs) < 300 * DAY;
  return new Intl.DateTimeFormat("en-US", { timeZone: zone, month: "short", day: "numeric", ...(same ? {} : { year: "numeric" }) }).format(t);
}
export const daysUntil = (iso: string, nowMs: number): number => Math.round((Date.parse(`${iso.slice(0, 10)}T12:00:00Z`) - nowMs) / DAY);

export function money(v: number | null | undefined): string {
  if (!isNum(v)) return "";
  return `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}
export function signedPct(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return "";
  const r = Number(v.toFixed(digits));
  return `${r > 0 ? "+" : r < 0 ? MINUS : ""}${Math.abs(r).toFixed(digits)}%`;
}

/** "Constellation Energy Corporation" reads as "Constellation Energy". */
export function shortCompany(name: string | null | undefined, ticker: string): string {
  if (!name || name.toUpperCase() === ticker) return "";
  if (/^The \S+ (Company|Corporation)$/.test(name)) return name.slice(4); // "The Southern Company": without its last word it is no name
  const plain = name === name.toUpperCase() && name.length > 5
    ? name.toLowerCase().replace(/(^|[\s&-])([a-z])/g, (_, a: string, b: string) => a + b.toUpperCase()) : name;
  return plain.replace(/,?\s+(Inc\.?|Incorporated|Corp\.?|Corporation|Co\.?|Company|Ltd\.?|Limited|PLC|N\.V\.|S\.A\.)$/i, "").trim();
}

// ── sites ───────────────────────────────────────────────────────────────────
export interface GraphNode { id: string; type: string; label: string; attrs: Record<string, unknown> }
export interface GraphEdge { type: string; from: string; to: string; source: string; first_seen: string | null; last_seen: string | null; attrs: Record<string, unknown> }
export interface GraphReply { warming_up?: boolean; built_at?: string; entity?: string; nodes?: GraphNode[]; edges?: GraphEdge[]; error?: string }

/** a company's name where its record holds one; the record's label is only its symbol */
export const nameOf = (g: GraphReply | undefined, t: string, seen: string | null | undefined) => {
  const a = g?.nodes?.find((x) => x.id === `company:${t}`)?.attrs, n = a?.name ?? a?.parent;
  return shortCompany(typeof n === "string" ? n : seen, t);
};

export interface UnitPower { name: string; power: number | null; /** the NRC's own name for it */ nrc?: string }
export interface Site {
  id: string; name: string; kind: string; mw: number | null; lat: number; lon: number;
  owner: string; units: UnitPower[]; warning: SiteWarning | null;
}
export interface SiteWarning { event: string; ends: string | null }

const FUEL: Record<string, string> = {
  nuclear: "Nuclear", gas: "Natural gas", coal: "Coal", hydro: "Hydro", solar: "Solar", wind: "Wind", oil: "Oil", other: "Other",
};
/** Registry names carry "Generating Station", "Nuclear Power Plant" and the like: the map and the list don't need them. */
export function siteName(label: string, nuclear = false): string {
  const s = label.replace(/\s*\([^)]*\)\s*$/, "")
    .replace(/\s+(Nuclear Power Plant|Nuclear Generating Station|Nuclear Station|Nuclear Facility|Generation Station|Generating Station|Power Station|Power Plant|Nuclear)$/i, "")
    .replace(/^PSEG\s+/, "").replace(/^TalenEnergy\s+/, "").trim();
  // reactors named after people go by the surname: "R E Ginna", "James A Fitzpatrick"
  return (nuclear ? s.replace(/^(?:[A-Z] ){1,3}(?=[A-Z][a-z])|^[A-Z][a-z]+ [A-Z] (?=[A-Z][a-z])/, "") : s) || label;
}

/** The registry still names FirstEnergy as the owner of the three plants it handed over in 2020
 *  (Vistra has run them since 2024). Until the registry is corrected they are not shown as FirstEnergy's. */
const NO_LONGER = new Set(["FE|FirstEnergy Nuclear Operating Company"]);
export const stillRuns = (ticker: string, owner: string): boolean => !NO_LONGER.has(`${ticker}|${owner}`);

export interface AlertPlants { event: string; ends?: string | null; plants: Array<{ name: string; operator: string }> }

/** The sites this company runs, with today's reactor power and any warning over each. */
export function sitesOf(ticker: string, graph: GraphReply | undefined, reactors: readonly PlantReactorStatus[], alerts: readonly AlertPlants[]): Site[] {
  const byIdx = new Map(reactors.map((p) => [p.idx, p]));
  const warnings = new Map<string, SiteWarning>();
  for (const a of alerts) for (const p of a.plants) {
    const k = `${p.name}|${p.operator}`;
    if (!warnings.has(k)) warnings.set(k, { event: a.event, ends: a.ends ?? null });
  }
  const runs = new Set((graph?.edges ?? []).filter((e) => e.type === "operates" && e.from === `company:${ticker}`).map((e) => e.to));
  const out: Site[] = [];
  for (const n of graph?.nodes ?? []) {
    const a = n.attrs;
    if (n.type !== "facility" || !runs.has(n.id) || !isNum(a.lat) || !isNum(a.lon)) continue;
    const owner = String(a.owner ?? a.operator ?? "");
    if (!stillRuns(ticker, owner)) continue;
    const idx = /^facility:plant:(\d+)$/.exec(n.id)?.[1];
    const plant = idx === undefined ? undefined : byIdx.get(Number(idx));
    out.push({
      id: n.id, name: siteName(n.label, a.fuel === "nuclear"), lat: a.lat, lon: a.lon, owner,
      kind: a.kind === "plant" ? FUEL[String(a.fuel)] ?? "Power plant" : sentence(String(a.category ?? "site")),
      mw: isNum(a.capacity_mw) ? a.capacity_mw : null,
      units: (plant?.units ?? []).map((u) => ({ name: `Unit ${/(\d+)\s*$/.exec(u.unit)?.[1] ?? "1"}`, power: u.power, nrc: u.unit })),
      warning: warnings.get(`${n.label}|${owner}`) ?? null,
    });
  }
  return out.sort((x, y) => (y.mw ?? 0) - (x.mw ?? 0) || x.name.localeCompare(y.name));
}
const sentence = (s: string) => { const w = s.replace(/_/g, " "); return w.charAt(0).toUpperCase() + w.slice(1); };

export const isDown = (u: UnitPower) => u.power !== null && u.power <= 5;
export const isLow = (u: UnitPower) => u.power !== null && u.power > 5 && u.power < 95;
export type SiteTone = "full" | "low" | "down" | "plain";
export function toneOf(s: Site): SiteTone {
  if (!s.units.length) return "plain";
  return s.units.some(isDown) ? "down" : s.units.some(isLow) ? "low" : "full";
}
export interface Fleet { total: number; running: number; down: Array<{ site: Site; unit: UnitPower }>; low: Array<{ site: Site; unit: UnitPower }> }
export function fleetOf(sites: readonly Site[]): Fleet {
  const all = sites.flatMap((site) => site.units.filter((u) => u.power !== null).map((unit) => ({ site, unit })));
  const down = all.filter((x) => isDown(x.unit));
  return { total: all.length, running: all.length - down.length, down, low: all.filter((x) => isLow(x.unit)) };
}
/** "33 nuclear plants" and so on, biggest first: "6 nuclear, 26 natural gas, 27 hydro". */
export function kindCounts(sites: readonly Site[]): Array<{ kind: string; n: number; mw: number }> {
  const m = new Map<string, { kind: string; n: number; mw: number }>();
  for (const s of sites) { const r = m.get(s.kind) ?? { kind: s.kind, n: 0, mw: 0 }; r.n++; r.mw += s.mw ?? 0; m.set(s.kind, r); }
  return [...m.values()].sort((a, b) => b.mw - a.mw || b.n - a.n);
}

// ── insiders ────────────────────────────────────────────────────────────────
export interface InsiderFiling {
  accession: string; filedAt: string | null; indexUrl: string; issuerTradingSymbol: string | null;
  owners: Array<{ name: string; isDirector: boolean; isOfficer: boolean; officerTitle: string | null; isTenPercentOwner: boolean }>;
  transactions: Array<{ table: string; kind: string; shares: number | null; pricePerShare: number | null; transactionDate: string | null }>;
}
export interface InsiderRow { key: string; name: string; role: string; kind: string; day: string; shares: number | null; price: number | null; url: string | null; filings: number }

const KIND_WORDS: Record<string, string> = {
  open_market_buy: "Bought", open_market_sale: "Sold", award_grant: "Given shares as pay", option_exercise: "Used stock options",
  gift: "Gave shares away", tax_withholding: "Shares kept back for tax", other: "Other change",
};
export const kindWords = (k: string): string => KIND_WORDS[k] ?? "Other change";

function roleWords(roles: readonly string[]): string {
  const officer = roles.find((r) => r.startsWith("officer"));
  if (officer) return officer.includes(":") ? sentence(officer.slice(officer.indexOf(":") + 1).trim()) : "Officer";
  if (roles.includes("director")) return "Director";
  return roles.includes("10pct_owner") ? "Owns over 10%" : "Insider";
}
/** SEC names read "SMITH JANE A": last name first. */
export function personName(sec: string): string {
  const w = sec.trim().split(/\s+/).map((x) => x.replace(/\.$/, "")).filter(Boolean);
  if (w.length < 2 || w.length > 4 || /\b(LLC|LP|INC|CORP|TRUST|FUND|PARTNERS|HOLDINGS|GROUP|CAPITAL|MANAGEMENT|LTD)\b/i.test(sec)) return sec;
  const cap = (x: string) => (x === x.toUpperCase() || x === x.toLowerCase() ? x.toLowerCase().replace(/(^|[-'])([a-z])/g, (_, a: string, b: string) => a + b.toUpperCase()) : x);
  const suffix = /^(jr|sr|ii|iii|iv)$/i.test(w[w.length - 1]) ? w.pop()! : null;
  const [last, first, ...rest] = w;
  const suf = suffix ? (/^i/i.test(suffix) ? suffix.toUpperCase() : cap(suffix)) : "";
  return [cap(first), ...rest.map((r) => (r.length === 1 ? r.toUpperCase() : cap(r))), cap(last), suf].filter(Boolean).join(" ");
}

/** One row per insider, newest first: who, their role, the last thing they reported. The shares and the
 *  price come from the newest filings feed when the filing is still in it. */
export function insidersOf(ticker: string, graph: GraphReply | undefined, latest: readonly InsiderFiling[]): InsiderRow[] {
  const people = new Map((graph?.nodes ?? []).filter((n) => n.type === "person").map((n) => [n.id, n]));
  const mine = latest.filter((f) => f.issuerTradingSymbol?.toUpperCase() === ticker);
  const rows: InsiderRow[] = [];
  for (const e of graph?.edges ?? []) {
    if (e.type !== "insider_of" || e.to !== `company:${ticker}` || !e.last_seen) continue;
    const who = people.get(e.from);
    if (!who) continue;
    const kind = String(e.attrs.last_transaction_kind ?? "other");
    const f = mine.find((x) => x.filedAt?.slice(0, 10) === e.last_seen!.slice(0, 10) && x.owners.some((o) => o.name === who.label));
    const t = f?.transactions.filter((x) => x.table === "nonDerivative" && x.kind === kind) ?? [];
    const shares = t.reduce((s, x) => s + (x.shares ?? 0), 0);
    const worth = t.reduce((s, x) => s + (x.shares ?? 0) * (x.pricePerShare ?? 0), 0);
    const cik = String(who.attrs.cik ?? "").replace(/\D/g, "");
    rows.push({
      key: e.from, name: personName(who.label), role: roleWords((e.attrs.roles as string[] | undefined) ?? []), kind, day: e.last_seen.slice(0, 10),
      shares: shares || null, price: shares && worth ? worth / shares : null, filings: Number(e.attrs.filing_count ?? 1),
      url: f?.indexUrl ?? (cik ? `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=${cik}&type=4&owner=only` : null),
    });
  }
  return rows.sort((a, b) => b.day.localeCompare(a.day) || a.name.localeCompare(b.name));
}

// ── options ─────────────────────────────────────────────────────────────────
export interface ExpectedMove { expiry: string; days: number; pct: number; low: number | null; high: number | null; iv: number }

/** What option prices allow for by each date: the usual size of move, up or down, that the price of an
 *  at-the-money option stands for (yearly volatility scaled to the days left). Not a forecast. */
export function expectedMoves(surface: AnalyzeData["vol_surface"] | null | undefined, spot: number | null | undefined): ExpectedMove[] {
  const out: ExpectedMove[] = [];
  for (const p of surface ?? []) {
    if (!isNum(p.atm_iv) || p.atm_iv < 3 || p.atm_iv > 400 || !isNum(p.days) || p.days < 1) continue;
    const pct = p.atm_iv * Math.sqrt(p.days / 365);
    out.push({ expiry: p.expiry, days: p.days, pct, iv: p.atm_iv, low: isNum(spot) ? spot * (1 - pct / 100) : null, high: isNum(spot) ? spot * (1 + pct / 100) : null });
  }
  return out.sort((a, b) => a.days - b.days);
}
/** The date to lead with: the first one after the next report, else the one nearest six weeks out. */
export function leadMove(moves: readonly ExpectedMove[], report: string | null): ExpectedMove | null {
  if (!moves.length) return null;
  const after = report ? moves.find((m) => m.expiry >= report) : undefined;
  if (after && after.days <= 75) return after;
  return moves.reduce((best, m) => (Math.abs(m.days - 42) < Math.abs(best.days - 42) ? m : best), moves[0]);
}
/** Is an option dear or cheap against how much the stock has really moved? Said plainly, with both numbers. */
export function optionsAgainstPast(iv: number | null | undefined, rv: number | null | undefined): string | null {
  if (!isNum(iv) || !isNum(rv) || rv <= 0 || iv <= 0) return null;
  const r = iv / rv;
  const word = r >= 1.15 ? "more movement than" : r <= 0.87 ? "less movement than" : "about the same movement as";
  return `Option prices allow for ${word} the stock has shown over the past 20 trading days (${iv.toFixed(0)}% a year against ${rv.toFixed(0)}%).`;
}

export function nextReport(d: AnalyzeData | undefined, nowMs: number): string | null {
  const day = d?.fundamentals?.earnings_date;
  return day && /^\d{4}-\d{2}-\d{2}$/.test(day) && daysUntil(day, nowMs) >= 0 ? day : null;
}

// ── what to know today ──────────────────────────────────────────────────────
export interface Headline { title: string; url: string; source: string; at: string }
export interface Note { key: string; text: string; source: string; url?: string; tone?: "down" | "low" | "warn" }
export interface KnowInput {
  nowMs: number; sites: readonly Site[]; reactorDay: string | null; insiders: readonly InsiderRow[];
  report: string | null; avgMove: number | null; move: ExpectedMove | null; headlines: readonly Headline[];
}
const list = (xs: string[]): string => (xs.length < 2 ? xs.join("") : xs.length === 2 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
const some = (xs: string[], max = 3): string => (xs.length <= max ? list(xs) : `${xs.slice(0, max).join(", ")} and ${xs.length - max} more`);
const unitWords = (x: { site: Site; unit: UnitPower }) => (x.site.units.length > 1 ? `${x.site.name} ${x.unit.name.replace("Unit ", "")}` : x.site.name);

/** The few things worth knowing, in a fixed order, each with its source. An empty list is an answer too. */
export function whatToKnow(k: KnowInput): Note[] {
  const out: Note[] = [];
  const fleet = fleetOf(k.sites);
  const nrc = `Nuclear Regulatory Commission${k.reactorDay ? `, ${dayWords(k.reactorDay, k.nowMs)}` : ""}`;
  if (fleet.down.length) {
    const rest = fleet.running;
    out.push({ key: "down", tone: "down", source: nrc,
      text: `${some(fleet.down.map(unitWords))} ${fleet.down.length === 1 ? "is" : "are"} at 0% power. The report doesn\u2019t say why.${rest > 0 ? ` The other ${rest === 1 ? "reactor is" : `${rest} reactors are`} running.` : ""}` });
  }
  if (fleet.low.length) out.push({ key: "low", tone: "low", source: nrc, text: `${some(fleet.low.map((x) => `${unitWords(x)} at ${Math.round(x.unit.power!)}%`))}: running, but below full power.` });

  const byEvent = new Map<string, string[]>();
  for (const s of k.sites) if (s.warning) byEvent.set(s.warning.event, [...(byEvent.get(s.warning.event) ?? []), s.name]);
  for (const [event, names] of [...byEvent].slice(0, 2)) {
    out.push({ key: `w-${event}`, tone: "warn", source: "National Weather Service, now", text: `${/^[aeiou]/i.test(event) ? "An" : "A"} ${event.toLowerCase()} covers ${some(names)}. A warning over a site isn\u2019t an outage.` });
  }

  const trades = k.insiders.filter((r) => (r.kind === "open_market_buy" || r.kind === "open_market_sale") && k.nowMs - Date.parse(r.day) <= 31 * DAY).slice(0, 2);
  for (const r of trades) {
    const n = r.shares ? ` ${Math.round(r.shares).toLocaleString("en-US")} shares` : " shares";
    out.push({ key: `i-${r.key}`, source: `SEC Form 4, ${dayWords(r.day, k.nowMs)}`, url: r.url ?? undefined,
      text: `${r.name} (${lower(r.role)}) ${r.kind === "open_market_buy" ? "bought" : "sold"}${n}${r.price ? ` at about ${money(r.price)}` : ""}.` });
  }

  if (k.report && daysUntil(k.report, k.nowMs) <= 45) {
    const d = daysUntil(k.report, k.nowMs);
    out.push({ key: "report", source: "Company calendar",
      text: `Reports results ${d === 0 ? "today" : d === 1 ? "tomorrow" : `on ${dayWords(k.report, k.nowMs)}`}.${isNum(k.avgMove) && k.avgMove > 0 ? ` It has moved ${k.avgMove.toFixed(1)}% on average after past reports.` : ""}` });
  }
  const news = k.headlines[0];
  if (news && k.nowMs - Date.parse(news.at) < 3 * DAY) out.push({ key: "news", source: `${news.source}, ${dayWords(news.at, k.nowMs)}`, url: news.url, text: news.title });
  return out.slice(0, 5);
}
const lower = (s: string) => (/^[A-Z]{2}/.test(s) ? s : s.charAt(0).toLowerCase() + s.slice(1));

// ── the company's own numbers ───────────────────────────────────────────────
export interface StatementRow { label: string; cells: Array<number | null>; unit: string }
export interface Statements { columns: Array<{ period: string; label: string }>; rows: StatementRow[]; filing: string | null }

const LINES: Array<{ label: string; tags: string[]; balance?: boolean }> = [
  { label: "Sales", tags: ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"] },
  { label: "Cost of what it sold", tags: ["CostOfRevenue"] },
  { label: "Profit before other costs", tags: ["GrossProfit"] },
  { label: "Profit from the business", tags: ["OperatingIncomeLoss"] },
  { label: "Profit after everything", tags: ["NetIncomeLoss"] },
  { label: "Cash", tags: ["CashAndCashEquivalentsAtCarryingValue"], balance: true },
  { label: "Long-term debt", tags: ["LongTermDebtNoncurrent"], balance: true },
  { label: "Everything it owns", tags: ["Assets"], balance: true },
  { label: "Everything it owes", tags: ["Liabilities"], balance: true },
  { label: "What is left for shareholders", tags: ["StockholdersEquity"], balance: true },
];

/** The last full years and the newest quarter, side by side. A balance is read at the end of the period. */
export function statementsOf(facts: readonly CompanyFact[]): Statements {
  const at = new Map(facts.map((f) => [`${f.tag}|${f.period}`, f]));
  const flow = facts.filter((f) => LINES.some((l) => !l.balance && l.tags.includes(f.tag)));
  const years = [...new Set(flow.map((f) => /^CY(\d{4})$/.exec(f.period)?.[1]).filter((y): y is string => !!y))].sort().slice(-3);
  const quarters = [...new Set(flow.map((f) => /^CY(\d{4}Q[1-4])$/.exec(f.period)?.[1]).filter((q): q is string => !!q))].sort();
  const columns = years.map((y) => ({ period: `CY${y}`, label: y }));
  const q = quarters[quarters.length - 1];
  if (q && (!years.length || q > `${years[years.length - 1]}Q4`)) columns.push({ period: `CY${q}`, label: `Q${q[5]} ${q.slice(0, 4)}` });
  const rows = LINES.map((l): StatementRow => ({
    label: l.label, unit: "USD",
    cells: columns.map((c) => {
      const p = l.balance ? (c.period.includes("Q") ? `${c.period}I` : `${c.period}Q4I`) : c.period;
      for (const t of l.tags) { const f = at.get(`${t}|${p}`); if (f) return f.val; }
      return null;
    }),
  })).filter((r) => r.cells.some((c) => c !== null));
  const newest = columns.length ? facts.find((f) => f.period === columns[columns.length - 1].period) : undefined;
  return { columns, rows, filing: newest?.filing ?? null };
}
/** The quarter after the newest one shown, once a company has had 45 days to report it: our record can lack a filing that is out.
 *  A fourth quarter is left alone, because companies report the year instead. */
export function missingQuarter(s: Statements, nowMs: number): string | null {
  const m = /^CY(\d{4})(?:Q([1-4]))?$/.exec(s.columns[s.columns.length - 1]?.period ?? "");
  if (!m) return null;
  const year = Number(m[1]) + (m[2] ? 0 : 1), q = m[2] ? Number(m[2]) + 1 : 1;
  if (q > 3) return null;
  return nowMs > Date.UTC(year, q * 3, 1) + 45 * DAY ? `Q${q} ${year}` : null;
}
/** "Sales rose 7% in 2025, and it kept 11 cents of each dollar." Only from two full years it reported. */
export function salesSentence(s: Statements): string | null {
  const sales = s.rows.find((r) => r.label === "Sales"), profit = s.rows.find((r) => r.label === "Profit after everything");
  const years = s.columns.map((c, i) => ({ ...c, i })).filter((c) => !c.period.includes("Q"));
  if (!sales || years.length < 2) return null;
  const now = years[years.length - 1], before = years[years.length - 2];
  const a = sales.cells[now.i], b = sales.cells[before.i];
  if (!isNum(a) || !isNum(b) || b <= 0 || a <= 0) return null;
  const g = (a / b - 1) * 100, p = profit?.cells[now.i];
  const move = Math.abs(g) < 0.5 ? `Sales were flat in ${now.label}` : `Sales ${g > 0 ? "rose" : "fell"} ${Math.abs(g).toFixed(0)}% in ${now.label}`;
  if (!isNum(p)) return `${move}.`;
  return p < 0 ? `${move}, and it lost money.` : `${move}, and it kept ${Math.round((p / a) * 100)} cents of each dollar.`;
}

export const TABS = [["overview", "Overview"], ["sites", "Sites"], ["options", "Options"], ["company", "Company"], ["buying", "Who\u2019s buying"], ["news", "News and filings"]] as const;
export type TabKey = (typeof TABS)[number][0];
/** Which tabs this company and this account have. No empty tabs: Sites only where sites are linked, and
 *  prices, options and headlines only for the account our market data licence covers. */
export function tabsFor(hasSites: boolean, prices: boolean): Array<(typeof TABS)[number]> {
  return TABS.filter(([k]) => (k !== "sites" || hasSites) && (k !== "options" || prices));
}
