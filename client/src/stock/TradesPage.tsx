// TradesPage: what a person's own trades left after tax, trade by trade and in total, next to the same money in the S&P 500 and to
// holding longer. A broker's file is read here in the browser. Nothing on this page is saved or uploaded.
// Prices are the owner's only, as on the stock page: another account sees the tax and not the comparison.
import { useEffect, useId, useMemo, useRef, useState, type PointerEvent as Press, type ReactNode } from "react";
import { STATES, STATE_RATES_AS_OF } from "@/lib/stateTax";
import { etParts } from "../bot/chart/scales";
import { dollars, num } from "./plan";
import { adds, billsFor, compare, dayNo, forSellingEarly, isoOf, longFrom, lotOf, NO_TRADE, RATES_YEAR, STATUSES, yearOf, type Compared, type Filer, type Lot, type Outcome, type Prices, type Sale, type TradeField } from "./trades";
import { change, openFiles, useKept, useTrades, type Trades } from "./useTrades";
import "./stock.css";

const signed = (v: number): string => (Math.round(v) === 0 ? "$0" : `${v < 0 ? "−" : "+"}${dollars(Math.abs(v))}`);
const plain = (v: number): string => (Math.round(v) < 0 ? `−${dollars(-v)}` : dollars(Math.abs(v)));
const tone = (v: number): string => (Math.round(v) < 0 ? "sp-down" : Math.round(v) > 0 ? "sp-up" : "");
const date = (d: number, year = false): string => new Date(d * 86_400_000).toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric", ...(year ? { year: "numeric" } : {}) }).replace(" ", "\u00a0");
const count = (n: number, one: string, many = `${one}s`): string => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
const shares = (q: number): string => `${q.toLocaleString("en-US", { maximumFractionDigits: 3 })} ${q === 1 ? "share" : "shares"}`;
const list = (x: readonly string[]): string => (x.length < 2 ? x.join("") : `${x.slice(0, -1).join(", ")} and ${x[x.length - 1]}`);

/** No prices: every sale at what was typed, and nothing said about what is still held. */
const blind = (today: number): Prices => ({ today, at: () => null, paid: () => [] });

export default function TradesPage({ isOwner, authenticated }: { isOwner: boolean; authenticated: boolean }) {
  const k = useKept(), today = dayNo(etParts(Math.floor(Date.now() / 1000)).date), t = useTrades(isOwner, today);
  useEffect(() => { if (!authenticated) change.forget(); }, [authenticated]); // the next person on this computer starts empty
  const [adding, setAdding] = useState(false), [problem, setProblem] = useState<string | null>(null);
  const who = useMemo<Filer>(() => ({ status: k.who.status, pay: num(k.who.pay) ?? 0, state: Math.min(20, num(k.who.state) ?? 0) }), [k.who]);
  const made = useMemo(() => compare(t.lots, t.outs, who, t.prices ?? blind(today)), [t.lots, t.outs, t.prices, who, today]);
  const filled = k.example || k.files.length > 0 || k.typed.length > 0;
  const open = async (files: FileList | null) => { if (!files?.length) return; setProblem(await openFiles([...files])); };
  const acts = (
    <div className="sp-acts">
      <label className="sp-btn">Open a broker’s file<input type="file" accept=".csv,text/csv" multiple onChange={(e) => { void open(e.target.files).then(() => { e.target.value = ""; }); }} /></label>
      <button type="button" className="sp-btn" aria-expanded={adding} onClick={() => setAdding(!adding)}>Type a trade</button>
      {filled ? <button type="button" className="sp-link" onClick={() => { change.clear(); setProblem(null); setAdding(false); }}>{k.example ? "Close the example" : "Clear all"}</button>
        : isOwner && <button type="button" className="sp-link" onClick={() => { change.example(); setAdding(false); setProblem(null); }}>See an example</button>}
    </div>
  );
  return (
    <div className="sp-page">
      <div className="sp-in sp-own">
        <p className="sp-id">{k.example ? "Example: made-up trades at real prices" : filled ? [k.files.length && count(k.files.length, "file"), count(t.lots.length, "purchase")].filter(Boolean).join(", ") : "My trades"}</p>
        <Head c={made} t={t} who={who} isOwner={isOwner} filled={filled} />
        {acts}
        {problem && <p className="sp-warnline" role="alert">{problem}</p>}
        {adding && <Add today={today} close={() => setAdding(false)} />}
        {filled ? <><Checks t={t} />{made && <Results c={made} t={t} who={who} />}</> : <Start isOwner={isOwner} />}
      </div>
    </div>
  );
}

function Head({ c, t, who, isOwner, filled }: { c: Compared | null; t: Trades; who: Filer; isOwner: boolean; filled: boolean }) {
  if (!filled) return <><h1>What did your trades leave you?</h1><p className="sp-lead">See each trade after tax, the tax for the whole year{isOwner ? ", and what the same money would have made in the S&P 500" : ""}.</p></>;
  if (!c) return <h1 role="status">{t.loading ? "Reading the prices" : t.failed ? "The prices didn’t load" : "No trades to show yet"}</h1>;
  const status = STATUSES.find(([s]) => s === who.status)![1].toLowerCase(), basis = `Worked out for ${dollars(who.pay)} of pay a year, ${status === "head of household" ? "as head of household" : status}, ${who.state ? `${who.state}% state tax` : "no state tax"}. You can change these below.`;
  if (!t.prices) {
    const y = Math.max(...c.bills.keys()), b = c.bills.get(y);
    return <><h1>{b && Number.isFinite(y) ? (b.total < 0 ? `Your ${y} losses cut your tax by about ${dollars(-b.total)}` : `About ${dollars(b.total)} of tax on your ${y} sales`) : "Nothing sold yet, so no tax yet"}</h1><p className="sp-lead">{basis}</p></>;
  }
  const gap = c.did.after - c.index.after;
  return (
    <>
      <h1>{Math.abs(gap) < 25 ? "After tax, you matched the S&P 500" : `After tax, you’re ${dollars(Math.abs(gap))} ${gap < 0 ? "behind" : "ahead of"} the S&P 500`}</h1>
      <p className="sp-lead">The same money on the same days since {date(c.first, true)}. {basis}</p>
    </>
  );
}

function Start({ isOwner }: { isOwner: boolean }) {
  return (
    <div className="sp-two sp-how">
      <section><h2>From Robinhood</h2><p>Open Account, then Reports and statements, then Reports. Make a new report for the dates you want and download the CSV file.</p></section>
      <section><h2>From Schwab</h2><p>Open Accounts, then Transaction history. Pick the dates, press Export and choose CSV.</p></section>
      <p className="sp-src">The file is read here in your browser. Nothing is uploaded or saved, and it’s gone when you close or reload the page. {isOwner ? "Only the stock symbols are sent, to get their prices. " : ""}It covers shares in a taxable account. Trades in a retirement account aren’t taxed when you sell, so leave those out.</p>
    </div>
  );
}

const TRADE_BOXES: ReadonlyArray<readonly [TradeField, string]> = [["t", "Stock"], ["q", "Shares"], ["b", "Bought on"], ["bp", "Paid a share, $"], ["s", "Sold on"], ["sp", "Sold a share for, $"]];
function Add({ today, close }: { today: number; close: () => void }) {
  const [f, setF] = useState(NO_TRADE), [own, setOwn] = useState(false), [ask, setAsk] = useState<string | null>(null), [added, setAdded] = useState<string | null>(null), first = useRef<HTMLInputElement>(null);
  useEffect(() => { first.current?.focus(); }, []);
  const put = () => {
    const r = lotOf(f, own, today, num, `t${Date.now()}-${Math.round(performance.now())}`);
    if ("ask" in r) { setAsk(r.ask); setAdded(null); return; }
    change.add(r.lot); setAsk(null); setAdded(`Added ${r.lot.t}.`); setF(NO_TRADE); first.current?.focus();
  };
  return (
    <form className="sp-add" noValidate onSubmit={(e) => { e.preventDefault(); put(); }} aria-label="Type a trade">
      <div className="sp-boxes">{TRADE_BOXES.map(([k, l], i) => (own && (k === "s" || k === "sp") ? null : (
        <label key={k} className="sp-box"><span>{l}</span><input ref={i ? undefined : first} value={f[k]} type={k === "b" || k === "s" ? "date" : "text"} max={k === "b" || k === "s" ? isoOf(today) : undefined} inputMode={k === "t" ? "text" : k === "b" || k === "s" ? undefined : "decimal"} autoComplete="off" autoCapitalize={k === "t" ? "characters" : undefined} spellCheck={false}
          onChange={(e) => { const v = e.target.value; setF((o) => ({ ...o, [k]: k === "t" ? v.toUpperCase() : v })); setAsk(null); }} /></label>)))}</div>
      <label className="sp-tick"><input type="checkbox" checked={own} onChange={(e) => { setOwn(e.target.checked); setAsk(null); }} /><span>I still own it</span></label>
      {(ask || added) && <p className={ask ? "sp-warnline" : "sp-lead"} role={ask ? "alert" : "status"}>{ask ?? added}</p>}
      <div className="sp-acts"><button className="sp-btn">Add it</button><button type="button" className="sp-link" onClick={close}>Done</button></div>
    </form>
  );
}

/** Anything about the trades themselves that changes how far to trust the numbers. */
function Checks({ t }: { t: Trades }) {
  const say: ReactNode[] = [];
  if (t.missing.length) say.push(`${count(t.missing.length, "sale")} left out, because the purchase isn’t in the file: ${list([...new Set(t.missing.map((m) => m.t))].slice(0, 6))}. Open an older file too, and ${t.missing.length === 1 ? "it’s" : "they’re"} matched.`);
  if (t.options) say.push(`${count(t.options, "option trade")} left out. This page covers shares for now.`);
  if (t.moved) say.push(`${count(t.moved, "row")} moved shares in or out without a price, so ${t.moved === 1 ? "it isn’t" : "they aren’t"} counted.`);
  for (const o of t.off.slice(0, 3)) say.push(`${o.t} on ${date(o.d, true)}: the price given is $${o.typed.toFixed(2)}, and it closed near $${o.market.toFixed(2)} that day. Check it.`);
  if (t.split.length) say.push(`${list(t.split)} split its shares since, so those trades are counted in today’s shares, without dividends.`);
  if (t.broken.length && !t.failed) say.push(<>The prices of {list(t.broken.slice(0, 6))} didn’t load, so those trades stay as you made them. <button type="button" className="sp-link" onClick={t.retry}>Try again</button></>);
  if (t.unpriced.length && !t.failed) say.push(`No price history for ${list(t.unpriced.slice(0, 6))}. Those trades stay as you made them, and shares you still own count at what you paid.`);
  if (t.since !== null) say.push(`Our S&P 500 prices start on ${date(t.since, true)}, after your first trade, so there is no comparison.`);
  if (t.failed) say.push(<>The S&P 500’s prices didn’t load, so there is no comparison yet. <button type="button" className="sp-link" onClick={t.retry}>Try again</button></>);
  if (t.loading && t.lots.length) say.push(`Reading prices for the comparison: ${t.loading.done} of ${t.loading.of}.`);
  return say.length ? <ul className="sp-checks" role="status">{say.map((s, i) => <li key={i}>{s}</li>)}</ul> : null;
}

function Results({ c, t, who }: { c: Compared; t: Trades; who: Filer }) {
  const years = [...new Set(c.did.sales.map((x) => yearOf(x.s)))].sort((a, b) => b - a), [picked, setPicked] = useState<number | null>(null), y = picked !== null && years.includes(picked) ? picked : years[0];
  return (
    <>
      {t.prices && <Versus c={c} />}
      <div className="sp-two sp-taxed">
        <div>
          {years.length > 0 ? <Sold c={c} t={t} who={who} y={y} years={years} pick={setPicked} /> : <section><h2>Sold</h2><p className="sp-lead">Nothing sold yet, so there is no tax on sales.</p></section>}
          {c.did.open.length > 0 && <Still c={c} t={t} />}
        </div>
        <Tax c={c} who={who} y={y ?? yearOf(t.prices?.today ?? c.first)} />
      </div>
      <Assumes t={t} full={!!t.prices} />
    </>
  );
}

function Versus({ c }: { c: Compared }) {
  const early = c.did.sales.some((x) => !x.long), rows: Array<[string, Outcome, string]> = [["What you did", c.did, "you"]];
  if (c.did.n) rows.push(["Never sold", c.never, ""]);
  if (early) rows.push(["Held each a year and a day", c.year, ""]);
  rows.push(["S&P 500 instead", c.index, "index"]);
  const most = Math.max(1, ...rows.map((r) => Math.abs(r[1].after))), never = c.never.after - c.did.after, wait = early ? c.year.after - c.did.after : -Infinity;
  const more = (v: number) => <b className={v < 0 ? "sp-down" : "sp-up"}>{dollars(Math.abs(v))} {v < 0 ? "less" : "more"}</b>;
  return (
    <>
      <div className="sp-two sp-versus">
        <section><h2>Your account and the S&P 500</h2><p className="sp-src">Value before tax. {dollars(c.did.put)} went in{c.did.took > 0 ? ` and ${dollars(c.did.took)} came out` : ""}.</p><Lines c={c} /></section>
        <section><h2>Left after tax</h2><p className="sp-src">Profit if everything were sold today.</p>
          <ul className="sp-ways">{rows.map(([name, o, cls]) => (
            <li key={name}><p><span>{name}</span><b className={tone(o.after)}>{signed(o.after)}</b></p><i aria-hidden><i className={cls} style={{ width: `${(Math.abs(o.after) / most) * 100}%` }} /></i>
              <small>{signed(o.before)} before tax, {o.tax < 0 ? `${dollars(-o.tax)} of tax saved` : `${dollars(o.tax)} tax`}{cls === "index" ? "" : o === c.never && o.n ? `, ${count(o.n, "sale")} to take money out` : `, ${o.n ? count(o.n, "sale") : "no sales"}`}</small></li>))}</ul>
        </section>
      </div>
      {c.did.n > 0 && <p className="sp-say sp-hind">{Math.abs(never) < 25 && Math.abs(wait) < 25 ? "Holding longer would have left you about the same." : never >= wait && never > 0 ? <>Never selling would have left you {more(never)}.</>
        : wait > 0 ? <>Holding each trade for a year and a day would have left you {more(wait)}.</> : <>Your selling paid off: never selling would have left you {more(never)}.</>}</p>}
      <p className="sp-src">This looks back, with prices nobody knew at the time. It isn’t a forecast or advice.</p>
    </>
  );
}

const H = 300, TOP = 16, FOOT = 30, SIDE = 70;
function Lines({ c }: { c: Compared }) {
  const box = useRef<HTMLDivElement>(null), [w, setW] = useState(0), [at, setAt] = useState<number | null>(null), id = useId().replace(/:/g, "");
  useEffect(() => { const el = box.current; if (!el) return; const ro = new ResizeObserver(() => setW(el.clientWidth)); ro.observe(el); setW(el.clientWidth); return () => ro.disconnect(); }, []);
  const you = c.did.line, idx = c.index.line, n = you.length - 1, all = [...you, ...idx].map((p) => p[1]), hi = Math.max(...all, 1), low = Math.min(...all), lo = Math.max(0, low - (hi - low) * 0.15), iw = Math.max(1, w - SIDE);
  const X = (d: number) => ((d - you[0][0]) / Math.max(1, you[n][0] - you[0][0])) * iw, Y = (v: number) => TOP + (1 - (v - lo) / (hi - lo || 1)) * (H - TOP - FOOT);
  const path = (l: Array<[number, number]>) => l.map(([d, v], i) => `${i ? "L" : "M"}${X(d).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const step = [50, 100, 250, 500, 1000, 2500, 5000, 1e4, 25e3, 5e4, 1e5, 25e4, 5e5, 1e6].find((s) => (hi - lo) / s <= 4.5) ?? hi / 4, grid = Array.from({ length: 8 }, (_, i) => (Math.floor(lo / step) + 1 + i) * step).filter((v) => v < hi);
  const i = at ?? n, mid = (Y(you[n][1]) + Y(idx[n][1])) / 2, close = Math.abs(Y(you[n][1]) - Y(idx[n][1])) < 18, above = you[n][1] >= idx[n][1] ? -1 : 1, ly = close ? mid + above * 9 : Y(you[n][1]), li = close ? mid - above * 9 : Y(idx[n][1]);
  const move = (e: Press<SVGSVGElement>) => { const b = e.currentTarget.getBoundingClientRect(), d = you[0][0] + ((e.clientX - b.left) / iw) * (you[n][0] - you[0][0]); let k = 0; while (k < n && you[k + 1][0] <= d) k++; setAt(Math.min(n, k)); };
  return (
    <div ref={box} className="sp-pic">
      <p className="sp-src" aria-hidden><b>{at === null ? "Today" : date(you[i][0], true)}</b> <span className="sp-you">You {dollars(you[i][1])}</span> <span>S&P 500 {dollars(idx[i][1])}</span></p>
      {w > 0 && (
        <svg width={w} height={H} role="img" aria-label={`Before tax, your account ends at ${dollars(you[n][1])} and the S&P 500 version at ${dollars(idx[n][1])}`} onPointerDown={move} onPointerMove={move} onPointerLeave={() => setAt(null)}>
          <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--accent)" stopOpacity=".16" /><stop offset="1" stopColor="var(--accent)" stopOpacity="0" /></linearGradient></defs>
          {grid.map((v) => <g key={v}><line x2={iw} y1={Y(v)} y2={Y(v)} stroke="var(--sp-line)" />{Math.min(Math.abs(Y(v) - ly), Math.abs(Y(v) - li)) > 15 && <text x={iw + 10} y={Y(v) + 4}>{dollars(v)}</text>}</g>)}
          <path d={`${path(you)}L${X(you[n][0])} ${H - FOOT}L0 ${H - FOOT}z`} fill={`url(#${id})`} />
          <path d={path(idx)} fill="none" stroke="var(--sp-quiet)" strokeWidth="1.5" strokeDasharray="4 4" strokeLinejoin="round" /><path d={path(you)} fill="none" stroke="var(--accent)" strokeWidth="1.75" strokeLinejoin="round" />
          <text x={iw + 10} y={ly + 4} style={{ fill: "var(--accent)" }}>You</text><text x={iw + 10} y={li + 4} style={{ fill: "var(--text-primary)" }}>S&P 500</text>
          {at !== null && <><line x1={X(you[i][0])} x2={X(you[i][0])} y1={TOP} y2={H - FOOT} stroke="var(--sp-line2)" /><circle cx={X(you[i][0])} cy={Y(idx[i][1])} r="3.5" fill="var(--sp-quiet)" /><circle cx={X(you[i][0])} cy={Y(you[i][1])} r="4" fill="var(--accent)" /></>}
          <text y={H - 6}>{date(you[0][0], true)}</text><text x={iw} y={H - 6} textAnchor="end">Today</text>
        </svg>
      )}
    </div>
  );
}

const FEW = 12;
function Sold({ c, t, who, y, years, pick }: { c: Compared; t: Trades; who: Filer; y: number; years: number[]; pick: (y: number) => void }) {
  const [open, setOpen] = useState<string | null>(null), [all, setAll] = useState(false), sales = c.did.sales.filter((x) => yearOf(x.s) === y).sort((a, b) => b.s - a.s || a.b - b.b), typed = new Set(useKept().typed.map((l) => l.id));
  return (
    <section>
      <h2>{years.length > 1 ? "Sold" : `Sold in ${y}`}</h2>
      {years.length > 1 && <div className="sp-kinds" role="group" aria-label="Year">{years.map((v) => <button key={v} type="button" aria-pressed={v === y} onClick={() => { pick(v); setAll(false); setOpen(null); }}>{v}</button>)}</div>}
      <p className="sp-src">Tax is what the trade adds to the year’s bill. A minus means that the loss took something off.</p>
      <div className="sp-sales"><div className="sp-salehead" aria-hidden><span>Stock</span><span>Held</span><span>Made</span><span>Tax</span><span>You keep</span></div>
        {(all ? sales : sales.slice(0, FEW)).map((x) => {
          const key = `${x.id}-${x.s}`, tax = adds(x, c, who), on = open === key;
          return (
            <div key={key} className="sp-sale">
              <button type="button" aria-expanded={on} onClick={() => setOpen(on ? null : key)}>
                <span><b>{x.t}</b><small>{shares(x.q)}, {date(x.b, yearOf(x.b) !== y)} to {date(x.s)}</small></span>
                <span><i>{count(x.s - x.b, "day")}</i><small>{x.long ? "long-term" : "short-term"}</small></span>
                <span className={tone(x.made)}>{signed(x.made)}</span><span>{plain(tax)}<em> tax</em></span><span className={tone(x.made - tax)}>{signed(x.made - tax)}</span>
              </button>
              {on && <div className="sp-saleinfo">{about(x, c, t, who).map((s, i) => <p key={i}>{s}</p>)}{typed.has(x.id) && <button type="button" className="sp-link" onClick={() => change.drop(x.id)}>Remove this trade</button>}</div>}
            </div>
          );
        })}</div>
      {sales.length > FEW && !all && <button type="button" className="sp-link" onClick={() => setAll(true)}>Show all {sales.length}</button>}
    </section>
  );
}

/** One sale in words: how it was taxed, and what holding it, or the index, would have made of the same money. */
function about(x: Sale, c: Compared, t: Trades, who: Filer): string[] {
  const from = longFrom(x.b - x.tack), days = from - x.s, out: string[] = [];
  out.push(x.long ? `Held more than a year${x.tack ? ", counting the shares sold before it" : ""}, so ${x.made < 0 ? "this is a long-term loss" : "the lower long-term rate applies"}.` : x.made < 0 ? "Held a year or less, so this is a short-term loss." : days <= 60 ? `Sold ${count(days, "day")} before the lower long-term rate.` : "Held a year or less, so the gain is taxed like pay.");
  if (x.wash > 0) {
    const r = [...c.did.sales, ...c.did.open].find((l) => l.id === x.into), k = r ? r.b - x.s : 0;
    out.push(`${dollars(x.wash)} of this loss can’t count yet, because you bought ${x.t} again ${k === 0 ? "the same day" : k > 0 ? `${count(k, "day")} later` : `${count(-k, "day")} before`}. It is added to the cost of those shares.`);
  } else if (Math.abs(x.gain - x.made) > 1) out.push(`${dollars(x.made - x.gain)} of an earlier loss moved into these shares, so only ${signed(x.gain)} counts for tax.`);
  const p = t.prices;
  if (!p) return out;
  const net = (d: number, at: number) => { const g = x.q * (at - x.bp); return g - billsFor([{ ...x, s: d, sp: at, made: g, gain: g, long: d >= longFrom(x.b), wash: 0, into: null, tack: 0 }], [], who).get(yearOf(d))!.total; };
  const did = net(x.s, x.sp), then = Math.min(p.today, Math.max(x.s, longFrom(x.b))), at = p.at(x.t, x.long ? p.today : then);
  if (at !== null && !(x.long && x.s >= p.today)) {
    const v = net(x.long ? p.today : then, at) - did;
    out.push(`${x.long || then === p.today ? "Keeping it until today" : `Selling on ${date(then, true)}, a year and a day in,`} would have left ${dollars(Math.abs(v))} ${v < 0 ? "less" : "more"} after tax.`);
  }
  const a = p.at("SPY", x.b), b = p.at("SPY", x.s);
  if (a && b) out.push(`The same ${dollars(x.q * x.bp)} in the S&P 500 over those days: ${signed(x.q * x.bp * (b / a - 1))} before tax.`);
  return out;
}

function Still({ c, t }: { c: Compared; t: Trades }) {
  const p = t.prices, typed = new Set(useKept().typed.map((l) => l.id)), [all, setAll] = useState(false), rows = c.did.open;
  const row = (l: Lot) => {
    const now = p?.at(l.t, p.today), g = now ? l.q * (now - l.bp) : null, from = longFrom(l.b), today = p?.today ?? dayNo(new Date().toISOString().slice(0, 10));
    return <li key={l.id}><span><b>{l.t}</b><small>{shares(l.q)}, bought {date(l.b, true)}</small></span><span>{g !== null && <b className={tone(g)}>{signed(g)} so far</b>}<small>{from <= today ? "Long-term now" : `Long-term from ${date(from, true)}`}</small></span>{typed.has(l.id) && <button type="button" className="sp-link" onClick={() => change.drop(l.id)}>Remove</button>}</li>;
  };
  return <section className="sp-still"><h2>Still own</h2><ul>{(all ? rows : rows.slice(0, FEW)).map(row)}</ul>{rows.length > FEW && !all && <button type="button" className="sp-link" onClick={() => setAll(true)}>Show all {rows.length}</button>}</section>;
}

function Tax({ c, who, y }: { c: Compared; who: Filer; y: number }) {
  const k = useKept(), b = c.bills.get(y), early = forSellingEarly(y, c, who), [math, setMath] = useState(false);
  const line = (l: string, v: string) => <div key={l}><dt>{l}</dt><dd>{v}</dd></div>, left = b ? b.carry.short + b.carry.long : 0;
  return (
    <section className="sp-tax">
      <h2>Tax on {y} sales</h2>
      {b && <>
        <p className="sp-big">{plain(b.total)}</p>
        <p className="sp-lead">{b.total < 0 ? "Your losses take this much off the tax on your pay." : early > 1 ? `${dollars(early)} of it is there because winners were sold within a year.` : "On top of the tax on your pay."}</p>
        <dl className="sp-kv">{[line("Held a year or less", signed(b.shortGain)), line("Held longer", signed(b.longGain)), ...(b.dividends ? [line("Dividends", dollars(b.dividends))] : []), ...(b.carriedIn ? [line("Loss from earlier years", dollars(b.carriedIn))] : []), ...(b.wash ? [line("Loss that waits (wash sales)", dollars(b.wash))] : [])]}
          {math && [line("Federal, taxed like pay", plain(b.pay)), line("Federal, long-term and dividends", plain(b.long)), line("Investment surtax, 3.8%", plain(b.surtax)), line("State", plain(b.state)), line("Loss taken off your pay", dollars(b.used)), line(`Loss left for ${y + 1}`, dollars(left))]}</dl>
        <button type="button" className="sp-link" aria-expanded={math} onClick={() => setMath(!math)}>{math ? "Hide the math" : "See the math"}</button>
      </>}
      <div className="sp-boxes">
        <label className="sp-box"><span>Yearly pay, $</span><input value={k.who.pay} inputMode="decimal" autoComplete="off" onChange={(e) => change.who({ pay: e.target.value })} onFocus={(e) => e.target.select()} /></label>
        <label className="sp-box"><span>State tax, %</span><input value={k.who.state} inputMode="decimal" autoComplete="off" onChange={(e) => change.who({ state: e.target.value })} onFocus={(e) => e.target.select()} /></label>
        <label className="sp-box"><span>You file as</span><select value={k.who.status} onChange={(e) => change.who({ status: e.target.value as Filer["status"] })}>{STATUSES.map(([s, l]) => <option key={s} value={s}>{l}</option>)}</select></label>
        <label className="sp-box"><span>Top rate in your state</span><select value="" onChange={(e) => { if (e.target.value) change.who({ state: e.target.value }); }}><option value="">Look it up</option>{STATES.map((s) => <option key={s.code} value={String(s.rate)}>{`${s.name}, ${s.rate}%`}</option>)}</select></label>
      </div>
      <p className="sp-src">State rates are the top ones as of {STATE_RATES_AS_OF}. Most people pay less, so type yours if you know it.</p>
    </section>
  );
}

function Assumes({ t, full }: { t: Trades; full: boolean }) {
  return (
    <section className="sp-assume">
      <h2>What this assumes</h2>
      <ul>
        <li><b>Tax.</b> {RATES_YEAR} federal rates for every year, with the same pay each year. A loss takes up to $3,000 a year off your pay ($1,500 if you’re married and file separately), and the rest waits for later years. Shares you bought first count as sold first.</li>
        <li><b>Wash sales.</b> A loss doesn’t count yet when you buy the same stock within 30 days before or after the sale. This checks every trade here together, while a broker checks only its own.</li>
        {full && <><li><b>S&P 500.</b> The SPY fund at its closing price. It gets the same dollars on the days your trades needed new money, and money you took out comes out of it too. {t.dividends ? "Its dividends buy more of it. Yours wait as cash, and tax on both is counted." : "Dividends aren’t counted on either side, because they didn’t load."}</li>
        <li><b>Never sold, and held a year and a day.</b> The same purchases, as far as the money reaches: what was not sold can’t pay for the next one. Every version is taxed as if all of it were sold today. Money from a sale earns nothing until you use it.</li></>}
        <li><b>Left out.</b> Options, trades in retirement accounts{full ? ", and money in the account that no trade here used" : ""}. An estimate to plan with, not tax advice or a tax return.</li>
      </ul>
      <p className="sp-src">{full && t.asOf ? `Prices to ${date(dayNo(t.asOf), true)}. ` : ""}Nothing on this page is saved or uploaded. It’s gone when you close or reload it.</p>
    </section>
  );
}
