// PlanPage: what a trade could lose, before it is placed anywhere. Everything is worked out on this page from what is typed;
// nothing is sent or kept. The price now fills the first boxes for the owner only, as on the stock page.
import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore, type PointerEvent as Press } from "react";
import { getActiveTicker, subscribeActiveTicker } from "@/lib/activeTicker";
import { afterTax, dollars, EMPTY, KINDS, num, price, sentence, span, startAt, work, type Field, type Kind, type Plan, type Typed } from "./plan";
import { lastPrice, usePrices } from "./useStock";
import { LookUp } from "./StockPage";
import "./stock.css";

export default function PlanPage({ isOwner }: { isOwner: boolean }) {
  const sym = useSyncExternalStore(subscribeActiveTicker, getActiveTicker, getActiveTicker);
  const [kind, setKind] = useState<Kind>("shares");
  const [t, setT] = useState<Typed>(EMPTY);
  const [at, setAt] = useState<number | null>(null);
  const live = usePrices(sym ? [sym] : [], isOwner), now = lastPrice(sym ? live.data?.[sym] : undefined);
  // another stock starts over; the same stock's price fills in once and is then left alone while it moves
  const filled = useRef<string | null>(null);
  useEffect(() => { filled.current = null; setT((o) => ({ ...o, ...startAt(null), premium: "", collect: "" })); setAt(null); }, [sym]);
  useEffect(() => {
    if (!sym || !now || filled.current === sym) return;
    filled.current = sym;
    setT((o) => (o.entry || o.strike ? o : { ...o, ...startAt(now) }));
  }, [sym, now]);

  const set = (k: Field) => (v: string) => setT((o) => ({ ...o, [k]: v }));
  const made = useMemo(() => work(kind, t), [kind, t]), it = sym ?? "it";
  const box = (k: Field, label: string, whole = false) => <Box label={label} value={t[k]} onChange={set(k)} whole={whole} />;

  return (
    <div className="sp-page">
      <div className="sp-in sp-top"><p className="sp-id">{sym && <><b>{sym}</b>{now !== null && <span>{price(now)} now</span>}</>}</p><LookUp hint={sym ? "Plan another stock" : "Look up a stock"} /></div>
      <div className="sp-in sp-plan">
        <section aria-label="The trade">
          <h1>{sym ? `Plan a ${sym} trade` : "Plan a trade"}</h1>
          <p className="sp-lead">Work out what you could lose before you place it at your own broker.</p>
          <div className="sp-kinds" role="group" aria-label="What you would trade">{KINDS.map(([k, l]) => <button key={k} type="button" aria-pressed={kind === k} onClick={() => setKind(k)}>{l}</button>)}</div>
          <div className="sp-boxes">
            {box("account", "Account size, $")}{box("risk", "Most to risk, %")}
            {kind === "shares" ? <>{box("entry", "Buy at, $")}{box("stop", "Get out at, $")}</>
              : <>{box("strike", kind === "put" ? "Right to sell at, $" : "Right to buy at, $")}{box("premium", "You pay a share, $")}
                {kind === "spread" && <>{box("short", "Sell the right at, $")}{box("collect", "You collect a share, $")}</>}
                {box("contracts", "Contracts of 100", true)}</>}
          </div>
          <p className="sp-src">What you type stays on this page. {kind === "shares" && now !== null ? "The exit starts 5% below the price. Change it to your own." : ""}</p>
        </section>
        <section aria-label="What could happen" className="sp-could">
          {made.ok ? <Outcome kind={kind} p={made.plan} t={t} now={now} at={at} setAt={setAt} it={it} tax={set} /> : <p className="sp-say" role="status">{made.ask}</p>}
        </section>
      </div>
    </div>
  );
}

function Box({ label, value, onChange, whole }: { label: string; value: string; onChange: (v: string) => void; whole?: boolean }) {
  return <label className="sp-box"><span>{label}</span><input value={value} inputMode={whole ? "numeric" : "decimal"} autoComplete="off" onChange={(e) => onChange(e.target.value)} onFocus={(e) => e.target.select()} /></label>;
}

function Outcome({ kind, p, t, now, at, setAt, it, tax }: { kind: Kind; p: Plan; t: Typed; now: number | null; at: number | null; setAt: (v: number) => void; it: string; tax: (k: Field) => (v: string) => void }) {
  const r = useMemo(() => span(p, now), [p, now]), fine = r.step / 20;
  // until it is moved, the marker stands where the trade makes about what it risks
  const start = Math.min(r.hi, Math.max(r.lo, kind === "put" ? p.breakEven - p.most / (p.n * 100) : p.breakEven + (kind === "shares" ? p.most / p.n : Math.min(p.most, p.best ?? Infinity) / (p.n * 100))));
  const x = Math.min(r.hi, Math.max(r.lo, at ?? start)), v = p.pay(x), after = afterTax(kind, v, t), id = useId();
  return (
    <>
      <p className="sp-say">{sentence(kind, p, num(t.stop))}</p>
      {p.note && <p className={p.note.warn ? "sp-warnline" : "sp-lead"}>{p.note.text}</p>}
      <dl className="sp-out">
        <div><dt>Most to lose</dt><dd className="sp-down">{dollars(p.most)}</dd></div>
        <div><dt>Breaks even</dt><dd>{price(p.breakEven)}</dd></div>
        <div><dt>Most to make</dt><dd>{p.best === null ? "No limit" : dollars(p.best)}</dd></div>
      </dl>
      <Picture p={p} r={r} now={now} x={x} v={v} setAt={setAt} fine={fine} />
      <label className="sp-slide" htmlFor={id}>{kind === "shares" ? `If ${it} goes to` : `If ${it} is at this price on the option’s last day`}</label>
      <input id={id} className="sp-range" type="range" min={r.lo} max={r.hi} step={fine} value={x} onChange={(e) => setAt(Number(e.target.value))} aria-valuetext={`${price(x)}: ${v < 0 ? "lose" : "make"} ${dollars(Math.abs(v))}`} />
      <p className="sp-at">At {price(x)} you’d {v < 0 ? "lose" : "make"} <b className={v < 0 ? "sp-down" : "sp-up"}>{dollars(Math.abs(v))}</b></p>
      {after ? <p className="sp-lead">About {dollars(after.within)} after tax{after.over !== null ? ` if you sell within a year, or ${dollars(after.over)} after more than a year` : ", at the rate for a gain within a year"}.</p>
        : v < 0 ? <p className="sp-lead">A loss can cancel tax on other gains.</p> : v > 0 ? <p className="sp-lead">Type your tax rate to see what is left.</p> : null}
      <div className="sp-boxes sp-taxes"><Box label="Tax within a year, %" value={t.taxShort} onChange={tax("taxShort")} />{kind === "shares" && <Box label="Tax after a year, %" value={t.taxLong} onChange={tax("taxLong")} />}</div>
      <p className="sp-src">{kind === "shares" ? "A price can jump past your exit, so the loss can be bigger than this." : "Before the last day an option’s price also moves with time and with how much traders expect the stock to swing."} Your broker’s fees aren’t in it. {kind === "shares" ? "24% and 15% are common federal rates, so change them to yours" : "24% is a common federal rate, so change it to yours"} and add your state’s. For information only, not advice.</p>
    </>
  );
}

const H = 270, TOP = 14, FOOT = 30;
function Picture({ p, r, now, x, v, setAt, fine }: { p: Plan; r: { lo: number; hi: number; step: number }; now: number | null; x: number; v: number; setAt: (v: number) => void; fine: number }) {
  const box = useRef<HTMLDivElement>(null), [w, setW] = useState(0), id = useId().replace(/:/g, "");
  useEffect(() => {
    const el = box.current; if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth)); ro.observe(el); setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  const xs = [r.lo, ...p.bends.filter((b) => b > r.lo && b < r.hi), r.hi], ys = xs.map(p.pay), top = Math.max(...ys, 1), low = Math.min(...ys, -1);
  const X = (a: number) => ((a - r.lo) / (r.hi - r.lo)) * w, Y = (a: number) => TOP + (1 - (a - low) / (top - low)) * (H - TOP - FOOT), z = Y(0);
  const line = xs.map((a, i) => `${i ? "L" : "M"}${X(a).toFixed(1)} ${Y(ys[i]).toFixed(1)}`).join(""), area = `${line}L${w} ${z}L0 ${z}z`;
  const ticks = Array.from({ length: Math.round((r.hi - r.lo) / r.step) + 1 }, (_, i) => r.lo + i * r.step), every = Math.max(1, Math.ceil((ticks.length * 58) / Math.max(w, 1)));
  const move = (e: Press<SVGSVGElement>) => { if (e.type === "pointermove" && !e.buttons) return; const b = e.currentTarget.getBoundingClientRect(); setAt(Math.min(r.hi, Math.max(r.lo, r.lo + Math.round((((e.clientX - b.left) / b.width) * (r.hi - r.lo)) / fine) * fine))); };
  return (
    <div ref={box} className="sp-pic">{w > 0 && (
      <svg width={w} height={H} role="img" aria-label="What you would make or lose at each price" onPointerDown={move} onPointerMove={move}>
        <defs><clipPath id={`${id}u`}><rect width={w} height={z} /></clipPath><clipPath id={`${id}d`}><rect y={z} width={w} height={H} /></clipPath></defs>
        <path d={area} clipPath={`url(#${id}u)`} fill="var(--sp-up)" opacity=".1" /><path d={area} clipPath={`url(#${id}d)`} fill="var(--sp-down)" opacity=".12" />
        <line x2={w} y1={z} y2={z} stroke="var(--sp-line2)" />
        <path d={line} clipPath={`url(#${id}u)`} fill="none" stroke="var(--sp-up)" strokeWidth="1.75" strokeLinejoin="round" /><path d={line} clipPath={`url(#${id}d)`} fill="none" stroke="var(--sp-down)" strokeWidth="1.75" strokeLinejoin="round" />
        {now !== null && now > r.lo && now < r.hi && <><line x1={X(now)} x2={X(now)} y1={TOP} y2={H - FOOT} stroke="var(--sp-quiet)" strokeDasharray="2 4" /><text x={X(now) + (X(now) > w - 60 ? -8 : 8)} y={TOP + 10} textAnchor={X(now) > w - 60 ? "end" : "start"}>Now</text></>}
        <circle cx={X(x)} cy={Y(v)} r="5.5" fill={v < 0 ? "var(--sp-down)" : "var(--sp-up)"} stroke="var(--bg-primary)" strokeWidth="2.5" />
        {ticks.map((a, i) => (i % every || (i && i !== ticks.length - 1 && X(r.hi) - X(a) < 44) ? null : <text key={a} x={X(a)} y={H - 6} textAnchor={i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle"}>{`$${Number(a.toFixed(2)).toLocaleString("en-US")}`}</text>))}
      </svg>
    )}</div>
  );
}
