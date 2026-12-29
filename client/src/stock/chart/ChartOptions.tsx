// ChartOptions: one slim line of words under the chart. Each opens a short list; on a phone the list rises from the
// bottom, so the chart stays in view while it changes.
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { MarkKind } from "./series";
import { MOST_COMPARED, SIMPLE, SYMBOL, type Choices, type LineKey } from "./useChart";
import type { Style } from "./paint";

type Tool = "Compare" | "Style" | "Indicators" | "Marks";
const TOOLS: readonly Tool[] = ["Compare", "Style", "Indicators", "Marks"];
const STYLES: Array<[Style, string, string]> = [
  ["area", "Area", "A line of closing prices"], ["line", "Line", "The same, without the shade"],
  ["candles", "Candles", "First to last price, with a thin line to the highest and lowest. Green closed higher, red lower"], ["bars", "Bars", "Lowest to highest. Left tick is the first price, right tick the last"],
];
const LINES: Array<[LineKey, string, string]> = [
  ["a20", "20-day average", "The mean close of the past 20 trading days"], ["a50", "50-day average", "Of the past 50"], ["a200", "200-day average", "Of the past 200"],
  ["vwap", "VWAP", "The day\u2019s average price, weighted by shares traded"],
];
const flip = <T,>(list: readonly T[], k: T): T[] => (list.includes(k) ? list.filter((x) => x !== k) : [...list, k]);

export default function ChartOptions({ sym, c, change, daily, history, reactors, notFound, onOpen }: {
  sym: string; c: Choices; change: (n: Partial<Choices>) => void;
  /** the range on screen is drawn from daily bars */ daily: boolean;
  /** prices before today are connected */ history: boolean;
  reactors: boolean; notFound: readonly string[]; onOpen: () => void;
}) {
  const [open, setOpen] = useState<Tool | null>(null), [text, setText] = useState(""), [why, setWhy] = useState("");
  const box = useRef<HTMLDivElement>(null), id = useId();
  useEffect(() => {
    if (!open) return;
    // on a short screen the page moves up just enough to show the whole list; on a phone the list is fixed to the bottom
    const list = box.current?.querySelector(".sp-sheet");
    if (list && getComputedStyle(list).position === "absolute") list.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node) && !(e.target as Element).closest?.(".sp-chart")) setOpen(null); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(null); box.current?.querySelector<HTMLElement>("[aria-expanded=true]")?.focus(); } };
    document.addEventListener("pointerdown", away); document.addEventListener("keydown", key);
    return () => { document.removeEventListener("pointerdown", away); document.removeEventListener("keydown", key); };
  }, [open]);
  /** a choice can make the chart taller: for a moment the page moves with it, so the list stays under the pointer */
  const settle = useRef(0);
  useEffect(() => () => cancelAnimationFrame(settle.current), []);
  const stay = () => {
    const list = box.current?.querySelector(".sp-sheet");
    if (!list || getComputedStyle(list).position !== "absolute") return;
    const top = list.getBoundingClientRect().top, until = performance.now() + 400;
    const step = () => {
      const moved = list.isConnected ? list.getBoundingClientRect().top - top : 0;
      if (Math.abs(moved) >= 1) window.scrollBy({ top: moved, behavior: "instant" });
      if (!list.isConnected) return;
      if (performance.now() < until) settle.current = requestAnimationFrame(step);
      else list.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };
    cancelAnimationFrame(settle.current); settle.current = requestAnimationFrame(step);
  };
  const add = (raw: string) => {
    const s = raw.trim().toUpperCase();
    if (!s) return;
    if (!SYMBOL.test(s)) return setWhy("That isn\u2019t a stock symbol.");
    if (s === sym) return setWhy(`${sym} is already the main line.`);
    if (c.compare.includes(s)) return setText("");
    if (c.compare.length >= MOST_COMPARED) return setWhy("Three at a time. Take one off first.");
    change({ compare: [...c.compare, s] }); setText(""); setWhy("");
  };
  const marks: Array<[MarkKind, string, string, boolean]> = [
    ["insider", "Insider trades", "Open-market buys and sales. Our record starts in July 2026", true], ["report", "Earnings", "The day results were filed with the SEC", history], ["dividend", "Dividends", "The first day a buyer doesn\u2019t get the next one", history],
    ...(reactors ? [["plant", "Reactor shutdowns", "Days one of its reactors made no power", history] as [MarkKind, string, string, boolean]] : []),
  ];
  const counts: Record<Tool, number> = { Compare: c.compare.length, Style: 0, Indicators: c.lines.length + Number(c.rsi) + Number(c.macd), Marks: marks.filter(([k, , , ok]) => ok && c.marks.includes(k)).length };
  const later = !history && "Only today\u2019s prices are connected so far. What is grey turns on with the next server update.";
  const foot = open === "Compare" ? (notFound.length ? `No prices for ${notFound.join(" or ")}. Check the symbol.` : why || "Percent change from the left edge, without dividends.")
    : open === "Indicators" ? [later, c.lines.some((k) => k !== "vwap") && !daily && "Averages show on 3M and longer.", c.lines.includes("vwap") && daily && "VWAP shows on 1D, 5D and 1M.", c.compare.length > 0 && c.lines.length > 0 && "Averages are put away while you compare.", "All of these describe past prices, not what comes next."].filter(Boolean).join(" ")
      : open === "Marks" ? later || "Point at a mark, or tap it, to read it." : "Drag to go back in time. Pinch, or click and scroll, to zoom.";

  return (
    <div className="sp-tools" ref={box}>
      {TOOLS.map((t) => (
        <button key={t} type="button" className="sp-tool" aria-expanded={open === t} aria-controls={`${id}list`} onClick={() => { setWhy(""); if (open !== t) onOpen(); setOpen(open === t ? null : t); }}>
          {t}{counts[t] > 0 && <i aria-label={`${counts[t]} on`}>{counts[t]}</i>}
        </button>
      ))}
      {open && (
        <div className="sp-sheet" id={`${id}list`} role="group" aria-label={open} onClickCapture={stay}>
          <div className="sp-sheethead"><p>{open}</p><button type="button" onClick={() => setOpen(null)}>Done</button></div>
          {open === "Compare" && (
            <>
              <form onSubmit={(e) => { e.preventDefault(); add(text); }}>
                <input value={text} onChange={(e) => { setText(e.target.value.toUpperCase()); setWhy(""); }} aria-label="Add a stock to compare" placeholder="Add a symbol" maxLength={8} autoCapitalize="characters" autoComplete="off" spellCheck={false} />
                <button type="submit" disabled={!text}>Add</button>
              </form>
              <Row label={"S&P 500"} name="S&P 500" on={c.compare.includes("SPY")} press={() => (c.compare.includes("SPY") ? change({ compare: c.compare.filter((x) => x !== "SPY") }) : add("SPY"))} word="The whole market, through the SPY fund" />
              {c.compare.filter((x) => x !== "SPY").map((x) => <Row key={x} label={x} name={`Take ${x} off`} on press={() => change({ compare: c.compare.filter((y) => y !== x) })} />)}
            </>
          )}
          {open === "Style" && (
            <>
              {STYLES.map(([k, l, d]) => <Row key={k} label={l} name={l} word={d} on={c.style === k} press={() => change({ style: k })} />)}
              <Row label="Volume" name="Volume" word="Shares traded, along the bottom" on={c.volume} press={() => change({ volume: !c.volume })} />
            </>
          )}
          {open === "Indicators" && (
            <>
              {LINES.map(([k, l, d]) => <Row key={k} label={l} name={l} word={d} on={c.lines.includes(k)} off={k !== "vwap" && !history} press={() => change({ lines: flip(c.lines, k) })} />)}
              <Row label="RSI" name="RSI" word="Recent rises against recent falls over 14 bars, 0 to 100" on={c.rsi} press={() => change({ rsi: !c.rsi })} />
              <Row label="MACD" name="MACD" word="The gap between a 12 and a 26-bar average, and its own 9-bar average" on={c.macd} press={() => change({ macd: !c.macd })} />
            </>
          )}
          {open === "Marks" && marks.map(([k, l, d, ok]) => <Row key={k} label={l} name={l} word={d} on={c.marks.includes(k) && ok} off={!ok} press={() => change({ marks: flip(c.marks, k) })} />)}
          <p className="sp-foot" role="status">{foot}{JSON.stringify(c) !== JSON.stringify(SIMPLE) && open === "Style" && <> <button type="button" onClick={() => change(SIMPLE)}>Back to the simple chart</button></>}</p>
        </div>
      )}
    </div>
  );
}
function Row({ label, name, word, on, off = false, press }: { label: ReactNode; name: string; word?: string; on: boolean; off?: boolean; press: () => void }) {
  return (
    <button type="button" className="sp-opt" aria-pressed={on} aria-label={name} title={word} disabled={off} onClick={press}>
      <span>{label}{word && <small>{word}</small>}</span>
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 5" /></svg>
    </button>
  );
}
