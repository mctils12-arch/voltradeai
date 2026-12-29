// ChartOptions: everything that can be added to the chart, each with a word on what it shows.
import { useState, type ReactNode } from "react";
import type { MarkKind } from "./series";
import { MOST_COMPARED, SIMPLE, SYMBOL, type Choices, type LineKey } from "./useChart";
import type { Style } from "./paint";

const STYLES: Array<[Style, string]> = [["area", "Area"], ["line", "Line"], ["candles", "Candles"], ["bars", "Bars"]];
const LINES: Array<[LineKey, string]> = [["a20", "20-day average"], ["a50", "50-day average"], ["a200", "200-day average"], ["vwap", "VWAP"]];
const flip = <T,>(list: readonly T[], k: T): T[] => (list.includes(k) ? list.filter((x) => x !== k) : [...list, k]);

export default function ChartOptions({ sym, c, change, daily, history, reactors, notFound }: {
  sym: string; c: Choices; change: (n: Partial<Choices>) => void;
  /** the range on screen is drawn from daily bars */ daily: boolean;
  /** prices before today are connected */ history: boolean;
  reactors: boolean; notFound: readonly string[];
}) {
  const [text, setText] = useState(""), [why, setWhy] = useState("");
  const add = (raw: string) => {
    const s = raw.trim().toUpperCase();
    if (!s) return;
    if (!SYMBOL.test(s)) return setWhy("That isn\u2019t a stock symbol.");
    if (s === sym) return setWhy(`${sym} is already the main line.`);
    if (c.compare.includes(s)) return setText("");
    if (c.compare.length >= MOST_COMPARED) return setWhy("Three at a time. Take one off first.");
    change({ compare: [...c.compare, s] }); setText(""); setWhy("");
  };
  const marks: Array<[MarkKind, string, boolean]> = [["insider", "Insider trades", true], ["report", "Earnings reports", history], ["dividend", "Dividends", history], ...(reactors ? [["plant", "Reactor shutdowns", history] as [MarkKind, string, boolean]] : [])];
  return (
    <div className="sp-opts" id="sp-opts">
      <Row name="Style" word={c.style === "candles" ? "Each candle runs from the first to the last price of its time, with a thin line to the highest and lowest. Green ended higher, red lower." : c.style === "bars" ? "Each bar runs from the lowest to the highest price. The left tick is the first price, the right tick the last." : null}>
        {STYLES.map(([k, l]) => <Chip key={k} on={c.style === k} press={() => change({ style: k })}>{l}</Chip>)}
        <Chip on={c.volume} press={() => change({ volume: !c.volume })}>Volume</Chip>
      </Row>
      <Row name="Compare" word={notFound.length ? `No prices for ${notFound.join(" or ")}. Check the symbol.` : why || (c.compare.length ? "Shown as percent change from the left edge of the chart, without dividends. Averages are put away while you compare." : null)}>
        <Chip on={c.compare.includes("SPY")} press={() => (c.compare.includes("SPY") ? change({ compare: c.compare.filter((x) => x !== "SPY") }) : add("SPY"))}>S&amp;P 500</Chip>
        {c.compare.filter((x) => x !== "SPY").map((x) => <Chip key={x} on press={() => change({ compare: c.compare.filter((y) => y !== x) })} label={`Take ${x} off`}>{x}</Chip>)}
        <form className="sp-add" onSubmit={(e) => { e.preventDefault(); add(text); }}>
          <input value={text} onChange={(e) => { setText(e.target.value.toUpperCase()); setWhy(""); }} aria-label="Add a stock to compare" placeholder="Any symbol" maxLength={8} autoCapitalize="characters" autoComplete="off" spellCheck={false} />
          <button type="submit">Add</button>
        </form>
      </Row>
      <Row name="On the price" word={[
        c.lines.some((k) => k !== "vwap") && (daily ? "An average line is the mean closing price of that many past trading days." : "The averages show on 3M and longer."),
        c.lines.includes("vwap") && (daily ? "VWAP shows on 1D, 5D and 1M." : "VWAP is the day\u2019s average price, weighted by how many shares traded at each. It starts again every morning."),
      ].filter(Boolean).join(" ")}>
        {LINES.map(([k, l]) => <Chip key={k} on={c.lines.includes(k)} off={k !== "vwap" && !history} press={() => change({ lines: flip(c.lines, k) })}>{l}</Chip>)}
      </Row>
      <Row name="Under the price" word={[
        c.rsi && "RSI compares the size of recent rises and falls over 14 bars, from 0 to 100. The band runs from 30 to 70.",
        c.macd && "MACD is the gap between a 12-bar and a 26-bar average. The second line is its own 9-bar average.",
        (c.rsi || c.macd) && "Both describe past prices, not what comes next.",
      ].filter(Boolean).join(" ")}>
        <Chip on={c.rsi} press={() => change({ rsi: !c.rsi })}>RSI</Chip>
        <Chip on={c.macd} press={() => change({ macd: !c.macd })}>MACD</Chip>
      </Row>
      <Row name="Marks" word={c.marks.includes("insider") ? "Our record of insider trades starts in July 2026." : null}>
        {marks.map(([k, l, ok]) => <Chip key={k} on={c.marks.includes(k) && ok} off={!ok} press={() => change({ marks: flip(c.marks, k) })}>{l}</Chip>)}
      </Row>
      {!history && <p className="sp-optnote">Only today&rsquo;s prices are connected so far. The longer ranges, the averages and the greyed marks turn on with the next server update.</p>}
      <p className="sp-optnote">Drag the chart to go back in time. Pinch, or use + and &minus;, to zoom. On a phone, tap for the price on a day, or hold and slide.
        {JSON.stringify(c) !== JSON.stringify(SIMPLE) && <> <button type="button" className="sp-link" onClick={() => change(SIMPLE)}>Back to the simple chart</button></>}</p>
    </div>
  );
}
function Row({ name, word, children }: { name: string; word: string | null; children: ReactNode }) {
  return <div className="sp-optrow" role="group" aria-label={name}><p>{name}</p><div>{children}</div>{word ? <p className="sp-optword" role="status">{word}</p> : null}</div>;
}
function Chip({ on, off = false, press, label, children }: { on: boolean; off?: boolean; press: () => void; label?: string; children: ReactNode }) {
  return <button type="button" className="sp-chip" aria-pressed={on} aria-label={label} disabled={off} onClick={press}>{children}</button>;
}
