import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pctOrNa, signedBps, squeezeTone, topAndDrags, watchQuote } from "./panelFigures";

const page = (name: string) => readFileSync(new URL(`../pages/${name}.tsx`, import.meta.url), "utf8");

test("a missing percentage is n/a and a real zero stays a zero", () => {
  assert.equal(pctOrNa(null), "n/a");
  assert.equal(pctOrNa(undefined), "n/a");
  assert.equal(pctOrNa(0), "0.00%");
  assert.equal(pctOrNa(12.345, 1), "12.3%");
});

test("basis points carry one sign", () => {
  assert.equal(signedBps(0.0012), "+12 bps");
  assert.equal(signedBps(-0.0012), "-12 bps");
  assert.equal(signedBps(-0.00001), "0 bps");
  assert.equal(signedBps(null), "n/a");
});

test("contributors only add and drags only take away", () => {
  const h = [{ s: "A", contrib: 0.01 }, { s: "B", contrib: -0.002 }, { s: "C", contrib: null }, { s: "D", contrib: 0.03 }, { s: "E", contrib: -0.01 }, { s: "F", contrib: 0 }];
  const { top, drags } = topAndDrags(h);
  assert.deepEqual(top.map((x) => x.s), ["D", "A"]);
  assert.deepEqual(drags.map((x) => x.s), ["E", "B"]);
  assert.deepEqual(topAndDrags([{ contrib: 0.01 }]).drags, []);
});

test("a high squeeze level reads as the strongest warning, never green", () => {
  const src = page("InsightsView");
  const colour = (word: string) => src.match(new RegExp(`s\\.includes\\("${word}"\\)[^\\n]*return "(#[0-9a-f]{6})"`))?.[1];
  assert.equal(squeezeTone("high"), "bearish");
  assert.equal(squeezeTone("moderate"), "greed");
  assert.equal(squeezeTone("low"), "neutral");
  assert.equal(squeezeTone(null), "neutral");
  assert.equal(colour("bear"), "#ff453a", "red");
  assert.equal(colour("greed"), "#ff9f0a", "amber");
  assert.match(src, /const squeezeColor = signalColor\(squeezeTone\(data\.squeeze_setup\)\);/);
  assert.match(src, /<Callout text=\{data\.plain_english\} signal=\{squeezeTone\(data\.squeeze_setup\)\} \/>/);
});

test("Smart Money calls shares shares and filings filings, and names no holders", () => {
  const src = page("InsightsView");
  assert.doesNotMatch(src, /buy transactions|sell transactions|FINNHUB_KEY|TOP HOLDERS|SUPER-INVESTOR|major_holders|whales|signal_strength/);
  assert.match(src, /label="Shares added in net buying months \(12 months\)" value=\{fmtBig\(data\.total_buys\)\}/);
  assert.match(src, /label="Shares sold in net selling months \(12 months\)" value=\{fmtBig\(data\.total_sells\)\}/);
  assert.match(src, /title="13F filings that mention this stock"/);
});

test("missing float and short figures print n/a", () => {
  const src = page("InsightsView");
  for (const f of ["insider_locked_pct, 1", "held_insiders_pct", "held_institutions_pct", "short_pct_float"]) {
    assert.ok(src.includes(`pctOrNa(data.${f})`), f);
  }
});

test("the ETF panel prints one sign, a true yield label, and a suggestion that works", () => {
  const src = page("ETFBuilderView");
  assert.doesNotMatch(src, /\+\{fmtBp|"\+" : ""\}\$\{fmtBp/);
  assert.match(src, /topAndDrags\(enriched\)/);
  assert.match(src, /label="Yield, last 12 months"/);
  assert.doesNotMatch(src, /SEC yield/);
  assert.match(src, /const trySuggested = \(\) => setActiveTicker\(suggestedTicker\);/, "the Trade page follows the active symbol");
  assert.doesNotMatch(src, /document\.querySelector/);
});

test("a watchlist quote without a price is null, not $0.00", () => {
  assert.deepEqual(watchQuote({ dailyBar: { c: 110 }, prevDailyBar: { c: 100 } }), { price: 110, change: 10 });
  assert.deepEqual(watchQuote({ dailyBar: { c: 110 } }), { price: 110, change: null });
  for (const s of [null, undefined, {}, { dailyBar: null }, { dailyBar: { c: 0 } }]) {
    assert.deepEqual(watchQuote(s), { price: null, change: null });
  }
});

test("the watchlist shows n/a, and a failed save is undone and said out loud", () => {
  const src = page("watchlist");
  assert.doesNotMatch(src, /priceData\.price \?\? 0|priceData\.change \?\? 0/);
  assert.doesNotMatch(src, /catch \{\}/, "no swallowed save");
  assert.equal((src.match(/"\/api\/watchlist\/add"/g) ?? []).length, 1, "the quick-add chips use the same save as the input");
  assert.match(src, /could not be saved to your watchlist/);
  assert.match(src, /could not be removed from your watchlist/);
  assert.match(src, /role="alert"/);
});
