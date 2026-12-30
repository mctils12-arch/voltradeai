import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { PER_SHARE, actionWords, atExpiry, dayWords, earningsPlay, earningsRows, flagWords, fundWords, maxLossWords, plainWords, signalWords, spreadAgainstRead, stripPictographs, whatToDo } from "./tradeWords";

const root = path.resolve(import.meta.dirname, "../../..");
const py = readFileSync(path.join(root, "analyze.py"), "utf8");
const PICTOGRAPH = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}]/u;
const body = (name: string) => {
  const from = py.indexOf(`def ${name}(`);
  assert.ok(from >= 0, `${name} is gone from analyze.py`);
  return py.slice(from, py.indexOf("\ndef ", from + 1));
};

test("the verdict's symbol never reaches the page", () => {
  assert.equal(signalWords("☠️ Danger Zone"), "Weak fundamentals, expensive options");
  assert.equal(signalWords("⚪ No Clear Edge"), "No clear edge");
  assert.equal(stripPictographs("🎯 Buy"), "Buy");
  assert.equal(stripPictographs("Price → $12 (+3%)"), "Price → $12 (+3%)", "arrows, figures and signs stay");
});

test("every signal and flag analyze.py can send has its words here", () => {
  const signals = [...body("get_recommendation").matchAll(/signal"?\s*[:=]\s*"([^"]+)"/g)].map((m) => m[1]);
  assert.ok(signals.length >= 9, `found ${signals.length} signals`);
  for (const s of signals) {
    const said = signalWords(s);
    assert.ok(!PICTOGRAPH.test(said), s);
    assert.notEqual(said, stripPictographs(s), `${s} is shown as the bot writes it`);
  }
  for (const m of body("_apply_contrarian_flag").matchAll(/flag = "([^"]+)"/g)) assert.ok(flagWords(m[1])?.body, m[1]);
});

test("every fixed sentence analyze.py writes for the Trade page has its words here", () => {
  // the text half of "return x, 'word', 'sentence'", signal =, interp =, desc = and rec = lines
  const missing: string[] = [];
  for (const fn of ["compute_vrp", "compute_put_call_ratio", "compute_iv_crush_score", "compute_short_squeeze_score"]) {
    for (const line of body(fn).split("\n")) {
      if (!/^\s*(return|interp|rec|desc|signal)\b/.test(line)) continue;
      for (const m of line.matchAll(/"([^"{}]*\s[^"{}]*)"/g)) if (plainWords(m[1]) === m[1] && /[—+|]|[A-Z]{3,}|\s[A-Z][a-z]/.test(m[1])) missing.push(m[1]);
    }
  }
  assert.deepEqual(missing, []);
});

test("sentences with a figure keep the figure", () => {
  assert.match(plainWords("Consistent beater (88%) + options underpriced vs historical move"), /88%/);
  assert.match(plainWords("IV significantly elevated (+7.4% over RV) — premium rich, sell straddle or iron condor"), /7\.4 points.*straddle or an iron condor/);
  const crush = plainWords("Strong IV Crush setup — IV implying 9.1% move but history shows 4.2%. Sell straddle 5d before earnings.");
  for (const n of ["9.1%", "4.2%", "5 days"]) assert.ok(crush.includes(n), n);
  assert.match(plainWords("Short float 31.0%, 8.2 days to cover — shorts are trapped. Retail FOMO building."), /31\.0%.*8\.2 days/);
});

test("a sentence it does not know is passed through, cleaned", () => {
  assert.equal(plainWords("🔥 Something new 12%"), "Something new 12%");
  assert.equal(plainWords(null), "");
});

test("the action reads as a sentence and its explanation fits it", () => {
  assert.equal(actionWords("BUY PUTS"), "Buy puts");
  assert.equal(actionWords("AVOID — WAIT"), "Avoid, wait");
  assert.match(whatToDo("BUY PUTS"), /right to sell/);
  assert.match(whatToDo("BUY CALLS"), /right to buy/);
  assert.match(whatToDo("BUY CALL SPREAD"), /capped/, "a spread's gain is not unlimited");
  assert.match(whatToDo("SELL PREMIUM"), /larger than the premium/);
  for (const m of body("get_recommendation").matchAll(/action\s+= "([^"]+)"/g)) assert.doesNotMatch(whatToDo(m[1]), /^Compare the signals/, m[1]);
});

test("the earnings call drops the caution, which has its own line", () => {
  assert.equal(earningsPlay("Sell Straddle — collect IV crush | CAUTION: Binary event"), "Sell a straddle, to gain when volatility falls");
  assert.equal(earningsPlay("CAUTION: Binary event"), "");
});

test("dayWords writes ISO days as people do and leaves everything else alone", () => {
  assert.equal(dayWords("Buy $750C / Sell $765C, expires 2026-11-05", 2026), "Buy $750C / Sell $765C, expires Nov 5");
  assert.equal(dayWords("2027-01-15", 2026), "Jan 15, 2027");
  assert.equal(dayWords("2026-13-01", 2026), "2026-13-01");
  assert.equal(dayWords(null), "");
});

test("a top scored spread that leans the other way from the read says so", () => {
  // composite_score takes no direction, so BUY PUTS can sit above a bull call spread
  assert.match(py, /def composite_score\(iv_edge, baq, prob_profit, risk_reward\):/, "if direction joins the score, this note has to go");
  assert.match(spreadAgainstRead("BUY PUTS", "Bull Call Spread")!, /gains if the stock holds up or rises/);
  assert.match(spreadAgainstRead("BUY CALLS", "Bear Put Spread")!, /gains if the stock stays low or falls/);
  assert.match(spreadAgainstRead("BUY STOCK", "Iron Condor")!, /gains if the stock stays in a range/);
  assert.equal(spreadAgainstRead("BUY PUTS", "Bear Put Spread"), null);
  assert.equal(spreadAgainstRead("BUY CALL SPREAD", "Bull Call Spread"), null);
  assert.equal(spreadAgainstRead("SELL PREMIUM", "Bull Call Spread"), null, "a read with no direction is not contradicted");
  assert.equal(spreadAgainstRead(null, undefined), null);
});

test("a figure from one expiry names it", () => {
  assert.equal(atExpiry("Put/call ratio, open interest", "2027-01-08", 2026), "Put/call ratio, open interest, Jan 8, 2027 expiry");
  assert.equal(atExpiry("Dealer gamma", "2026-12-31", 2026), "Dealer gamma, Dec 31 expiry");
  assert.equal(atExpiry("Dealer gamma", null), "Dealer gamma");
});

test("every spread says what it can lose, and that prices are per share", () => {
  assert.equal(maxLossWords(1.93), "$1.93");
  assert.equal(maxLossWords(null), "No limit", "a short straddle");
  assert.equal(maxLossWords(undefined), "Not available");
  assert.match(PER_SHARE, /per share.*100/);
  assert.match(body("build_short_straddle"), /"max_loss":\s+None/, "null is the engine's word for no limit");
});

test("each fund carries its own multiple", () => {
  assert.equal(fundWords([{ ticker: "AAPU", multiple: 2 }, { ticker: "AAPD", multiple: -1 }]), "AAPU 2x, AAPD 1x inverse");
  assert.equal(fundWords([{ ticker: "NVDL", multiple: 2 }]), "NVDL 2x");
  assert.equal(fundWords([{ ticker: "NVDS", multiple: -1.5 }]), "NVDS 1.5x inverse");
  assert.equal(fundWords(undefined) + fundWords([]), "");
});

test("without its past report days the earnings rows say so", () => {
  const none = earningsRows({ iv_implied_move: 6.4, avg_move_pct: null, options_edge: null, gap_and_hold: null, max_drop_pct: null });
  assert.deepEqual(none.map((r) => [r.label, r.value]), [["Move priced into options", "6.4%"], ["Average past move", "Not available"], ["Holds its gain after a beat", "Not available"], ["Largest past drop", "Not available"]]);
  assert.match(none[1].note!, /could not be read/);
  const read = earningsRows({ iv_implied_move: 6.4, avg_move_pct: 5, options_edge: -1.4, gap_and_hold: true, max_drop_pct: 8, past_reports: 7 });
  assert.deepEqual(read.map((r) => r.value), ["6.4%", "5.0%", "-1.4%", "Often", "-8.0%"]);
  assert.match(read[1].note!, /last 7 reports/);
  assert.match(read[2].note!, /favors selling/);
  assert.deepEqual(earningsRows({ avg_move_pct: 5, max_drop_pct: 0 }).map((r) => r.value), ["Not available", "5.0%", "Not enough history"]);
});
