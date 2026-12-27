import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { actionWords, dayWords, earningsPlay, flagWords, plainWords, signalWords, spreadAgainstRead, stripPictographs, whatToDo } from "./tradeWords";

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
