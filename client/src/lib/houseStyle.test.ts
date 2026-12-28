// The house style, held in place (2026-12-27, human: "get rid of stuff like
// that everything need to feel premium on the site"). DESIGN.md, "House
// style", is the rule; this file is what stops a skull coming back.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";

const src = path.resolve(import.meta.dirname, "..");
const read = (f: string) => readFileSync(path.join(src, f), "utf8");
/** what can reach the screen: comments out, code and strings kept */
const code = (s: string) => s.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:"'`])\/\/[^\n]*/g, "$1");

// Every file the Trade world draws with. A page joins this list when it is redrawn.
const HOUSE = [
  "trade/TradePage.tsx", "trade/TradeSheet.tsx", "trade/VolYear.tsx", "components/house.tsx", "components/SectorHeatmap.tsx",
  ...["analyze", "InsightsView", "ETFBuilderView", "scanner", "news", "watchlist", "research", "planner", "taxes",
    "_MarketingPage", "about", "careers", "contact", "credits", "newsletter", "newsletter-issue", "developers", "apikeys", "admin", "cameraWall"].map((p) => `pages/${p}.tsx`),
];
// pictographs, dingbats, and the arrows and triangles that stand in for icons
const PICTOGRAPH = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}\u{2190}-\u{21FF}\u{25A0}-\u{25FF}\u{2300}-\u{23FF}]/u;

test("no emoji, dingbat or text arrow in what a house page draws", () => {
  for (const f of HOUSE) {
    code(read(f)).split("\n").forEach((line, i) => assert.ok(!PICTOGRAPH.test(line), `${f}: ${line.trim().slice(0, 120)} (line ${i + 1} without comments)`));
  }
});

test("no shouting: a house page sets no uppercase or letter-spaced classes", () => {
  for (const f of HOUSE) assert.ok(!/\b(?:uppercase|tracking-wid\w+)\b/.test(code(read(f))), `${f} sets uppercase or wide tracking`);
});

test("a verdict is said by an arrow, a word and a colour, never by colour alone", () => {
  assert.match(read("components/house.tsx"), /<Icon [^>]*aria-hidden="true" \/>\s*<span>\{children\}<\/span>/);
  assert.match(read("trade/TradePage.tsx"), /<Direction tone=\{verdictTone\(rec\.action\)\}[^>]*>\{actionWords\(rec\.action\)\}<\/Direction>/);
  assert.match(read("pages/analyze.tsx"), /<Direction tone=\{tone\}[^>]*>\{actionWords\(rec\.action\)\}<\/Direction>/);
});

test("what the server writes about a stock goes through the page's own words", () => {
  const page = code(read("trade/TradePage.tsx")) + code(read("pages/analyze.tsx"));
  for (const raw of ["rec.signal", "rec.reasoning", "data.vrp_signal", "ef.put_call_interp", "ef.squeeze_desc", "sentiment.contrarian_flag"]) {
    assert.ok(!page.includes(`{${raw}}`), `${raw} is printed as the server wrote it`);
  }
});

test("house stylesheets take their colours from the theme, sentence case and one typeface", () => {
  for (const f of readdirSync(src).filter((n) => /^house.*\.css$/.test(n))) {
    const css = read(f).replace(/\/\*[\s\S]*?\*\//g, "");
    assert.ok(!/text-transform:\s*uppercase/.test(css), `${f} sets uppercase`);
    assert.ok(!/--font-mono/.test(css), `${f} sets the mono face`);
    assert.ok(!/linear-gradient|radial-gradient/.test(css), `${f} draws a gradient`);
  }
});
