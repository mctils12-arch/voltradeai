// PHONE LAYOUT, second pass (2026-12-27): source pins for client/src/phoneLayout.css, lib/phoneViewport.ts and the
// markup they lean on. Run: npx tsx --test client/src/lib/phoneLayout.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { isPhoneViewport, PHONE_LANDSCAPE_QUERY } from "./phoneViewport.ts";

const read = (rel: string) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const css = read("../phoneLayout.css").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ");
const home = read("../pages/home.tsx");
const trade = read("../trade/TradePage.tsx");
const filings = read("../pages/filings.tsx");

const win = (w: number, landscapePhone: boolean) => ({
  innerWidth: w,
  matchMedia: (q: string) => ({ matches: q === PHONE_LANDSCAPE_QUERY && landscapePhone }),
}) as unknown as Window;

test("a phone is a phone held either way; a desktop window is not", () => {
  assert.equal(isPhoneViewport(win(360, false)), true, "upright");
  assert.equal(isPhoneViewport(win(780, true)), true, "on its side: wider than 768, still a phone");
  assert.equal(isPhoneViewport(win(1440, false)), false);
  assert.equal(isPhoneViewport(undefined), false, "no window (tests, SSR)");
  assert.equal(isPhoneViewport({ innerWidth: 1000 } as Window), false, "no matchMedia: width alone decides");
});

test("the stylesheet and the script ask the same landscape question", () => {
  assert.equal(css.split(`@media ${PHONE_LANDSCAPE_QUERY} {`).length - 1, 1, "the layout block");
  assert.ok(css.includes(`@media (max-width: 639px), ${PHONE_LANDSCAPE_QUERY} {`), "the shared heading block");
});

test("nothing outside a phone query except hiding the sheet's account row", () => {
  let depth = 0, outside = "";
  for (const ch of css) { if (ch === "{") depth++; if (depth === 0) outside += ch; if (ch === "}") depth--; }
  const preludes = outside.replace(/}/g, " ").split(/(?=@media|\.mobile-more-account)/).map((s) => s.trim()).filter(Boolean);
  assert.ok(preludes.every((p) => p.startsWith("@media") || p === ".mobile-more-account"), preludes.join(" | "));
  assert.doesNotMatch(css.replace(/rgba\(2, 6, 12, 0\.55\)/g, ""), /#[0-9a-fA-F]{3,8}\b|rgba?\(/, "tokens only (the backdrop is the upright sheet's own)");
});

test("the phone's More sheet holds every destination of the desktop Data menu", () => {
  assert.match(home, /const dataLeaves = NAV_MENUS\.filter\(m => m\.id === "data"\)/, "read from the desktop menu, never a second list");
  assert.match(home, /\.filter\(i => i\.key !== "data-map" && !i\.soon\)/, "the Live Map is the bar's own Data tab");
  assert.match(home, /onClick=\{\(\) => \{ setMobileMoreOpen\(false\); runNavAction\(item\.action\); \}\}/, "a route leaf closes the sheet too");
  assert.doesNotMatch(home, /href="\/bot"/, "no such route: the phone's info button opened the landing page's top");
});

test("a phone on its side keeps the top bar's two buttons, in the sheet", () => {
  assert.match(home, /className="mobile-more-account"/);
  assert.match(css, /\.desktop-nav, \.mobile-top-bar \{ display: none !important; \}/);
  assert.match(css, /\.mobile-more-grid, \.mobile-more-account \{ display: grid;/);
});

test("the look-up box leads the Trade page on a phone, and empty tiles wait for a symbol", () => {
  assert.match(trade, /data-testid="trade-kpi" data-empty=\{sym \? undefined : "true"\}/);
  assert.match(trade, /className="vt-bot-panel vt-bot-row vt-trade-lookup"/);
  assert.match(css, /\.vt-bot-stack > \.vt-trade-lookup \{ order: -1;/);
  assert.match(css, /:is\(\.vt-bot-stack, \.vt-bot-grid\) > \.vt-bot-kpi\[data-empty="true"\] \{ display: none; \}/);
  assert.match(css, /\.vt-trade-lookup \.vt-lookup-box input \{[^}]*height: 44px;[^}]*font-size: 16px;/, "finger-sized; 16 px so iPhone Safari does not zoom");
});

test("an insider trade is a three-line card that still shows every cell", () => {
  assert.match(filings, /className="vt-filings-table vt-f4-table"/);
  assert.match(filings, /className="vt-f4-row"/);
  const labels = [...filings.slice(filings.indexOf('className="vt-f4-row"')).matchAll(/<td data-l="([A-Z]\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(labels, ["Ticker", "Insider", "Type", "Shares", "Price", "Value", "Traded"]);
  for (const l of labels) assert.match(css, new RegExp(`\\.vt-f4-row td\\[data-l="${l}"\\] \\{ grid-area: \\w+;`), `${l} has its place`);
  assert.doesNotMatch(css, /\.vt-f4-row td[^{]*\{[^}]*display: none/, "no cell is dropped");
});

test("the help button draws one question mark: the stylesheet's, not a second one in the markup", () => {
  assert.match(read("../index.css"), /\.vt-help::before \{ content: "\?";/);
  assert.doesNotMatch(read("../bot/help.tsx"), />\s*\?\s*<\/button>/);
});

test("the open layers sheet has its side to itself, and the altitude dock never runs under the round buttons", () => {
  assert.match(css, /\.vt-map-page\[data-vt-panel-open="true"\] :is\(\.vt-flight-profile, \.vt-card-bar\) \{ display: none; \}/, "upright");
  assert.match(css, /\.vt-map-page\[data-vt-panel-open="true"\] :is\(\.vt-flight-profile, \.vt-legend-float, \.vt-site-card-min\) \{ display: none; \}/, "on its side");
  // the buttons stand above the dock, which stands 76 px up over the folded card: its own height, folded and open
  const up = (dock: string, button: string) => Number(new RegExp(`:has\\(${dock}\\) ${button} \\{ bottom: (\\d+)px; \\}`).exec(css)?.[1]);
  for (const [dock, h] of [["\\[data-vt-flight-profile\\]", 8 + 44 + 8 + 1], ["\\.vt-flight-profile:not\\(\\.vt-flight-profile-min\\)", 10 + 44 + 8 + 84 + 4 + 17 + 8 + 1]] as const) {
    const view = up(dock, "\\.vt-nav-viewfab"), north = up(dock, "\\.vt-nav-fab:not\\(\\.vt-nav-viewfab\\)");
    assert.ok(view >= 76 + h + 6, `${view} clears a dock of ${h} px`);
    assert.equal(north, view + 44 + 8, "one 44 px button over the other");
  }
});

test("reading and tapping on a phone: 11 px and 44 px floors, and a data table is never a two-row window", () => {
  const shared = css.slice(css.indexOf(`@media (max-width: 639px), ${PHONE_LANDSCAPE_QUERY} {`));
  assert.match(shared, /\[style\*="font-size: 9px"\], \[style\*="font-size: 9\.5px"\], \[style\*="font-size: 10px"\], \[style\*="font-size: 10\.5px"\]\) \{ font-size: 11px !important; \}/, "sizes written in page code");
  for (const s of [".vt-hist-foot", ".vt-ladder-row-foot", ".mini-label", ".marg-label", ".tooltip-trigger"]) assert.match(shared, new RegExp(`${s.replace(".", "\\.")}[^{}]*\\{ font-size: 11px; \\}`), s);
  assert.match(shared, /\.vt-filings-table td a\[href\] \{[^}]*min-width: 44px; min-height: 44px; \}/);
  assert.match(shared, /\.vt-ladder-cat-chip, [^{]*\{ min-width: 44px; min-height: 44px; \}/);
  assert.match(shared, /\.vt-shortvol-body > \.vt-filings-tablewrap \{ flex: 0 0 auto; max-height: max\(320px, calc\(100dvh - 240px\)\); \}/);
  for (const [, px] of css.matchAll(/(?<!")font-size: ([\d.]+)px/g)) assert.ok(Number(px) >= 11 || px === "8", `${px}px in phoneLayout.css`); // 8 px: the padlock glyph on a tab
});

test("the map's layers panel on a phone: readable labels, a name a finger can hit, and a tag that is a pill, not a bar", () => {
  const shared = css.slice(css.indexOf(`@media (max-width: 639px), ${PHONE_LANDSCAPE_QUERY} {`));
  for (const c of ["vt-kind-badge", "vt-layer-group-count", "vt-layer-contract", "vt-layer-covnote"]) {
    assert.match(shared, new RegExp(`\\.vt-layer-panel :is\\([^{]*\\.${c}[^{]*\\{ font-size: 11px; \\}`), c);
  }
  const name = shared.match(/\.vt-layer-panel \.vt-layer-namebtn \{ min-height: 44px; padding-block: ([\d.]+)px; margin-block: -([\d.]+)px;/);
  assert.equal(name?.[1], name?.[2] ?? "none", "a name on two lines takes its two lines, and its tag stands under them");
  assert.match(read("../index.css"), /\.vt-layer-name \{[^}]*flex-direction: column; align-items: flex-start;/);
});

test("one trade panel on its own on a phone: the look-up box has a line and a finger's height", () => {
  const shared = css.slice(css.indexOf(`@media (max-width: 639px), ${PHONE_LANDSCAPE_QUERY} {`));
  assert.match(read("../trade/TradePage.tsx"), /<div className="vt-bot-col vt-bot-area-centre">\s*<div className="vt-bot-row"[^\n]*\{lookupBox\}<\/span><\/div>/);
  assert.match(shared, /\.vt-bot-area-centre > \.vt-bot-row > span:has\(> \.vt-lookup-box\) \{ flex: 1 1 100%;/);
  assert.match(shared, /\.vt-bot-area-centre > \.vt-bot-row \.vt-lookup-box input \{[^}]*height: 44px;[^}]*font-size: 16px;/);
});

test("the altitude dock's row keeps its clock and the way back to live on a phone, upright and sideways", () => {
  const panel = readFileSync(new URL("../components/FlightProfilePanel.tsx", import.meta.url), "utf8");
  const title = panel.slice(panel.indexOf('"vt-flight-profile-title"'), panel.indexOf("</div>", panel.indexOf('"vt-flight-profile-title"')));
  assert.doesNotMatch(title, /vt-flight-live-btn/, "the title cuts its own end off: the button stands beside it");
  assert.match(css, /\.vt-flight-play, \.vt-flight-profile-toggle \{ width: 44px; height: 44px; \}/);
  assert.match(css, /\.vt-flight-live-btn \{ min-height: 44px; padding: 0 8px; font-size: 11px; \}/);
  const clock = "11:04:12 PM EST".length * 11.5 * 0.6, live = 44 + 16 + 2; // Geist Mono is 0.6 em a letter
  const row = (dock: number) => dock - 2 * 12 - 2 * 44 - 3 * 6 - live;
  for (const w of [360, 384, 412]) assert.ok(row(w) >= clock, `${w} upright`);
  for (const w of [780, 824, 915]) assert.ok(row(w - 60 - 64 - (Math.min(340, 0.46 * w) + 16)) >= clock, `${w} sideways, beside the open card`);
});
