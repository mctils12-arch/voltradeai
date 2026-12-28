// The Trade page keeps the visitor's place: what was typed, the last good
// figures, and one look-up box that answers.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { KeptForms } from "./KeptForms";

// the test runner compiles JSX to React.createElement
(globalThis as { React?: typeof React }).React = React;

const read = (rel: string) => readFileSync(path.resolve(import.meta.dirname, rel), "utf8");
const page = read("TradePage.tsx");
const sheet = read("TradeSheet.tsx");
const box = read("../bot/panels.tsx");

test("Plan and Taxes load only once opened, and only the open one is shown", () => {
  const plan = ({ ticker }: { ticker: string | null }) => React.createElement("i", null, `plan ${ticker}`);
  const taxes = () => React.createElement("i", null, "taxes");
  const html = (open: "plan" | "taxes" | null) => renderToStaticMarkup(React.createElement(KeptForms, { open, sym: "SPY", plan, taxes }));
  assert.equal(html(null), "");
  assert.equal(html("plan"), '<div style="display:contents" data-form="plan"><i>plan SPY</i></div>');
  assert.equal(html("taxes"), '<div style="display:contents" data-form="taxes"><i>taxes</i></div>');
});

test("both views mount the forms through KeptForms, so a change of section never drops them", () => {
  assert.equal((page.match(/<KeptForms\b/g) ?? []).length, 2, "one in the page's sections, one in the Plan panel");
  assert.doesNotMatch(page, /<PlannerBody|<TaxesBody/);
});

test("a running request never locks the look-up box", () => {
  assert.match(sheet, /disabled=\{!p\.lookup\.trim\(\)\}/);
  assert.match(box, /<button type="submit" disabled=\{!value\.trim\(\)\} aria-label="Look it up">/);
  assert.match(read("../pages/tickerDossier.tsx"), /disabled=\{!parseSymbol\(input\)\}/);
  assert.doesNotMatch(page, /busy=\{q\.isFetching\}/, "a background refresh does not read as a look-up");
});

test("what is not a symbol is answered in one line beside the box", () => {
  assert.match(page, /if \(!t\) \{ setProblem\(NOT_A_SYMBOL\); return; \}/);
  assert.match(sheet, /id="vt-t-problem" role="alert">\{p\.problem\}<\/p>/);
  assert.match(page, /problem \? <span role="alert" className="vt-bot-r">\{problem\}<\/span>/, "the panel view says it in the symbol tile");
});

test("the clock ticks only in the view that shows it", () => {
  assert.match(page, /const now = useNowWhile\(view === "panels"\);/);
  assert.doesNotMatch(page, /useNow\(/);
});

test("every state of the page has one heading that names the symbol", () => {
  assert.match(sheet, /<h1><span className="sr-only">\{sym\} <\/span>\{money\(data\.spot\)\}<\/h1>/);
  assert.match(sheet, /p\.failed \? <><h1 className="sr-only">\{sym\}<\/h1>\{p\.failed\}<\/>/);
  assert.match(page, /<h1 className="sr-only">\{sym \? `\$\{sym\}, all panels` : "Trade, all panels"\}<\/h1>/);
});
