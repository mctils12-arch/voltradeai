// Figures stay on a phone's screen (2026-12-29, owner: phones right on "just
// any phone in general"). At 360 px the screener's last columns, the API keys'
// Revoke button and the accounts table sat past the right edge, and a phone
// held sideways broke amounts in two ("$18,42 / 0M").
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";

const src = path.resolve(import.meta.dirname, "..");
const read = (f: string) => readFileSync(path.join(src, f), "utf8");
/** the body of each @media block opened with exactly this query */
function blocks(css: string, query: string): string {
  let out = "", from = 0;
  for (;;) {
    const at = css.indexOf(`@media ${query} {`, from);
    if (at < 0) return out;
    let i = css.indexOf("{", at) + 1;
    const start = i;
    for (let depth = 1; depth > 0; i++) depth += css[i] === "{" ? 1 : css[i] === "}" ? -1 : 0;
    out += css.slice(start, i - 1);
    from = i;
  }
}

test("a wide table shows its rows stacked on an upright phone", () => {
  const phone = blocks(read("house.css"), "(max-width: 639px)");
  assert.match(phone, /\.vt-h-stack > tbody > tr \{ display: grid; grid-template-columns: repeat\(2, minmax\(0, 1fr\)\)/);
  assert.match(phone, /td\[data-l\]::before \{ content: attr\(data-l\)/);
});

test("in a stacked table every figure keeps its column's name", () => {
  for (const f of ["pages/apikeys.tsx", "pages/admin.tsx", "pages/developers.tsx"]) {
    const tables = read(f).match(/<table className="[^"]*vt-h-stack[^"]*">[\s\S]*?<\/table>/g) ?? [];
    assert.ok(tables.length > 0, `${f} has a stacked table`);
    for (const t of tables) {
      const head = [...t.matchAll(/<th\b[^>]*>([^<]+)<\/th>/g)].map((m) => m[1]);
      const cells = [...t.slice(t.indexOf("<tbody>")).matchAll(/<td\b([^>]*)/g)].map((m) => m[1]).filter((a) => !a.includes("colSpan"));
      const bare = cells.slice(1).filter((a) => !/data-l="|data-wide=""/.test(a));
      assert.deepEqual(bare, [], `${f}: a cell without a label`);
      for (const [, l] of t.matchAll(/data-l="([^"]+)"/g)) assert.ok(head.includes(l), `${f}: "${l}" is not one of the table's headings`);
    }
  }
});

test("the screener and the ETF tables fit an upright phone: tight cells, no spare columns, no idle arrows", () => {
  assert.match(blocks(read("house.css"), "(max-width: 639px)"), /\.vt-h-roomy \{ display: none; \}/);
  for (const [f, tables] of [["pages/scanner.tsx", 1], ["pages/ETFBuilderView.tsx", 2]] as const) {
    const tight = read(f).match(/<table className="[^"]*vt-h-tight[^"]*">[\s\S]*?<\/table>/g) ?? [];
    assert.equal(tight.length, tables, f);
    // a column hidden on a phone is hidden with its heading
    for (const t of tight) assert.equal((t.match(/<th [^>]*vt-h-roomy/g) ?? []).length, (t.match(/<td [^>]*vt-h-roomy/g) ?? []).length, f);
  }
  assert.match(blocks(read("house.market.css"), "(max-width: 639px)"), /\.vt-h-screen-t th:not\(\[aria-sort\]\) svg \{ display: none; \}/);
  assert.match(blocks(read("house.trade.css"), "(max-width: 639px)"), /\.vt-h-seg > button \{ flex: 0 1 auto; padding: 0 clamp\(6px, 2\.6vw, 16px\); \}/);
});

test("columns on a data page never break a figure in two", () => {
  assert.match(blocks(read("house.site.css"), "(min-width: 640px)"), /\.vt-filings-page \.vt-filings-table td \{ word-break: normal; overflow-wrap: break-word; \}/);
});

test("the owner's cards and the signal cards are never wider than a 360 px phone", () => {
  const css = read("index.css");
  assert.match(css, /@media \(max-width: 639px\) \{ \.vt-ck-grid \{ grid-template-columns: minmax\(0, 1fr\); \} \}/);
  assert.match(css, /\.vt-sigprod-grid \{ display: grid; grid-template-columns: minmax\(0, 1fr\)/);
});

test("Data quality: a source's name and its note are one item beside the label", () => {
  const page = read("pages/qualityDashboard.tsx");
  for (const l of ["Source", "Layer"]) {
    const cell = page.slice(page.indexOf(`<td data-l="${l}">`)).split("</td>")[0].replace(/\{\/\*[\s\S]*?\*\/\}/g, "");
    assert.match(cell, /^<td data-l="\w+">\s*<div style=\{\{ minWidth: 0, textAlign: "left" \}\}>/, l);
  }
});
