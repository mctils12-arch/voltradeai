// A card's number boxes never cut a value (lib/cardChips.ts + .vt-card-stat). Run: npx tsx --test client/src/lib/cardChips.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CHIP_GAP_PX, chipStyles, chipWidthPx } from "./cardChips.js";
import type { CardRow } from "./liveCard.js";

const css = readFileSync(new URL("../index.css", import.meta.url), "utf-8").replace(/\/\*[\s\S]*?\*\//g, "");
const rule = (sel: string) => new RegExp(`(?:^|\\})\\s*\\${sel}\\s*\\{([^}]*)\\}`).exec(css)?.[1] ?? "";
const row = (...v: [string, string][]): CardRow[] => v.map(([label, value]) => ({ label, value }));
/** what the stylesheet's clamp() does at a card's inner width: boxes per line */
function perLine(stats: CardRow[], innerPx: number): number {
  const need = parseFloat(String((chipStyles(stats)[0] as Record<string, string>)["--vt-chip-row"]));
  if (need <= innerPx) return stats.length;
  return stats.every((s) => chipWidthPx(s) <= (innerPx - CHIP_GAP_PX) / 2) ? 2 : 1;
}
const INNER = 352 - 28;

test("short values keep one row; the audit's cut ones go two to a line", () => {
  assert.equal(perLine(row(["Alt mi", "254"], ["Spd mph", "17,139"], ["Incl", "51.6°"], ["Orbit time, min", "92.9"]), INNER), 4, "a satellite");
  assert.equal(perLine(row(["Ships now", "14"], ["Median stay", "6 d 11 h"], ["Shortest", "under 1 h"], ["Visits, 30 d", "1,204"]), INNER), 2, "a port");
  assert.equal(perLine(row(["Speed kt", "12"], ["Heading", "271°"]), INNER), 2);
});

test("each box asks for the width of its longest line, label or value", () => {
  assert.ok(chipWidthPx({ label: "A", value: "under 1 h" }) > chipWidthPx({ label: "A", value: "3" }));
  assert.ok(chipWidthPx({ label: "ORBIT TIME, MIN", value: "3" }) > chipWidthPx({ label: "Alt", value: "3" }));
  assert.equal(chipStyles([]).length, 0);
});

test("the stylesheet uses those widths and cuts nothing", () => {
  assert.match(rule(".vt-card-stats"), /display:\s*flex;[^}]*flex-wrap:\s*wrap/);
  assert.match(rule(".vt-card-stat"), /flex:\s*1 1 clamp\([^;]*var\(--vt-chip-w[^;]*var\(--vt-chip-row[^;]*50%/);
  for (const sel of [".vt-card-stat-l", ".vt-card-stat-v"]) {
    assert.ok(rule(sel), sel);
    assert.doesNotMatch(rule(sel), /ellipsis|nowrap|overflow:\s*hidden/, `${sel} wraps`);
    assert.match(rule(sel), /overflow-wrap:\s*anywhere/);
  }
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
  assert.match(page, /className="vt-card-stat" style=\{chips\[i\]\}/);
});
