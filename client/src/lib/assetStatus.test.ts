// Shared asset-status registry (client/src/lib/assetStatus.ts). Run:
// npx tsx --test client/src/lib/assetStatus.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import {
  ASSET_STATUS_ORDER, ASSET_STATUS_LABEL, ASSET_STATUS_TOKEN, ASSET_STATUS_COLOR, ASSET_STATUS_DASH, ASSET_STATUS_LINE_OPACITY,
  ASSET_STATUS_LEGEND_BORDER, SODIR_PHASE_STATUS, sodirPhaseStatus, sodirPhaseExpression, isAssetStatus, sinceWords,
  WELL_STATUS_ORDER, WELL_STATUS_COLOR, WELL_STATUS_TOKEN, WELL_STATUS_LABEL, isWellStatus, STATUS_MARK, statusIconName,
} from "./assetStatus.ts";
import { DESIGN_TOKEN_VALUE } from "./designTokens.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const indexCss = readFileSync(path.resolve(here, "../index.css"), "utf8");
const designMd = readFileSync(path.resolve(here, "../../../DESIGN.md"), "utf8");
/** The map's dark base (datamap.tsx background layer = DESIGN.md --bg-primary). */
const MAP_BASE = "#050a13";

function luminance(hex: string): number {
  const c = hex.replace("#", "").match(/../g)!.map((h) => parseInt(h, 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

test("six classes, unknown its own class, every class labelled, styled and coloured", () => {
  assert.deepEqual([...ASSET_STATUS_ORDER], ["operating", "construction", "proposed", "shut_in", "abandoned", "unknown"]);
  for (const s of ASSET_STATUS_ORDER) {
    assert.ok(ASSET_STATUS_LABEL[s].length > 5, s);
    assert.ok(Array.isArray(ASSET_STATUS_DASH[s]) && ASSET_STATUS_DASH[s].length >= 2, s);
    assert.ok(ASSET_STATUS_LINE_OPACITY[s] > 0 && ASSET_STATUS_LINE_OPACITY[s] <= 1, s);
    assert.ok(["solid", "dashed", "dotted"].includes(ASSET_STATUS_LEGEND_BORDER[s]), s);
  }
  assert.equal(new Set(ASSET_STATUS_ORDER.map((s) => ASSET_STATUS_COLOR[s])).size, ASSET_STATUS_ORDER.length, "distinct colours");
  assert.ok(!/unknown/i.test(ASSET_STATUS_LABEL.unknown), "the card word for the class never reads 'unknown'");
  assert.equal(isAssetStatus("shut_in"), true);
  assert.equal(isAssetStatus("standing"), false);
});

test("not-built lines are dashed, built ones solid: construction and proposed differ from operating", () => {
  const solid = JSON.stringify([1, 0]);
  assert.equal(JSON.stringify(ASSET_STATUS_DASH.operating), solid);
  for (const s of ["construction", "proposed", "shut_in", "abandoned"] as const) assert.notEqual(JSON.stringify(ASSET_STATUS_DASH[s]), solid, s);
  assert.equal(ASSET_STATUS_LEGEND_BORDER.construction, "dashed");
  assert.equal(ASSET_STATUS_LEGEND_BORDER.proposed, "dashed");
});

test("every status colour is a DESIGN.md theme token, with the value index.css and DESIGN.md state", () => {
  for (const s of ASSET_STATUS_ORDER) {
    const tok = ASSET_STATUS_TOKEN[s];
    const v = DESIGN_TOKEN_VALUE[tok];
    assert.equal(ASSET_STATUS_COLOR[s], v);
    assert.match(indexCss, new RegExp(`${tok}:\\s*${v}`, "i"), `${tok} in index.css`);
    assert.ok(designMd.includes(`\`${tok}\` | \`${v}\``), `${tok} in DESIGN.md`);
  }
});

test("every status colour reads on the map's dark base (WCAG non-text contrast >= 3:1)", () => {
  for (const s of ASSET_STATUS_ORDER) {
    const r = contrast(ASSET_STATUS_COLOR[s], MAP_BASE);
    assert.ok(r >= 3, `${s} ${ASSET_STATUS_COLOR[s]} on ${MAP_BASE}: ${r.toFixed(2)}`);
  }
});

test("wells-only `completed`: its own token colour, label and contrast; never the operating colour or words", () => {
  assert.deepEqual(WELL_STATUS_ORDER.filter((s) => s !== "completed"), [...ASSET_STATUS_ORDER]);
  assert.equal(WELL_STATUS_TOKEN.completed, "--accent-bright");
  assert.equal(WELL_STATUS_COLOR.completed, DESIGN_TOKEN_VALUE["--accent-bright"]);
  assert.notEqual(WELL_STATUS_COLOR.completed, WELL_STATUS_COLOR.operating);
  assert.equal(new Set(WELL_STATUS_ORDER.map((s) => WELL_STATUS_COLOR[s])).size, WELL_STATUS_ORDER.length);
  assert.match(WELL_STATUS_LABEL.completed, /does not say whether it is producing/);
  assert.match(WELL_STATUS_LABEL.operating, /as the register states/);
  const r = contrast(WELL_STATUS_COLOR.completed, MAP_BASE);
  assert.ok(r >= 3, `completed ${WELL_STATUS_COLOR.completed} on ${MAP_BASE}: ${r.toFixed(2)}`);
  assert.equal(isWellStatus("completed"), true);
  assert.equal(isAssetStatus("completed"), false, "pipelines and platforms keep six classes");
});

test("Sodir phase decode: the table, any case, and anything else is unknown (never guessed)", () => {
  assert.equal(sodirPhaseStatus("In Service"), "operating");
  assert.equal(sodirPhaseStatus("SHUT DOWN"), "shut_in");
  assert.equal(sodirPhaseStatus("Abandoned In Place"), "abandoned");
  assert.equal(sodirPhaseStatus("Partly Removed"), "abandoned");
  assert.equal(sodirPhaseStatus("Installation"), "construction");
  assert.equal(sodirPhaseStatus("Future"), "proposed");
  assert.equal(sodirPhaseStatus("Something new"), "unknown");
  assert.equal(sodirPhaseStatus(undefined), "unknown");
  const e = sodirPhaseExpression("ph");
  for (const [k, v] of Object.entries(SODIR_PHASE_STATUS)) assert.equal(e[e.indexOf(k) + 1], v);
  assert.equal(e[e.length - 1], "unknown");
});

/** Pairs of statuses in one point layer that a reader cannot tell apart: colour contrast under 3:1 AND the same mark. */
function indistinguishable(order: readonly string[], color: Record<string, string>, mark: Record<string, string>): string[] {
  const bad: string[] = [];
  for (let i = 0; i < order.length; i++) {
    for (let j = i + 1; j < order.length; j++) {
      const [a, b] = [order[i], order[j]];
      const r = contrast(color[a], color[b]);
      if (r < 3 && mark[a] === mark[b]) bad.push(`${a}/${b} ${r.toFixed(2)}`);
    }
  }
  return bad;
}

test("every two statuses in one point layer differ by 3:1 or by their mark (lead's rule 2026-12-08)", () => {
  // the control: colour alone (every mark the same) fails, e.g. completed #7cc4ff vs construction #4d9fff at 1.45
  const noMarks = Object.fromEntries(WELL_STATUS_ORDER.map((s) => [s, "none"]));
  const colourOnly = indistinguishable(WELL_STATUS_ORDER, WELL_STATUS_COLOR, noMarks);
  assert.ok(colourOnly.some((p) => p.startsWith("construction/completed") || p.startsWith("completed/construction")), colourOnly.join(", "));
  // the rule holds with the marks, for platforms (six classes) and wells (seven)
  assert.deepEqual(indistinguishable(ASSET_STATUS_ORDER, ASSET_STATUS_COLOR, STATUS_MARK), []);
  assert.deepEqual(indistinguishable(WELL_STATUS_ORDER, WELL_STATUS_COLOR, STATUS_MARK), []);
  assert.equal(new Set(WELL_STATUS_ORDER.map((s) => STATUS_MARK[s])).size, WELL_STATUS_ORDER.length, "one mark per status");
  assert.equal(STATUS_MARK.unknown, "none");
  assert.equal(statusIconName("vt-well-development", "abandoned"), "vt-well-development--abandoned");
});

test("sinceWords reads a year from a source date and nothing from nothing", () => {
  assert.equal(sinceWords("2019-04-01"), ", since 2019");
  assert.equal(sinceWords(null), "");
  assert.equal(sinceWords("n/a"), "");
});
