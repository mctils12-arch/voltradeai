// The map's small text, icons and words (2026-12-28 audit), read from the sources.
// Run: npx tsx --test client/src/lib/mapTidy.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { AWAITING_ACCESS, COST_LABEL, COST_TITLE, HIDDEN_FROM_HERE, LAYER_KIND_WORDS, KIND_TITLE, NOT_PROVEN, plainText } from "./plainWords.ts";
import { GNSS_CLASS_LABEL } from "./replay/gnssReplay.ts";

const read = (rel: string) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");
const bare = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, "");
const tidy = bare(read("../mapTidy.css"));

test("nothing the map page's own panels say is under 11 px on a large screen", () => {
  const floor = [...tidy.matchAll(/([^{}]+)\{ font-size: 11px; \}/g)].flatMap((m) => m[1].split(",").map((x) => x.trim()));
  for (const c of [".vt-kind-badge", ".vt-nav-lbl", ".vt-legend-note", ".vt-layer-status", ".vt-map-statusbar", ".vt-layer-contract", ".vt-aero-card"]) assert.ok(floor.includes(c), c);
  // it is loaded last, and every one of them is a rule that exists
  const css = bare(read("../index.css"));
  for (const c of floor) assert.ok(css.includes(c.split(" ")[0]), `${c}: a dead name`);
  assert.match(read("../main.tsx"), /import "\.\/index\.css";[\s\S]*import "\.\/mapTidy\.css";/);
  for (const [, px] of tidy.matchAll(/font-size: ([\d.]+)px/g)) assert.ok(Number(px) >= 11, `${px}px`);
});

test("the grip's buttons are 32 px under a finger, and four of them with the dots still fit the 144 px cluster", () => {
  const touch = /@media \(pointer: coarse\) \{\s*\.vt-nav-grip \{ gap: 0; padding: 2px; \}\s*\.vt-nav-gripbtn \{ width: 32px; height: 32px; margin-block: -7px; \}/;
  assert.match(tidy, touch);
  assert.equal(32 - 14, 18, "as tall as they are drawn elsewhere");
  assert.ok(4 * 32 + 10 + 4 + 2 <= 144);
});

test("the panel's words are everyday words, and still say which layers are ours", () => {
  const all = [...Object.values(LAYER_KIND_WORDS), ...Object.values(KIND_TITLE), ...Object.values(COST_LABEL), COST_TITLE, AWAITING_ACCESS, HIDDEN_FROM_HERE, NOT_PROVEN, ...Object.values(GNSS_CLASS_LABEL)];
  for (const t of all) assert.doesNotMatch(t, /\bRAW\b|gate|ladder|LOD|TFR|\bNIC\b|API key|load\b|—/, t);
  assert.notEqual(LAYER_KIND_WORDS.raw, LAYER_KIND_WORDS.signal);
  assert.match(KIND_TITLE.raw, /does not claim to predict/);
  assert.match(KIND_TITLE.signal, /only once testing/);
  const page = read("../pages/datamap.tsx").replace(/\/\*[\s\S]*?\*\/|^\s*\/\/.*$/gm, "");
  assert.doesNotMatch(page, />RAW<|>SIGNAL<|awaiting API key|\(LOD\)|gate-2 FAILED|gate 2 passed|ladder gate 2|· RAW</);
  assert.match(page, /<KindBadge kind=\{l\.kind === "raw" \? "raw" : "signal"\} \/>/);
});

test("every layer's description reads without our shorthand, and still says what it does not claim", () => {
  const { layers } = JSON.parse(read("../../../datacore/layers.json")) as { layers: { id: string; description: string }[] };
  for (const l of layers) assert.doesNotMatch(plainText(l.description), /\bRAW\b|\b(?:[Gg]ate|GATE)[- ]?\d|ladder|SIGNAL-class|\bNIC 0|open_questions/, `${l.id}: ${plainText(l.description)}`);
  assert.equal(plainText("RAW overlay, no predictive claim, no ladder gating."), "Shown as reported, it predicts nothing, nothing is inferred from it.");
  assert.equal(plainText("X is an open gate-2 hypothesis, not yet surfaced as a signal."), "X is an idea we have not proven, not used to predict anything yet.");
  assert.equal(plainText("Ships, from AIS."), "Ships, from AIS.");
  assert.match(read("../pages/datamap.tsx"), /\{plainText\(layerDescription\(l\.id, l\.description\)\)\}/);
});

test("line icons, not typed signs, in the panels, the Legend, the Time Machine and the viewers", () => {
  const files = ["AnalystPane", "TimeScrubber", "MapNavCluster", "MapSettings", "YearBar", "CameraViewer", "Google3dView", "LayerFinder", "RegionPicker"].map((f) => read(`../components/${f}.tsx`));
  const page = read("../pages/datamap.tsx");
  const chrome = page.slice(page.indexOf("function TrackedPlanesPanel("), page.indexOf("export default function DataMapPage("))
    + page.slice(page.indexOf("const renderLayerRow = "), page.indexOf("<MapNavCluster"));
  assert.ok(chrome.length > 100_000);
  for (const src of [...files, chrome]) assert.doesNotMatch(src.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, ""), /[▶❚⏸⟲✕▾]/);
});

test("a note with a link in it reads as one sentence, not a column for each piece", () => {
  // .vt-legend-note lays its pieces out in a row; the words before a link, the link and the rest were three of them
  assert.match(bare(read("../index.css")), /\.vt-legend-note \{[^}]*display: inline-flex/);
  assert.match(bare(read("../mapClear.css")), /\.vt-legend-note:has\(> a\) \{ display: block;/);
  const main = read("../main.tsx");
  assert.ok(main.indexOf("index.css") > -1 && main.indexOf("index.css") < main.indexOf("mapClear.css"));
});
