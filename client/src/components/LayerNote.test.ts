// LayerNote: a layer's status note is compact and expandable, and nothing of it is removed.
// Run: npx tsx --test client/src/components/LayerNote.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { LAYER_NOTE_LINES, layerNoteClass } from "./LayerNote";
import { legendNoteIsCut } from "../lib/panelLayout";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (...p: string[]) => fs.readFileSync(path.join(here, "..", ...p), "utf8");

test("the note's classes: clamped and plain when it fits, marked when cut, open when opened", () => {
  assert.equal(layerNoteClass(false, false), "vt-layer-covnote vt-layer-note");
  assert.equal(layerNoteClass(false, true), "vt-layer-covnote vt-layer-note vt-note-long");
  assert.equal(layerNoteClass(true, true), "vt-layer-covnote vt-layer-note vt-note-open");
  assert.equal(layerNoteClass(true, false), "vt-layer-covnote vt-layer-note vt-note-open", "an opened note stays open if its text gets shorter");
  // the measurement is the Legend's own: a 15-line note in a 3-line box is cut, a 3-line note is not
  assert.equal(legendNoteIsCut(15 * 14, LAYER_NOTE_LINES * 14), true);
  assert.equal(legendNoteIsCut(3 * 14, LAYER_NOTE_LINES * 14), false);
});

test("the stylesheet clamps to the same number of lines the component states, and opening removes the clamp", () => {
  const css = read("index.css");
  const rule = css.slice(css.indexOf(".vt-layer-note {"), css.indexOf("}", css.indexOf(".vt-layer-note {")));
  assert.match(rule, new RegExp(`-webkit-line-clamp: ${LAYER_NOTE_LINES};`));
  assert.match(rule, /overflow: hidden;/);
  assert.match(css, /\.vt-layer-note\.vt-note-open \{ display: block; -webkit-line-clamp: unset; overflow: visible; \}/);
  assert.match(css, /\.vt-layer-note:focus-visible \{/, "a keyboard user can see where they are");
});

test("the layers panel renders every layer's status note through LayerNote, and the note keeps its whole text", () => {
  const page = read("pages", "datamap.tsx");
  assert.match(page, /\{!unwired && st\.note && <LayerNote text=\{st\.note\} \/>\}/);
  assert.ok(!/\{!unwired && st\.note && <span className="vt-layer-covnote">/.test(page), "no second, unclamped copy of the note");
  const comp = read("components", "LayerNote.tsx");
  // the text is rendered whole (the box is clamped, the text is not cut), a fitting note is not a button,
  // and a cut note opens by pointer and by keyboard
  assert.match(comp, /\{text\}\s*<\/span>/);
  assert.match(comp, /\.\.\.\(can \? \{ role: "button", tabIndex: 0, "aria-expanded": open,/);
  assert.match(comp, /e\.key === "Enter" \|\| e\.key === " "/);
  assert.ok(!/text\.slice|substring|…|\.\.\."/.test(comp.replace(/\/\/.*$/gm, "")), "the component never shortens the text itself");
});
