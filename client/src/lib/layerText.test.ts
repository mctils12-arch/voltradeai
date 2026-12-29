import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { layerDescription, layerSource } from "./layerText.ts";

const layers = JSON.parse(readFileSync("datacore/layers.json", "utf8")).layers as Array<{ id: string; description?: string; source?: string }>;

test("no layer's row shows a gate, a ladder, a file name or a key name, and every one still says something", () => {
  for (const l of layers) {
    const d = layerDescription(l.id, l.description), s = layerSource(l.source);
    if (l.description) assert.ok(d.length > 15, `${l.id}: "${d}"`);
    if (l.source) assert.ok(s.length > 1, `${l.id}: "${s}"`);
    assert.doesNotMatch(`${d}\n${s}`, /\bRAW\b/, l.id);
    assert.doesNotMatch(`${d}\n${s}`, /\bgate[- ]?\d|\bgated\b|\bladder\b|_KEY\b|tripwire|\binference\b|research\/|\.md\b|hypothes|archive root/i, l.id);
  }
});

test("a warning inside a dropped note is kept; an ordinary description is untouched", () => {
  assert.equal(layerDescription("x", "Shows wind. RAW overlay, no predictive claim; not for flight planning."), "Shows wind. Not for flight planning. We make no forecast from it.");
  assert.equal(layerDescription("x", "RAW overlay: a ship stopped near a cable."), "A ship stopped near a cable.");
  assert.equal(layerDescription("x", "Every dam in the US."), "Every dam in the US.");
  assert.equal(layerSource("Wikidata (CC0 1.0), curated through a quality gate"), "Wikidata (CC0 1.0)");
});
