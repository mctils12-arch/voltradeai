import { test } from "node:test";
import assert from "node:assert/strict";
import { graphicsFrom, graphicsNow, graphicsWords, isStrained, noteLoss } from "./graphicsState.ts";

// word for word from the owner's Chrome, Dec 28 2026, after its graphics had failed
const DISABLED = "Could not create a WebGL context, VENDOR = 0xffff, DEVICE = 0xffff, GL_VENDOR = Disabled, GL_RENDERER = Disabled, Sandboxed = yes, Optimus = no, AMD switchable = no, Reset notification strategy = 0x0000, ErrorMessage = BindToCurrentSequence failed: .";
const HELD = "Web page caused context loss and was blocked";

test("a browser with 3D switched off is told apart from a site that is held back", () => {
  assert.equal(graphicsFrom(true, ""), "ok");
  assert.equal(graphicsFrom(false, DISABLED), "off");
  assert.equal(graphicsFrom(false, HELD), "held");
  assert.equal(graphicsFrom(false, ""), "held", "no reason given: don't claim the browser is at fault");
});
test("asking gives the surface back and reads the browser's reason", () => {
  let lost = 0;
  const works = { addEventListener: () => {}, getContext: () => ({ getExtension: () => ({ loseContext: () => { lost++; } }) }) };
  assert.equal(graphicsNow(() => works as never), "ok");
  assert.equal(lost, 1);
  let tell: (e: unknown) => void = () => {};
  const off = { addEventListener: (_: string, f: (e: unknown) => void) => { tell = f; }, getContext: () => { tell({ statusMessage: DISABLED }); return null; } };
  assert.equal(graphicsNow(() => off as never), "off");
  assert.equal(graphicsNow(() => { throw new Error("no document"); }), "held");
});
test("where a reload can't help, the reader is told what does", () => {
  const w = graphicsWords("off");
  assert.equal(w.reload, false);
  assert.match(w.title, /Close and reopen/);
  assert.match(w.text, /Reloading this page won't help/);
  for (const g of ["ok", "off", "held"] as const) assert.doesNotMatch(JSON.stringify(graphicsWords(g)), /WebGL|GPU|chrome:|context/i);
});
test("the second failure within ten minutes makes the map go easy, and quiet ends it", () => {
  const m = new Map<string, string>(), store = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) };
  noteLoss(store, 1_000);
  assert.equal(isStrained(store, 2_000), false, "one can happen to anyone");
  noteLoss(store, 240_000);
  assert.equal(isStrained(store, 241_000), true);
  assert.equal(isStrained(store, 700_000), false, "the first is forgiven after ten minutes");
  m.set("vt-gl-losses", "not a list");
  assert.equal(isStrained(store, 1_000), false);
  assert.doesNotThrow(() => noteLoss(null, 1));
});
