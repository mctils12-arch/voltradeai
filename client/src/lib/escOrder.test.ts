// Escape closes one thing at a time (lib/escOrder.ts). Run: npx tsx --test client/src/lib/escOrder.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { EscOrder, onEscapeFirst, type EscPanel } from "./escOrder.js";

const NONE: Record<EscPanel, boolean> = { layers: false, card: false, timeMachine: false, analyst: false, rawInfo: false };
const read = (rel: string) => readFileSync(new URL(rel, import.meta.url), "utf-8");

test("the last thing opened is the one Escape closes, then the one before it", () => {
  const o = new EscOrder();
  assert.equal(o.top(false), null);
  o.sync({ ...NONE, analyst: true });
  o.sync({ ...NONE, analyst: true, card: true });
  assert.equal(o.top(false), "card", "a card opened over the open analyst");
  o.sync({ ...NONE, analyst: true });
  assert.equal(o.top(false), "analyst");
  o.sync({ ...NONE, card: true });
  o.sync({ ...NONE, card: true, analyst: true });
  assert.equal(o.top(false), "analyst", "and the other way round");
  o.sync(NONE);
  assert.equal(o.top(false), null);
});

test("the layers sheet closes on a phone only, where it covers the map", () => {
  const o = new EscOrder();
  o.sync({ ...NONE, card: true });
  o.sync({ ...NONE, card: true, layers: true });
  assert.equal(o.top(true), "layers");
  assert.equal(o.top(false), "card");
});

test("a full-screen view takes the key before the page hears it", () => {
  let heard: ((e: KeyboardEvent) => void) | null = null, opts: unknown = null, closed = 0;
  const target = {
    addEventListener: (_t: string, fn: unknown, o: unknown) => { heard = fn as typeof heard; opts = o; },
    removeEventListener: () => { heard = null; },
  } as unknown as Window;
  const off = onEscapeFirst(() => { closed++; }, target);
  assert.deepEqual(opts, { capture: true }, "before the page's own listener on the same window");
  const did: string[] = [];
  const key = (k: string) => heard?.({ key: k, preventDefault: () => did.push("prevent"), stopPropagation: () => did.push("stop") } as unknown as KeyboardEvent);
  key("a");
  assert.equal(closed, 0);
  key("Escape");
  assert.equal(closed, 1);
  assert.deepEqual(did, ["prevent", "stop"]);
  off();
  assert.equal(heard, null);
});

test("wiring: the page asks the order and closes one thing; the search, the analyst and Google 3D keep their own key", () => {
  const page = read("../pages/datamap.tsx");
  const esc = page.slice(page.indexOf("// Escape closes card / tooltip"), page.indexOf("// ONE DECISION PER TAP"));
  assert.match(esc, /if \(e\.key !== "Escape" \|\| e\.defaultPrevented\) return;/);
  assert.match(esc, /switch \(escOrderRef\.current\.top\(window\.innerWidth < 768\)\)/);
  for (const id of ["analyst", "timeMachine", "rawInfo", "layers", "card"]) assert.match(esc, new RegExp(`case "${id}":[^]*?(?:return|break);`), id);
  assert.match(read("../components/Google3dView.tsx"), /onEscapeFirst\(close\)/);
  for (const f of ["../components/MapSearch.tsx", "../components/AnalystPane.tsx"]) {
    assert.match(read(f), /e\.key [!=]== "Escape"[^]{0,120}e\.preventDefault\(\);\s*e\.stopPropagation\(\);/, f);
  }
});
