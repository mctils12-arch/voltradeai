// The open card's live words (lib/liveCard.ts). Run: npx tsx --test client/src/lib/liveCard.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { LIVE_CARD_MS, LiveCards, type LiveCardLike } from "./liveCard.js";

function rig() {
  let beat: (() => void) | null = null, setting: (() => void) | null = null;
  const r = { hidden: false, ms: 0, beat: () => beat?.(), setting: () => setting?.(), running: () => beat !== null };
  const store = new LiveCards({
    every: (fn, ms) => { beat = fn; r.ms = ms; return () => { beat = null; }; },
    hidden: () => r.hidden,
    onSetting: (fn) => { setting = fn; return () => { setting = null; }; },
  });
  return { r, store };
}
const card = (refresh?: LiveCardLike["refresh"]): LiveCardLike => ({ title: "ISS", subtitle: "", body: "", stats: [{ label: "Alt", value: "click" }], refresh });
const alt = (c: LiveCardLike) => c.stats?.[0].value;

test("a card with nothing to refresh is handed back untouched", () => {
  const { store } = rig(), c = card();
  assert.equal(store.face(c), c);
});

test("the open card is written again every second, and its parts hear only a real change", () => {
  const { r, store } = rig();
  let now = "1", heard = 0;
  const c = card(() => ({ stats: [{ label: "Alt", value: now }] }));
  const off = store.subscribe(() => { heard++; });
  assert.equal(r.ms, LIVE_CARD_MS);
  assert.equal(LIVE_CARD_MS, 1000);
  const first = store.face(c);
  assert.equal(alt(first), "1", "not the click's value, from the first paint on");
  assert.equal(first.title, "ISS", "what refresh does not name stays");
  r.beat();
  assert.equal(heard, 0, "same words: nothing is redrawn");
  assert.equal(store.face(c), first, "a stable object, as useSyncExternalStore needs");
  now = "2";
  r.beat();
  assert.equal(heard, 1);
  assert.equal(alt(store.face(c)), "2");
  off();
  assert.equal(r.running(), false, "no card on screen, no clock");
});

test("a hidden tab waits; a changed setting does not", () => {
  const { r, store } = rig();
  let now = "408 km", heard = 0;
  const c = card(() => ({ stats: [{ label: "Alt", value: now }] }));
  store.subscribe(() => { heard++; });
  store.face(c);
  r.hidden = true;
  now = "254 mi";
  r.beat();
  assert.equal(heard, 0);
  r.setting();
  assert.equal(heard, 1);
  assert.equal(alt(store.face(c)), "254 mi");
});

test("nothing newer to say keeps the last words, and a failing refresh never breaks the card", () => {
  const { r, store } = rig();
  let step = 0;
  const c = card(() => { step++; if (step === 1) return { subtitle: "live" }; if (step === 2) return null; throw new Error("feed gone"); });
  const warn = console.warn;
  console.warn = () => { /* the store says so once a second; not in the test's output */ };
  try {
    store.subscribe(() => assert.fail("nothing changed"));
    store.face(c);
    r.beat();
    r.beat();
    assert.equal(store.face(c).subtitle, "live");
  } finally { console.warn = warn; }
});

test("the page draws the card's words through the live parts, never by setting the card again each second", () => {
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");
  assert.ok((page.match(/<LiveCard card=\{detail\}>/g) ?? []).length >= 4, "bar, header, chips and details");
  for (const kind of ["shipCardFace(", "satCardFace("]) assert.ok(page.includes(kind), kind);
});
