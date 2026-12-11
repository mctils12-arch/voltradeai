// Auto-hiding map controls: the rule (lib/chromeAutoHide.ts) and the CSS that renders it.
// Run: npx tsx --test client/src/lib/chromeAutoHide.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  CHROME_FADE_SELECTOR, CHROME_IDLE_MS, CHROME_NEAR_PX, boxDistance, holdsFrom, initialChrome, nearAny, onActivity,
  swallowTap, tick, type ChromeSnapshot,
} from "./chromeAutoHide.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const none: ChromeSnapshot = {
  panelOpen: false, analystOpen: false, timeMachineOpen: false, cardOpen: false, railMenuOpen: false,
  dialogOpen: false, focusInControl: false, pressedOnControl: false, mouseOverControl: false,
  legendOpenAfterTouch: false,
};
const T = 1_000_000;

test("idle: shown at start, faded after ~3 s of nothing, not a moment before", () => {
  let s = initialChrome(T);
  assert.equal(CHROME_IDLE_MS, 3000);
  s = tick(s, T + CHROME_IDLE_MS - 1, []);
  assert.equal(s.shown, true);
  s = tick(s, T + CHROME_IDLE_MS, []);
  assert.equal(s.shown, false);
});

test("while shown, any pointer move, touch, key or focus restarts the clock", () => {
  for (const a of [{ kind: "mouse-move", near: false }, { kind: "touch" }, { kind: "key" }, { kind: "focus" }, { kind: "press" }] as const) {
    let s = initialChrome(T);
    s = onActivity(s, a, T + 2500);
    s = tick(s, T + 3500, []);
    assert.equal(s.shown, true, `${a.kind} restarted the clock`);
    s = tick(s, T + 2500 + CHROME_IDLE_MS, []);
    assert.equal(s.shown, false, `${a.kind}: the full idle time after it`);
  }
});

test("while faded: a mouse in the middle leaves the map clear; near a control, a touch, a key, focus or a press bring them back", () => {
  const faded = tick(initialChrome(T), T + CHROME_IDLE_MS, []);
  assert.equal(faded.shown, false);
  assert.equal(onActivity(faded, { kind: "mouse-move", near: false }, T + 4000).shown, false);
  for (const a of [{ kind: "mouse-move", near: true }, { kind: "touch" }, { kind: "key" }, { kind: "focus" }, { kind: "press" }] as const) {
    const s = onActivity(faded, a, T + 4000);
    assert.equal(s.shown, true, a.kind);
    assert.equal(s.lastActiveMs, T + 4000, `${a.kind}: the clock starts again`);
  }
});

test("holds: never fades while any applies; a hold that appears while faded brings them back; the idle time runs after it ends", () => {
  const keys = Object.keys(none) as Array<keyof ChromeSnapshot>;
  for (const k of keys) {
    const holds = holdsFrom({ ...none, [k]: true });
    assert.equal(holds.length, 1, k);
    let s = initialChrome(T);
    for (let t = T; t <= T + 20_000; t += 200) s = tick(s, t, holds);
    assert.equal(s.shown, true, `${k} holds`);
    const faded = tick(initialChrome(T), T + CHROME_IDLE_MS, []);
    assert.equal(tick(faded, T + 5000, holds).shown, true, `${k} appearing while faded shows them`);
    // released at T+20s: shown until T+23s
    assert.equal(tick(s, T + 20_000 + CHROME_IDLE_MS - 1, []).shown, true);
    assert.equal(tick(s, T + 20_000 + CHROME_IDLE_MS, []).shown, false);
  }
  assert.deepEqual(holdsFrom(none), []);
  assert.deepEqual(holdsFrom({ ...none, panelOpen: true, mouseOverControl: true }), ["layers-panel", "hover"]);
  // a phone: the Legend opened by a finger is being read, and a finger cannot hover over it
  assert.deepEqual(holdsFrom({ ...none, legendOpenAfterTouch: true }), ["legend-touch"]);
});

test("near: within 64 px of a faded control's box; a press on a faded control is swallowed, one on open map is not", () => {
  assert.equal(CHROME_NEAR_PX, 64);
  const rail = { left: 12, top: 12, right: 56, bottom: 56 };
  assert.equal(boxDistance(30, 30, rail), 0);
  assert.equal(boxDistance(120, 30, rail), 64);
  assert.equal(nearAny(120, 30, [rail]), true);
  assert.equal(nearAny(121, 30, [rail]), false);
  assert.equal(nearAny(30, 30, [{ left: 0, top: 0, right: 0, bottom: 0 }]), false, "a box with no size (display: none) is never near");
  const shown = initialChrome(T);
  const faded = tick(shown, T + CHROME_IDLE_MS, []);
  assert.equal(swallowTap(faded, 30, 30, [rail]), true, "on the faded button: only brings the controls back");
  assert.equal(swallowTap(faded, 59, 30, [rail]), true, "a finger's margin (4 px)");
  assert.equal(swallowTap(faded, 61, 30, [rail]), false);
  assert.equal(swallowTap(faded, 600, 400, [rail]), false, "open map: the tap goes to the map");
  assert.equal(swallowTap(shown, 30, 30, [rail]), false, "shown: the control takes its own press");
});

test("the CSS fades exactly CHROME_FADE_SELECTOR, hides from hit-testing, and drops the animation under reduced motion", () => {
  const css = fs.readFileSync(path.join(here, "..", "index.css"), "utf8");
  const list = CHROME_FADE_SELECTOR.split(",").map((x) => x.trim()).join(", ");
  const hidden = new RegExp(`\\.vt-map-page\\[data-vt-chrome="hidden"\\] :is\\(${list.replace(/[[\]().-]/g, "\\$&")}\\) \\{\\s*opacity: 0; pointer-events: none;`);
  assert.match(css, hidden);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\) \{[^}]*:is\(\[data-vt-rail-btn\], \.vt-rail-menu, \.vt-legend-float, \.vt-map-statusbar\) \{ transition: none; \}/);
  // the nav cluster and the layers button are not faded
  assert.ok(!/vt-map-nav|vt-map-fab/.test(CHROME_FADE_SELECTOR));
});
