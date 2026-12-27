// The DOM side of the auto-hiding map controls (rule: lib/chromeAutoHide.ts).
//
// attachChromeAutoHide(root) listens on the map page element (pointer, touch,
// focus) and the document (keys), runs the idle clock on a timer, and writes
// ONE attribute, root[data-vt-chrome] = "shown" | "hidden"; index.css turns
// that into the fade (opacity + pointer-events). While hidden every fading
// element is also `inert` (no focus, no click, out of the accessibility
// tree). Showing is synchronous inside the event handler, so:
//   - a Tab keydown removes `inert` before the browser moves focus, and the
//     keyboard user lands on a control that is already back;
//   - a mouse moving onto a faded control (the Legend) brings it back before
//     the press.
// A press that lands on a faded control while hidden is swallowed (capture
// phase, every event of that gesture), so the map never sees it.
// Never a map event (Law I). Returns the teardown.

import {
  CHROME_CONTROL_SELECTOR, CHROME_FADE_SELECTOR, CHROME_TICK_MS, holdsFrom, initialChrome, nearAny, onActivity,
  swallowTap, tick, type Box, type ChromeActivity, type ChromeHold, type ChromeState,
} from "./chromeAutoHide";

export interface ChromeAutoHideDebug { state(): ChromeState & { holds: ChromeHold[] } }

const TEXT_ENTRY = 'input:not([type="button"]):not([type="checkbox"]):not([type="radio"]):not([type="range"]), textarea, select, [contenteditable="true"]';
/** the events of one swallowed gesture (pointerdown starts it, the click or a timeout ends it) */
const GESTURE_EVENTS = ["pointerup", "mousedown", "mouseup", "click", "dblclick", "touchstart", "touchend", "contextmenu"] as const;
const SWALLOW_MAX_MS = 800;

export function attachChromeAutoHide(root: HTMLElement, opts: { now?: () => number } = {}): () => void {
  const now = opts.now ?? (() => Date.now());
  const doc = root.ownerDocument;
  let st = initialChrome(now());
  let lastHolds: ChromeHold[] = [];
  let hoverEl: Element | null = null;
  let pressedOnControl = false;
  let swallowUntil = 0;
  /** the last pointer input was a touch (a finger cannot hover: see the legend-touch hold) */
  let lastWasTouch = false;

  const fading = (): HTMLElement[] => Array.from(root.querySelectorAll<HTMLElement>(CHROME_FADE_SELECTOR))
    // only the top-level fading elements (one nested inside another fades with it)
    .filter((el) => !el.parentElement?.closest(CHROME_FADE_SELECTOR));
  const boxes = (): Box[] => fading().map((el) => el.getBoundingClientRect())
    .map((r) => ({ left: r.left, top: r.top, right: r.right, bottom: r.bottom }));

  const write = () => {
    const v = st.shown ? "shown" : "hidden";
    if (root.getAttribute("data-vt-chrome") !== v) root.setAttribute("data-vt-chrome", v);
    for (const el of fading()) {
      if (st.shown) { if (el.hasAttribute("inert")) el.removeAttribute("inert"); }
      else if (!el.hasAttribute("inert")) el.setAttribute("inert", "");
    }
  };
  const set = (next: ChromeState) => {
    const changed = next.shown !== st.shown;
    st = next;
    if (changed) write();
  };
  const act = (a: ChromeActivity) => set(onActivity(st, a, now()));

  const isControl = (el: Element | null): boolean => {
    if (!el || !root.contains(el)) return false;
    const c = el.closest(CHROME_CONTROL_SELECTOR);
    return !!c && root.contains(c) && c !== root;
  };
  const snapshot = () => {
    const active = doc.activeElement;
    let focusInControl = false;
    if (active && active !== doc.body && root.contains(active) && isControl(active)) {
      focusInControl = active.matches(TEXT_ENTRY) || safeMatches(active, ":focus-visible");
    }
    return holdsFrom({
      panelOpen: root.getAttribute("data-vt-panel-open") === "true",
      analystOpen: root.getAttribute("data-vt-analyst-open") === "true",
      timeMachineOpen: root.getAttribute("data-vt-timescrub-open") === "true",
      cardOpen: !!root.querySelector(".vt-site-card:not(.vt-site-card-min)"),
      settingsOpen: !!root.querySelector("[data-vt-map-settings-pop]"),
      dialogOpen: !!root.querySelector('[role="dialog"]:not(.vt-site-card-min)'),
      focusInControl,
      pressedOnControl,
      mouseOverControl: isControl(hoverEl),
      legendOpenAfterTouch: lastWasTouch && !!root.querySelector(".vt-legend-float .vt-legend-body"),
    });
  };

  const onMove = (e: PointerEvent) => {
    lastWasTouch = e.pointerType === "touch";
    if (e.pointerType === "touch") { act({ kind: "touch" }); return; }
    hoverEl = e.target as Element | null;
    act({ kind: "mouse-move", near: st.shown || nearAny(e.clientX, e.clientY, boxes()) });
  };
  const onOver = (e: PointerEvent) => { if (e.pointerType !== "touch") hoverEl = e.target as Element | null; };
  const onLeave = () => { hoverEl = null; };
  const onDown = (e: PointerEvent) => {
    lastWasTouch = e.pointerType === "touch";
    if (swallowTap(st, e.clientX, e.clientY, boxes())) {
      // a press on a faded control: the controls come back, the map never sees the press
      e.preventDefault();
      e.stopPropagation();
      swallowUntil = now() + SWALLOW_MAX_MS;
      act({ kind: "press" });
      return;
    }
    pressedOnControl = isControl(e.target as Element | null);
    act(e.pointerType === "touch" ? { kind: "touch" } : { kind: "press" });
  };
  const onUp = () => { pressedOnControl = false; };
  const swallow = (e: Event) => {
    if (now() > swallowUntil) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "click") swallowUntil = 0;
  };
  const onTouch = () => act({ kind: "touch" });
  const onKey = () => act({ kind: "key" });
  const onFocus = (e: FocusEvent) => { if (isControl(e.target as Element | null)) act({ kind: "focus" }); };

  const timer = setInterval(() => {
    lastHolds = snapshot();
    set(tick(st, now(), lastHolds));
    if (!st.shown) write(); // a control mounted while hidden (the Legend after the map loads) is made inert too
  }, CHROME_TICK_MS);

  const cap = { capture: true } as const;
  const capActive = { capture: true, passive: false } as const;
  root.addEventListener("pointermove", onMove, cap);
  root.addEventListener("pointerover", onOver, cap);
  root.addEventListener("pointerleave", onLeave);
  root.addEventListener("pointerdown", onDown, capActive);
  root.addEventListener("pointerup", onUp, cap);
  root.addEventListener("pointercancel", onUp, cap);
  for (const t of GESTURE_EVENTS) root.addEventListener(t, swallow, capActive);
  root.addEventListener("touchstart", onTouch, { capture: true, passive: true });
  root.addEventListener("focusin", onFocus);
  doc.addEventListener("keydown", onKey, cap);
  write();
  (globalThis as { __vtChrome?: ChromeAutoHideDebug }).__vtChrome = { state: () => ({ ...st, holds: lastHolds }) };

  return () => {
    clearInterval(timer);
    root.removeEventListener("pointermove", onMove, cap);
    root.removeEventListener("pointerover", onOver, cap);
    root.removeEventListener("pointerleave", onLeave);
    root.removeEventListener("pointerdown", onDown, capActive);
    root.removeEventListener("pointerup", onUp, cap);
    root.removeEventListener("pointercancel", onUp, cap);
    for (const t of GESTURE_EVENTS) root.removeEventListener(t, swallow, capActive);
    root.removeEventListener("touchstart", onTouch, { capture: true });
    root.removeEventListener("focusin", onFocus);
    doc.removeEventListener("keydown", onKey, cap);
    root.removeAttribute("data-vt-chrome");
    for (const el of fading()) el.removeAttribute("inert");
    delete (globalThis as { __vtChrome?: ChromeAutoHideDebug }).__vtChrome;
  };
}

function safeMatches(el: Element, sel: string): boolean {
  try { return el.matches(sel); } catch (e: unknown) { void e; return false; }
}
