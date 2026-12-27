// AUTO-HIDING MAP CONTROLS (GridVision overhaul, Workstream C item 1;
// owner, verbatim: "Auto-hiding control rail. The left rail (fullscreen,
// 2D/3D, analyst, Time Machine, style presets) and the Legend are always on
// screen. Make them fade out after ~3 s with no pointer or touch over the
// map, and come back on any touch, mouse move near the edge, or tap on empty
// map. Never hide while a panel is open or a control is focused. Same
// behavior on desktop and phone." Target layout: the bottom-left status line
// "fades with the controls"; the touch controls (MapNavCluster) stay.
//
// WHAT FADES (CHROME_FADE_SELECTOR): the floating Legend (.vt-legend-float)
// and the status line (.vt-map-statusbar). The left rail the owner's words
// name is gone (2026-12-16): the analyst and Time Machine buttons open from
// the search sheet (their open-panel holds below are unchanged), the
// fullscreen and style buttons are in the Map settings popover behind the
// gear in the layers sheet, and the 2D/3D switch is in the nav cluster, so
// no rail button is left to fade.
// WHAT DOES NOT: the nav cluster (the owner keeps it at rest; the 2D/3D
// switch stopped fading when it moved into it), the search field, the layers
// button (top right, not in the owner's list: it is the one way into the
// layers panel and sits on the opposite edge), cards, panels, the Time
// Machine, banners.
//
// THE RULE (pure; the DOM side is lib/chromeAutoHideDom.ts):
//   - an idle clock restarts on any pointer move over the map page while the
//     controls are shown, on touch, on a key press, and on focus entering a
//     control; CHROME_IDLE_MS of quiet fades them;
//   - while faded, a mouse move does NOT bring them back unless it comes
//     within CHROME_NEAR_PX of a faded control (so a mouse resting or
//     wandering over the middle of the map leaves the map clear); a touch, a
//     key press (Tab before focus moves), focus, or a tap brings them back;
//   - a press while faded that lands where a faded control sits only brings
//     the controls back: it is not passed to the map, so it can never click
//     a plane or ship that was under the faded control (swallowTap);
//   - never faded while a hold applies: the layers panel, the analyst or the
//     Time Machine open, a detail card open (its minimized pill does not
//     count), the Map settings popover open (it took the rail menu's place
//     2026-12-16), another dialog open, keyboard focus (or a
//     text field's focus) in a control, a press that began on a control (the
//     Legend's drag), or a mouse resting over a control. A hold that appears
//     while faded brings the controls back;
//   - the Legend expanded while the last input was a touch is a hold too
//     (lead review 2026-12-10): a finger cannot rest over a panel the way a
//     mouse does, so without it an opened symbol key would fade under the
//     eyes of someone reading it on a phone. Collapsing the Legend, or
//     picking up a mouse, ends it.
//
// No map event drives any of this (Law I): pointer, touch, key and focus
// events on the page, and a timer.

export const CHROME_IDLE_MS = 3000;
/** a mouse this close (CSS px) to a faded control's box brings the controls back */
export const CHROME_NEAR_PX = 64;
/** the CSS fade (index.css; none under prefers-reduced-motion) */
export const CHROME_FADE_MS = 250;
/** how often the idle clock is checked */
export const CHROME_TICK_MS = 200;

/** every element that fades, as one selector (index.css carries the same list) */
export const CHROME_FADE_SELECTOR = ".vt-legend-float, .vt-map-statusbar";
/** what counts as "a control" for the hover and focus holds */
export const CHROME_CONTROL_SELECTOR =
  `${CHROME_FADE_SELECTOR}, button, a[href], input, select, textarea, [role="button"], [role="slider"], [role="switch"], [tabindex]:not(.maplibregl-canvas)`;

export type ChromeHold =
  | "layers-panel" | "analyst" | "time-machine" | "card" | "settings" | "dialog"
  | "focus" | "pressed" | "hover" | "legend-touch";

export interface ChromeSnapshot {
  panelOpen: boolean;
  analystOpen: boolean;
  timeMachineOpen: boolean;
  cardOpen: boolean;
  /** the Map settings popover (the gear in the layers sheet) is open */
  settingsOpen: boolean;
  dialogOpen: boolean;
  focusInControl: boolean;
  pressedOnControl: boolean;
  mouseOverControl: boolean;
  /** the Legend's body is expanded and the last pointer input was a touch */
  legendOpenAfterTouch: boolean;
}

export function holdsFrom(s: ChromeSnapshot): ChromeHold[] {
  const out: ChromeHold[] = [];
  if (s.panelOpen) out.push("layers-panel");
  if (s.analystOpen) out.push("analyst");
  if (s.timeMachineOpen) out.push("time-machine");
  if (s.cardOpen) out.push("card");
  if (s.settingsOpen) out.push("settings");
  if (s.dialogOpen) out.push("dialog");
  if (s.focusInControl) out.push("focus");
  if (s.pressedOnControl) out.push("pressed");
  if (s.mouseOverControl) out.push("hover");
  if (s.legendOpenAfterTouch) out.push("legend-touch");
  return out;
}

export interface ChromeState {
  shown: boolean;
  /** ms of the last activity that restarts the idle clock */
  lastActiveMs: number;
}

export type ChromeActivity =
  /** a mouse/pen move: `near` = within CHROME_NEAR_PX of a faded control */
  | { kind: "mouse-move"; near: boolean }
  | { kind: "touch" }
  | { kind: "key" }
  | { kind: "focus" }
  /** a press (mouse or touch) anywhere on the page */
  | { kind: "press" };

export function initialChrome(nowMs: number): ChromeState {
  return { shown: true, lastActiveMs: nowMs };
}

export function onActivity(s: ChromeState, a: ChromeActivity, nowMs: number): ChromeState {
  if (s.shown) return { shown: true, lastActiveMs: nowMs };
  if (a.kind === "mouse-move" && !a.near) return s; // the map stays clear under a wandering mouse
  return { shown: true, lastActiveMs: nowMs };
}

export function tick(s: ChromeState, nowMs: number, holds: readonly ChromeHold[]): ChromeState {
  // a hold keeps them shown and restarts the clock: the full idle time runs after it ends
  if (holds.length) return { shown: true, lastActiveMs: nowMs };
  if (s.shown && nowMs - s.lastActiveMs >= CHROME_IDLE_MS) return { shown: false, lastActiveMs: s.lastActiveMs };
  return s;
}

export interface Box { left: number; top: number; right: number; bottom: number }

/** distance (px) from a point to a box; 0 inside */
export function boxDistance(x: number, y: number, b: Box): number {
  const dx = x < b.left ? b.left - x : x > b.right ? x - b.right : 0;
  const dy = y < b.top ? b.top - y : y > b.bottom ? y - b.bottom : 0;
  return Math.hypot(dx, dy);
}

export function nearAny(x: number, y: number, boxes: readonly Box[], px: number = CHROME_NEAR_PX): boolean {
  for (const b of boxes) if (b.right > b.left && b.bottom > b.top && boxDistance(x, y, b) <= px) return true;
  return false;
}

/** while faded, a press inside a faded control's box (plus a 4 px margin for a
 *  finger) only brings the controls back: it never reaches the map */
export function swallowTap(s: ChromeState, x: number, y: number, boxes: readonly Box[]): boolean {
  if (s.shown) return false;
  for (const b of boxes) if (b.right > b.left && b.bottom > b.top && boxDistance(x, y, b) <= 4) return true;
  return false;
}
