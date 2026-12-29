// THE MAP PAGE'S TOP BANNER (owner 2026-12-27: "the page we want to keep open
// for the map so maybe the banner up top goes away only when your mouse is on
// the top it pops open").
//
// While the live map is the page in front, the site's top bar is put away and
// the map has the whole height. It comes back:
//   - mouse: the pointer reaches the window's top edge, or the small tab there
//     is pressed;
//   - touch: the menu button at the left of the map's search field (a finger
//     has no "at the edge"); the tab when no search field is drawn;
//   - keyboard: Tab into the bar (it is never removed from the tab order), or
//     Enter on the tab.
// It goes again when the pointer has left it for BANNER_LINGER_MS, on a press
// anywhere else, or on Escape. It stays while one of its menus is open or it
// holds the keyboard's focus. On arriving at the map it is shown once for
// BANNER_INTRO_MS, so a visitor sees where it went.
//
// The bar never covers a map control: while it is out the whole map page
// slides down by the bar's height (one transform, index.css "TOP BANNER"), so
// nothing is laid out again and the map's canvas keeps its size.
//
// Every page but the live map keeps its bar (a data view opens over the map at
// #/data/<view>, with its own header at the top).
//
// Pointer, key and focus events and one timer; no map event (Law I).

import { FULLSCREEN_CLASS } from "./mapFullscreen.ts";

export const BANNER_EDGE_PX = 6;
/** the pointer may stray this far below the bar before it counts as gone */
export const BANNER_KEEP_PX = 28;
export const BANNER_LINGER_MS = 450;
export const BANNER_INTRO_MS = 2200;
export const BANNER_ATTR = "data-vt-banner";
/** set while the bar shows itself and the mouse has not moved: it slid under a resting pointer, which is not a visit
 *  (mapClear.css: no hover, so no menu falls open over the map by itself) */
export const BANNER_STILL_ATTR = "data-vt-banner-still";
/** the browser also reports a "move" when the page moves under a resting mouse */
export const isRealMove = (e: Pick<PointerEvent, "movementX" | "movementY">) => e.movementX !== 0 || e.movementY !== 0;
export const BANNER_BAR_SELECTOR = ".desktop-nav, .mobile-top-bar";

/** true when the live map itself is on screen: the Data tab with no data view over it */
export function isMapInFront(tab: string, hash: string): boolean {
  if (tab !== "data") return false;
  const [root, sub] = hash.replace(/^#\/?/, "").split("/");
  return !(root === "data" && sub);
}

export interface BannerState {
  open: boolean;
  /** when it closes unless something keeps it (ms), or null = no closing under way */
  closeAt: number | null;
}

export type BannerEvent =
  | { kind: "intro" }
  | { kind: "mouse"; y: number; barHeight: number; inBar: boolean }
  | { kind: "toggle" }
  | { kind: "focus-in" }
  | { kind: "press-outside" }
  | { kind: "escape" }
  /** the clock: `held` = a menu of the bar is open or the bar holds the keyboard's focus */
  | { kind: "tick"; held: boolean };

export const BANNER_CLOSED: BannerState = { open: false, closeAt: null };

export function bannerNext(s: BannerState, e: BannerEvent, now: number): BannerState {
  switch (e.kind) {
    case "intro": return { open: true, closeAt: now + BANNER_INTRO_MS };
    case "toggle": return s.open ? BANNER_CLOSED : { open: true, closeAt: null };
    case "focus-in": return s.open && s.closeAt == null ? s : { open: true, closeAt: null };
    case "press-outside":
    case "escape": return s.open ? BANNER_CLOSED : s;
    case "mouse": {
      if (!s.open) return e.y <= BANNER_EDGE_PX ? { open: true, closeAt: null } : s;
      if (e.inBar || e.y <= e.barHeight + BANNER_KEEP_PX) return s.closeAt == null ? s : { open: true, closeAt: null };
      return s.closeAt == null ? { open: true, closeAt: now + BANNER_LINGER_MS } : s;
    }
    case "tick": {
      if (!s.open || s.closeAt == null || now < s.closeAt) return s;
      return e.held ? s : BANNER_CLOSED;
    }
  }
}

// ── the page's one banner (a small store: the shell draws the bar, the map's
//    search field draws the touch button) ───────────────────────────────────
let state: BannerState = BANNER_CLOSED;
let armed = false;
const subs = new Set<() => void>();
let snapshot: "off" | "hidden" | "open" = "off";

function publish(): void {
  const next = !armed ? "off" : state.open ? "open" : "hidden";
  if (next === snapshot) return;
  snapshot = next;
  if (typeof document !== "undefined") {
    if (next === "off") document.body.removeAttribute(BANNER_ATTR);
    else document.body.setAttribute(BANNER_ATTR, next);
  }
  subs.forEach((f) => f());
}

/** the map is fullscreen: the bars are not drawn, and opening the banner would only push the map down under a blank strip */
export const bannerFor = (s: BannerState, hidden: boolean): BannerState => (hidden ? BANNER_CLOSED : s);
const barsHidden = () => document.body.classList.contains(FULLSCREEN_CLASS);

const send = (e: BannerEvent) => { state = bannerFor(bannerNext(state, e, Date.now()), barsHidden()); publish(); };
export function closeBanner(): void { if (armed) send({ kind: "escape" }); }

export const getBanner = () => snapshot;
export function subscribeBanner(f: () => void): () => void { subs.add(f); return () => { subs.delete(f); }; }
export function toggleBanner(): void { if (armed) send({ kind: "toggle" }); }

/** Put the bar away while the live map is in front. Returns the undo. */
export function armBanner(): () => void {
  armed = true;
  state = bannerFor(bannerNext(BANNER_CLOSED, { kind: "intro" }, Date.now()), barsHidden());
  document.body.setAttribute(BANNER_STILL_ATTR, "");
  publish();

  const bars = () => Array.from(document.querySelectorAll<HTMLElement>(BANNER_BAR_SELECTOR)).filter((b) => b.offsetHeight > 0);
  const inBar = (t: EventTarget | null) => !!(t as Element | null)?.closest?.(BANNER_BAR_SELECTOR);
  const height = () => bars()[0]?.offsetHeight ?? 0;
  const held = () => {
    const a = document.activeElement;
    if (a && inBar(a) && a.matches(":focus-visible")) return true;
    return bars().some((b) => !!b.querySelector('[aria-expanded="true"]') && b.matches(":hover"));
  };
  let still = true;
  let timer = 0;
  /** the clock runs only while a closing is under way */
  const clock = () => {
    if (timer || state.closeAt == null) return;
    timer = window.setInterval(() => {
      send({ kind: "tick", held: held() });
      if (state.closeAt == null) { window.clearInterval(timer); timer = 0; }
    }, 100);
  };
  const act = (e: BannerEvent) => { send(e); clock(); };
  const onMove = (e: PointerEvent) => {
    if (e.pointerType === "touch" || !isRealMove(e)) return;
    if (still) { still = false; document.body.removeAttribute(BANNER_STILL_ATTR); }
    // the common case, a mouse over the open map, costs two comparisons
    if (!state.open && e.clientY > BANNER_EDGE_PX) return;
    act({ kind: "mouse", y: e.clientY, barHeight: height(), inBar: inBar(e.target) });
  };
  const onDown = (e: PointerEvent) => {
    if (!state.open || inBar(e.target) || (e.target as Element | null)?.closest?.("[data-vt-banner-toggle]")) return;
    act({ kind: "press-outside" });
  };
  const onFocus = (e: FocusEvent) => { if (inBar(e.target)) act({ kind: "focus-in" }); };
  const onBlur = (e: FocusEvent) => {
    // the keyboard left the bar: it goes after the usual moment
    if (state.open && inBar(e.target) && !inBar(e.relatedTarget)) act({ kind: "mouse", y: Infinity, barHeight: 0, inBar: false });
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !state.open) return;
    const a = document.activeElement as HTMLElement | null;
    if (a && inBar(a)) a.blur();
    act({ kind: "escape" });
  };
  // out through the window's top (to the browser's own bar): it goes after the usual moment
  const onLeave = () => { if (state.open) act({ kind: "mouse", y: Infinity, barHeight: 0, inBar: false }); };
  document.documentElement.addEventListener("mouseleave", onLeave);
  window.addEventListener("pointermove", onMove, { passive: true });
  window.addEventListener("pointerdown", onDown, { capture: true, passive: true });
  document.addEventListener("focusin", onFocus);
  document.addEventListener("focusout", onBlur);
  window.addEventListener("keydown", onKey);
  clock();
  return () => {
    document.documentElement.removeEventListener("mouseleave", onLeave);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerdown", onDown, { capture: true });
    document.removeEventListener("focusin", onFocus);
    document.removeEventListener("focusout", onBlur);
    window.removeEventListener("keydown", onKey);
    if (timer) window.clearInterval(timer);
    document.body.removeAttribute(BANNER_STILL_ATTR);
    armed = false;
    state = BANNER_CLOSED;
    publish();
  };
}
