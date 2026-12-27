// searchFocusPark.ts — where focus goes when the analyst pane or the Time
// Machine closes (2026-12-16; their rail buttons are gone).
//
// The rail buttons were also where a keyboard user's focus could go back to.
// Without them, a panel that closes while focus is INSIDE it drops focus on
// <body>: the tab position is lost and the next Tab starts from the top of
// the page. That focus is parked on the search field's frame instead, the
// way back into both panels: the next Tab is the field.
//   - The frame, not the input: focusing the input opens the sheet and, on a
//     phone, the keyboard.
//   - Only focus the close took away is parked: the element that last took
//     focus was inside one of the two panels and has left the document.
//     Focus that was not in the panel (the person pressed Escape with nothing
//     focused, or clicked another control) is left exactly where it is.
//
// No map event (Law I): one `focusin` listener on the document.

export const SEARCH_PARK_SELECTOR = "[data-vt-map-search-park]";
/** the two panels whose rail buttons are gone (the lazy panes and their loading shells carry these) */
export const SIDE_PANEL_SELECTOR = "[data-vt-analyst-panel], [data-vt-timescrub-panel]";

/** Focus is "lost" when nothing holds it: no active element, or the page itself. */
export function focusIsLost(active: { tagName?: string } | null | undefined): boolean {
  if (!active || !active.tagName) return true;
  const t = active.tagName.toUpperCase();
  return t === "BODY" || t === "HTML";
}

interface Focusable { focus?: (opts?: { preventScroll?: boolean }) => void; getClientRects?: () => { length: number } }
export interface ParkDoc {
  activeElement: { tagName?: string } | null;
  querySelector(sel: string): Focusable | null;
}

/** what last took focus: whether it was inside one of the two panels, and whether it is still in the document */
export interface LastFocus { inPanel: boolean; el: { isConnected?: boolean } }

/** Pure decision + the move: park only when focus is lost AND the element
 *  that last held it was inside a panel and has left the document (the close
 *  took it). A frame that is not on screen (the space view has no search) is
 *  skipped. Returns whether focus moved. */
export function parkFocusOnSearch(doc: ParkDoc, last: LastFocus | null): boolean {
  if (!focusIsLost(doc.activeElement)) return false;
  if (!last || !last.inPanel || last.el.isConnected !== false) return false;
  const el = doc.querySelector(SEARCH_PARK_SELECTOR);
  if (!el || typeof el.focus !== "function") return false;
  if (el.getClientRects && el.getClientRects().length === 0) return false;
  el.focus({ preventScroll: true });
  return true;
}

interface FocusDoc extends ParkDoc {
  addEventListener(type: "focusin", l: (e: { target: unknown }) => void, opts?: boolean): void;
  removeEventListener(type: "focusin", l: (e: { target: unknown }) => void, opts?: boolean): void;
}

/** Remember the element that last took focus; `panelClosed()` parks focus if
 *  that element went away with the panel. */
export function attachFocusPark(doc: FocusDoc): { panelClosed(): boolean; detach(): void } {
  let last: LastFocus | null = null;
  const onFocusIn = (e: { target: unknown }) => {
    const el = e.target as { isConnected?: boolean; closest?: (sel: string) => unknown } | null;
    last = el ? { el, inPanel: typeof el.closest === "function" && !!el.closest(SIDE_PANEL_SELECTOR) } : null;
  };
  doc.addEventListener("focusin", onFocusIn, true);
  return {
    panelClosed: () => {
      const moved = parkFocusOnSearch(doc, last);
      if (focusIsLost(doc.activeElement)) last = null; // nothing holds focus now: a later close has nothing to give back
      return moved;
    },
    detach: () => doc.removeEventListener("focusin", onFocusIn, true),
  };
}
