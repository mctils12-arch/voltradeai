// FULLSCREEN MAP (2026-12-28 audit: "the button does nothing visible on desktop"). Since the site's bar is put away over
// the live map (lib/topBanner.ts), hiding it, which was all this button did, changed nothing. It asks the browser for the
// real thing now. The browser is the one that knows whether it is on (Escape leaves it without a word to the page), so
// the button's state is read from `fullscreenchange`, never assumed.
//
// Where a page may not have the whole screen (Safari on an iPhone), the site's bars are put away as before.
// The whole document goes fullscreen, not the map's box: menus, cards and the sign-in view are drawn outside that box.

/** on <body> while the map is fullscreen, either way (index.css hides the site's bars; the top banner stays shut) */
export const FULLSCREEN_CLASS = "vt-map-fullscreen";

export interface FullscreenDoc {
  fullscreenEnabled?: boolean;
  fullscreenElement?: unknown;
  documentElement: { requestFullscreen?: () => Promise<void> };
  exitFullscreen?: () => Promise<void>;
}

export const hasRealFullscreen = (d: FullscreenDoc): boolean =>
  !!d.fullscreenEnabled && typeof d.documentElement.requestFullscreen === "function" && typeof d.exitFullscreen === "function";

/** ours, and not a camera's video that was made fullscreen by its own button */
export const isPageFullscreen = (d: FullscreenDoc): boolean => !!d.fullscreenElement && d.fullscreenElement === d.documentElement;

export type FullscreenOutcome =
  /** the browser was asked; its `fullscreenchange` says what became of it */
  | "browser"
  /** the page does it by itself: this is the state now */
  | { page: boolean };

/** Ask for it on or off. Must be called inside the press itself: a browser grants fullscreen to a press only. */
export async function askFullscreen(d: FullscreenDoc, want: boolean): Promise<FullscreenOutcome> {
  if (!hasRealFullscreen(d)) return { page: want };
  try {
    if (want) await d.documentElement.requestFullscreen!();
    else if (d.fullscreenElement) await d.exitFullscreen!();
    else return { page: false };
    return "browser";
  } catch (e) {
    // refused (a page inside another page, a browser setting): put the bars away instead
    console.warn("[map] fullscreen was refused", e);
    return { page: want };
  }
}
