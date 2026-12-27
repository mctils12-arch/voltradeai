// IS THIS A PHONE, HELD EITHER WAY (2026-12-27). The phone layout was chosen by
// width alone (< 640 px in the stylesheet, < 768 px in script), so a phone turned
// on its side (a Galaxy S24 is 780 x 360) was given the desktop page: the 56 px
// top nav and a navigation cluster that needs 481 px of height, on a screen that
// has about 300. A sideways phone is told apart by what a desktop window or a
// tablet never is all at once: landscape, touch, and under 500 px tall.
//
// client/src/phoneLayout.css carries the same query for the layout itself
// (phoneViewport.test.ts pins that the two are the same string).

/** the width under which script treats the page as a phone (panelLayout, detailCard) */
export const PHONE_MAX_W = 768;

export const PHONE_LANDSCAPE_QUERY =
  "(orientation: landscape) and (max-height: 500px) and (max-width: 1023px) and (pointer: coarse)";

type Win = Pick<Window, "innerWidth"> & { matchMedia?: (q: string) => { matches: boolean } };

/** true on a phone in portrait or landscape; false without a window (tests, SSR) */
export function isPhoneViewport(win: Win | undefined = typeof window === "undefined" ? undefined : window): boolean {
  if (!win) return false;
  if (win.innerWidth < PHONE_MAX_W) return true;
  return typeof win.matchMedia === "function" && win.matchMedia(PHONE_LANDSCAPE_QUERY).matches;
}
