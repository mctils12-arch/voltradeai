// WHICH KEY PRESSES ARE THE MAP'S (2026-12-28 audit). The map listens for keys on the window, so it has to leave alone
// what is not meant for it:
//   - the browser's own shortcuts: Ctrl+F, Ctrl+R and Ctrl with + or - were swallowed and turned the map instead;
//   - typing, an open list box (SELECT) included;
//   - a data page over the map: the arrow keys panned the map nobody could see and the page did not scroll.
// A held key is remembered by its place on the keyboard (`code`), not by the sign it makes: "+" pressed with Shift comes
// up as "=" when Shift is let go first, and the map zoomed on for good.

import { isMapInFront } from "./topBanner.ts";

export interface KeyPress {
  key: string;
  code?: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
}

/** a press held with Ctrl, Cmd or Alt belongs to the browser */
export const isShortcut = (e: KeyPress): boolean => !!(e.ctrlKey || e.metaKey || e.altKey);

const TYPING_TAGS: ReadonlySet<string> = new Set(["INPUT", "TEXTAREA", "SELECT"]);

export function isTypingTarget(t: unknown): boolean {
  const el = t as { tagName?: unknown; isContentEditable?: unknown } | null;
  if (!el || typeof el.tagName !== "string") return false;
  return TYPING_TAGS.has(el.tagName.toUpperCase()) || el.isContentEditable === true;
}

/** true when a data page (#/data/<view>) lies over the map */
export const isDataPageHash = (hash: string): boolean => !isMapInFront("data", hash);

/** may the map act on this press at all? */
export function mapTakesKey(e: KeyPress & { target?: unknown }, hash: string): boolean {
  return !isShortcut(e) && !isTypingTarget(e.target) && !isDataPageHash(hash);
}

/** one key of the keyboard, the same on the way down and on the way up */
export const heldKeyId = (e: KeyPress): string => e.code || e.key.toLowerCase();

/** the zoom step of a key's first press: +1 in, -1 out, 0 = not a zoom key */
export const zoomKeySign = (key: string): -1 | 0 | 1 =>
  key === "=" || key === "+" ? 1 : key === "-" || key === "_" ? -1 : 0;
