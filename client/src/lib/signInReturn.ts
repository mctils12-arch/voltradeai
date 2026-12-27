// Sign-in from the Data tab keeps the map (owner report 2026-12-06: "leave
// /data open, come back later or sign back in, and the page jumps back to an
// older state"; research/open_questions.md 2026-12-06 item c2).
//
// What was measured on main v1.0.1599: pressing "Sign in" on the Data tab
// returned the sign-in view IN PLACE of the shell, so the map was unmounted.
// Back from it the map was a new object (the open card and Follow were gone,
// the camera was the stored one), and after signing in the tab was the bot
// page, not the map.
//
// The two rules, pure so node --test covers them:
//   1. the Data tab keeps its shell mounted under the sign-in view (the view
//      is drawn over the map, the map is never torn down);
//   2. signing in returns to the tab that asked for it, and from the Data tab
//      with no tab asked for, to the Data tab.
// Every other tab behaves exactly as before: the sign-in view replaces the
// shell and a plain sign-in lands on the bot page.

/** Tabs whose page must survive the sign-in view. */
const KEEPS_SHELL: ReadonlySet<string> = new Set(["data"]);

/** True when the sign-in view is drawn OVER the shell instead of replacing it. */
export function keepsShellUnderSignIn(activeTab: string): boolean {
  return KEEPS_SHELL.has(activeTab);
}

/** The tab shown after a successful sign-in.
 *  `pendingTab` is the tab that asked for the sign-in (a gated tab, or the tab
 *  open when the session expired); null when the Sign in button was pressed. */
export function tabAfterSignIn<T extends string>(pendingTab: T | null, activeTab: T, fallback: T): T {
  if (pendingTab) return pendingTab;
  return keepsShellUnderSignIn(activeTab) ? activeTab : fallback;
}

/** While the sign-in view is over the map, a key pressed outside the view
 *  (focus on the page body, or on something behind it) must not reach the
 *  map's window-level shortcuts: Escape closes the open card, the arrow and
 *  WASD keys fly the camera, "/" opens the search sheet. */
export function keyBelongsToSignIn(target: unknown, overlay: { contains(n: unknown): boolean } | null): boolean {
  if (!overlay || target == null) return false;
  try { return overlay.contains(target); } catch { return false; }
}
