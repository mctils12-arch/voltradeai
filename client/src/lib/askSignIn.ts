// ASK FOR THE SIGN-IN VIEW from inside the map (2026-12-28 audit). The analyst's "Sign in" was a plain link: it left the
// map, and the chat was gone; the tracked planes only said "Sign in". On the Data tab the shell can draw its sign-in view
// OVER the map (lib/signInReturn.ts), so a panel asks the shell for that, and hears when it is done.
import type { MouseEvent } from "react";

const asked = new Set<() => void>();
const done = new Set<() => void>();
const sub = (set: Set<() => void>, fn: () => void) => { set.add(fn); return () => { set.delete(fn); }; };

/** the shell: draw the sign-in view when a panel asks */
export const onAskSignIn = (fn: () => void): (() => void) => sub(asked, fn);
/** a panel: somebody has just signed in */
export const onSignedIn = (fn: () => void): (() => void) => sub(done, fn);
export const announceSignedIn = (): void => { for (const fn of [...done]) fn(); };

/** false when nobody draws the view: the link then goes where it says, and comes back to the map */
export function askSignIn(): boolean {
  for (const fn of [...asked]) fn();
  return asked.size > 0;
}

/** a real link, so it also works opened in a new tab */
export const SIGN_IN_HREF = `/login?next=${encodeURIComponent("/app#/data")}`;
export const signInLinkProps = {
  href: SIGN_IN_HREF,
  onClick: (e: Pick<MouseEvent, "preventDefault" | "ctrlKey" | "metaKey" | "shiftKey">) => {
    if (!e.ctrlKey && !e.metaKey && !e.shiftKey && askSignIn()) e.preventDefault();
  },
};
