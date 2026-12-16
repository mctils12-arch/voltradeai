// The sign-in view drawn OVER the Data tab's shell (lib/signInReturn.ts has
// the why: the map must survive a sign-in, owner report 2026-12-06).
//
// It is a modal dialog over a page that keeps running underneath. The shell
// behind it is made inert by home.tsx, which covers the pointer and the Tab
// key. The keyboard needs one more thing, because the map listens for keys on
// the window and the document, not on its own elements:
//   - a key pressed OUTSIDE this view (focus on the page body) is stopped at
//     the window in the capture phase, before any of the map's shortcuts;
//   - a key pressed INSIDE this view runs this view's own handlers and stops
//     here, so it never bubbles on to the map's shortcuts either.
// Nothing is prevented: typing, Tab and the browser's own shortcuts all work.
import { useEffect, useRef, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from "react";
import { keyBelongsToSignIn } from "../lib/signInReturn";

const KEY_EVENTS = ["keydown", "keyup", "keypress"] as const;

export function SignInOverMap({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const shield = (e: KeyboardEvent) => {
      if (!keyBelongsToSignIn(e.target, ref.current)) e.stopPropagation();
    };
    for (const type of KEY_EVENTS) window.addEventListener(type, shield, true);
    return () => { for (const type of KEY_EVENTS) window.removeEventListener(type, shield, true); };
  }, []);

  // Focus moves into the view when it opens and back to what opened it when
  // it closes (the Sign in button, still on the page because the shell is).
  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    ref.current?.focus({ preventScroll: true });
    return () => { if (opener && opener.isConnected) opener.focus({ preventScroll: true }); };
  }, []);

  const stopKey = (e: ReactKeyboardEvent) => e.stopPropagation();

  return (
    <div
      ref={ref}
      role="dialog"
      aria-modal="true"
      aria-label="Sign in"
      tabIndex={-1}
      data-vt-signin-over
      onKeyDown={stopKey}
      onKeyUp={stopKey}
      style={{
        position: "fixed", inset: 0, zIndex: 9980,
        overflowY: "auto", overscrollBehavior: "contain",
        background: "var(--bg-primary)", outline: "none",
      }}
    >
      {children}
    </div>
  );
}
