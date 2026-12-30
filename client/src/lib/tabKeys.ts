// Arrow keys for a row of tabs: one stop for the Tab key, the arrows walk the
// row, Enter or Space opens the one in focus.
import type { KeyboardEvent } from "react";

export function tabAfterKey(key: string, at: number, count: number): number | null {
  if (at < 0 || count < 1) return null;
  switch (key) {
    case "ArrowRight": return (at + 1) % count;
    case "ArrowLeft": return (at - 1 + count) % count;
    case "Home": return 0;
    case "End": return count - 1;
    default: return null;
  }
}

/** For the element with role="tablist". */
export function walkTabs(e: KeyboardEvent<HTMLElement>): void {
  const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]'));
  const to = tabAfterKey(e.key, tabs.findIndex((t) => t === document.activeElement), tabs.length);
  if (to === null) return;
  e.preventDefault();
  tabs[to].focus();
}
