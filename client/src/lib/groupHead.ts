// CLOSING A LONG GROUP OF THE LAYERS PANEL (2026-12-29). On a phone a group's heading stays at the top of the panel while
// its rows scroll under it, so it can be tapped forty rows down. The group then folds to one line far above, and the
// panel would be left standing in some other group. This brings the folded heading back to where the finger was.

interface Box { getBoundingClientRect(): { top: number }; scrollIntoView(o: { block: "start" }): void }

/** true when the group now starts above what the panel shows, and was brought back */
export function returnToHead(group: Box, panel: { getBoundingClientRect(): { top: number } } | null): boolean {
  if (!panel || group.getBoundingClientRect().top >= panel.getBoundingClientRect().top) return false;
  group.scrollIntoView({ block: "start" });
  return true;
}
