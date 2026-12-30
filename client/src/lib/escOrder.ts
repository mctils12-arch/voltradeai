// Escape closes ONE thing: the one opened last. The map page used to answer it
// by closing the card, the camera's follow, the analyst, the Time Machine and
// the layers sheet together, and a press inside the search field or the
// analyst's box reached the page as well.
//
//  - EscOrder remembers in which order the page's own panels opened.
//  - A box or a view that lies over the page answers first and keeps the key:
//    a React box by stopping the event (MapSearch, AnalystPane), a full-screen
//    view through onEscapeFirst. The page also stands back from a key that
//    something else has already answered (defaultPrevented).
//
// Hermetic: `npx tsx --test client/src/lib/escOrder.test.ts`.

/** the page's own closable panels; at the same moment, a later one counts as opened later */
export const ESC_PANELS = ["layers", "fleet", "card", "timeMachine", "analyst", "rawInfo"] as const;
export type EscPanel = (typeof ESC_PANELS)[number];

export class EscOrder {
  private order: EscPanel[] = [];

  /** what is open now */
  sync(open: Record<EscPanel, boolean>): void {
    this.order = [...this.order.filter((id) => open[id]), ...ESC_PANELS.filter((id) => open[id] && !this.order.includes(id))];
  }
  /** what Escape closes; the layers sheet covers the map, and so closes, only on a phone */
  top(phone: boolean): EscPanel | null {
    return this.order.filter((id) => phone || id !== "layers").at(-1) ?? null;
  }
}

/** For a view that covers the whole screen: it hears Escape before the page, and the page does not. */
export function onEscapeFirst(close: () => void, target: Pick<Window, "addEventListener" | "removeEventListener"> = window): () => void {
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return;
    e.preventDefault();
    e.stopPropagation();
    close();
  };
  target.addEventListener("keydown", onKey, { capture: true });
  return () => target.removeEventListener("keydown", onKey, { capture: true });
}
