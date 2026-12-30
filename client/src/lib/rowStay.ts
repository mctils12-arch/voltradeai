// A ROW STAYS UNDER THE FINGER (2026-12-29). Switched on, a layer's row left its group for "On now" at the top, and the
// next row came up under the same finger: a second tap switched something else. On a phone, for as long as the layers
// sheet is open, a row stays wherever it has been listed; it is listed where it belongs as well, and the sheet opens
// tidy the next time. Pure.
export class RowStay {
  private readonly now = new Set<string>();
  private readonly group = new Set<string>();
  constructor(private readonly stays: () => boolean) {}
  /** what "On now" lists: all that is on, and what was on when it was listed there */
  nowRows<L extends object>(ordered: readonly L[], isOn: (l: L) => boolean): L[] {
    return this.rows(this.now, ordered, isOn);
  }
  /** what a group lists: its layers that are off, and those switched on here */
  groupRows<L extends object>(members: readonly L[], isOn: (l: L) => boolean): L[] {
    return this.rows(this.group, members, (l) => !isOn(l));
  }
  /** closed, or all switched off at once: everything goes back to its place */
  tidy(): void { this.now.clear(); this.group.clear(); }
  private rows<L extends object>(kept: Set<string>, all: readonly L[], here: (l: L) => boolean): L[] {
    if (!this.stays()) return all.filter(here);
    const id = (l: L) => (l as { id?: string }).id; // a region family has none: it has a row in both places anyway
    const rows = all.filter((l) => here(l) || kept.has(id(l) ?? ""));
    for (const l of rows) { const k = id(l); if (k) kept.add(k); }
    return rows;
  }
}
