// WHAT IS ON in the layers panel. A layer stays in its group, on or off (Mike, 2026-12-29: "when I turn it on, it goes
// to the top, like any layer. Can we change that maybe and just keep it where it is"). Each group's name counts what is
// on in it, and one button above the groups shows only what is on, still in its groups. (From 2026-12-15 to that day a
// layer that was on moved up into an "On now" section, his Part 17 of the Map Master Prompt.)
//
// Pure: the panel passes its own group order and its own on/off rule, so the counts, the button and the rows can never
// disagree about what is on.

/** The active layers, in panel order (group order, then each group's own order). */
export function layersOnNow<L>(panelOrdered: readonly L[], isOn: (l: L) => boolean): L[] {
  return panelOrdered.filter(isOn);
}

/** "Show what's on": the entries that were on when it was pressed. One that is switched off meanwhile keeps its row, so
 *  nothing moves under a finger and it can be switched back; one that comes on joins. `closed` is the groups folded meanwhile. */
export interface OnlyOn { ids: ReadonlySet<string>; closed: Readonly<Record<string, boolean>> }

export const onlyOnNow = (ids: readonly string[]): OnlyOn => ({ ids: new Set(ids), closed: {} });

/** A group's rows, always in the group's own order: all of them, or only what is on. */
export function groupRows<L extends { id: string }>(members: readonly L[], isOn: (l: L) => boolean, only: OnlyOn | null): readonly L[] {
  return only ? members.filter((l) => only.ids.has(l.id) || isOn(l)) : members;
}

/** The panel's count line, e.g. "5 on, 255 off". */
export function panelCountLine(on: number, total: number): string {
  const off = Math.max(0, total - on);
  return `${on} on, ${off} off`;
}
