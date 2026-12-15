// LAYERS ON NOW — the layers panel lists every active layer first (Mike,
// Map Master Prompt Part 17, 2026-12-15: "Layers that are on float to the
// top. Under the panel's count line, an 'On now' section lists every active
// layer first, each with its toggle, so nothing needs scrolling to find.
// Turning a layer on moves it up; turning it off returns it to its group.
// The group lists below stay as they are.").
//
// Pure: the panel passes its own group order and its own on/off rule, so the
// On-now list and the groups can never disagree about what is on.

/** The active layers, in panel order (group order, then each group's own order). */
export function layersOnNow<L>(panelOrdered: readonly L[], isOn: (l: L) => boolean): L[] {
  return panelOrdered.filter(isOn);
}

/** A group's rows below the On-now section: its layers that are off. */
export function groupRowsOff<L>(members: readonly L[], isOn: (l: L) => boolean): L[] {
  return members.filter((l) => !isOn(l));
}

/** The panel's count line, e.g. "5 on, 255 off". */
export function panelCountLine(on: number, total: number): string {
  const off = Math.max(0, total - on);
  return `${on} on, ${off} off`;
}
