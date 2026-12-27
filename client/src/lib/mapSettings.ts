// MAP SETTINGS POPOVER — where it goes and when it opens and closes.
// (components/MapSettings.tsx is the only caller.)
//
// Owner's layout (2026-12-16): "Style presets, fullscreen, units,
// exaggeration: one settings popover behind a gear in the layers sheet."
// The gear sits in the layers sheet's header row; one popover holds Units,
// Time, Map style, Terrain exaggeration, Fullscreen and the Credits link.
// The fullscreen and style buttons left the map's left rail with it, and the
// units and time rows left the top of the layers panel.
//
// Standing UI Law (CLAUDE.md, RENDERING & MOTION LAW): no popup covers another
// element; never off-page; screen-size aware. So the placement:
//   1. opens BELOW the gear, its right edge on the gear's right edge, pulled
//      back inside the sheet when that would leave it;
//   2. never covers the gear: it stays a gap below it (or above it, only when
//      it cannot fit below and there is more room above);
//   3. stops short of every control drawn above the sheet that shares its
//      columns (`keepClear`: on a phone the search field over the sheet's
//      header row and the round north-lock button near its bottom): it takes
//      the first free span under the gear that holds it, else the roomiest;
//   4. never grows past that room: `maxHeight` caps it and it scrolls inside.
//
// Pure: plain numbers in, plain numbers out, in CONTAINER coordinates (the
// layers column, .vt-map-controls). Positioned from layout when it opens and
// when the page, the sheet or the popover changes size, never from a map
// event (Law I). Unit-tested with
// `npx tsx --test client/src/lib/mapSettings.test.ts`.

export interface Box { left: number; top: number; width: number; height: number }

/** space between the gear and its popover, and between the popover and a control it stops short of */
export const SETTINGS_GAP = 6;
/** the popover keeps this far from the container's edges */
export const SETTINGS_MARGIN = 8;

export interface SettingsPlacementInput {
  /** the gear button's box */
  anchor: Box;
  /** the positioning container (the layers column) */
  container: { width: number; height: number };
  /** the popover's own size with nothing limiting it */
  size: { width: number; height: number };
  /** boxes of controls drawn ABOVE the sheet (the popover must not sit under or over them) */
  keepClear?: readonly Box[];
}

export interface SettingsPlacement {
  left: number;
  top: number;
  maxWidth: number;
  maxHeight: number;
  side: "below" | "above";
  /** the content is taller than `maxHeight`: it scrolls inside */
  scroll: boolean;
}

const right = (b: Box) => b.left + b.width;
const bottom = (b: Box) => b.top + b.height;

export function placeSettingsPopover(input: SettingsPlacementInput): SettingsPlacement {
  const { anchor, container, size } = input;
  const maxWidth = Math.max(0, Math.floor(container.width - 2 * SETTINGS_MARGIN));
  const width = Math.min(size.width, maxWidth);
  // right edges together, then pulled back inside the container
  const left = Math.max(SETTINGS_MARGIN, Math.min(right(anchor) - width, container.width - SETTINGS_MARGIN - width));
  // the free vertical spans in the popover's columns: the container inside
  // its margins, minus every control that shares those columns (and a gap
  // on each side of it)
  let spans: Array<[number, number]> = [[SETTINGS_MARGIN, container.height - SETTINGS_MARGIN]];
  for (const k of input.keepClear ?? []) {
    if (k.width <= 0 || k.height <= 0) continue;
    if (right(k) <= left || k.left >= left + width) continue;
    const from = k.top - SETTINGS_GAP, to = bottom(k) + SETTINGS_GAP;
    spans = spans.flatMap(([a, b]): Array<[number, number]> =>
      to <= a || from >= b ? [[a, b]] : ([[a, from], [to, b]] as Array<[number, number]>).filter(([x, y]) => y > x));
  }
  // below the gear: in each span, from the gear's bottom edge (plus the gap)
  // down. The first span that holds the whole popover wins; failing that, the
  // roomiest.
  const below = spans
    .map(([a, b]) => { const top = Math.max(a, bottom(anchor) + SETTINGS_GAP); return { top, room: Math.floor(b - top) }; })
    .filter((c) => c.room > 0);
  const fits = below.find((c) => c.room >= size.height);
  const bestBelow = fits ?? below.reduce<{ top: number; room: number } | null>((m, c) => (!m || c.room > m.room ? c : m), null);
  // above the gear: only when it cannot fit below and there is more room above
  const above = spans
    .map(([a, b]) => { const end = Math.min(b, anchor.top - SETTINGS_GAP); return { start: a, end, room: Math.floor(end - a) }; })
    .filter((c) => c.room > 0)
    .reduce<{ start: number; end: number; room: number } | null>((m, c) => (!m || c.room > m.room ? c : m), null);
  if (!fits && above && above.room > (bestBelow?.room ?? 0)) {
    const h = Math.min(size.height, above.room);
    return { left: Math.round(left), top: Math.round(above.end - h), maxWidth, maxHeight: above.room, side: "above", scroll: size.height > above.room };
  }
  const top = bestBelow ? bestBelow.top : Math.max(SETTINGS_MARGIN, bottom(anchor) + SETTINGS_GAP);
  const room = bestBelow ? bestBelow.room : 0;
  return { left: Math.round(left), top: Math.round(top), maxWidth, maxHeight: room, side: "below", scroll: size.height > room };
}

/** what can happen to the popover */
export type SettingsEvent =
  /** a press on the gear */
  | { kind: "gear" }
  | { kind: "escape" }
  /** a press anywhere on the page */
  | { kind: "press"; inPopover: boolean; onGear: boolean }
  /** the layers sheet itself closed */
  | { kind: "sheet-closed" };

export interface SettingsStep {
  open: boolean;
  /** where keyboard focus goes: into the popover when it opens; back to the
   *  gear when the gear or Escape closes it; after an outside press only if
   *  the press left focus nowhere ("gear-if-lost": the pressed control keeps
   *  the focus it took) */
  focus: "popover" | "gear" | "gear-if-lost" | null;
  /** the event was the popover's own: it goes no further (an Escape that
   *  closed the popover does not also close a card or the sheet) */
  consumed: boolean;
}

export function settingsStep(open: boolean, e: SettingsEvent): SettingsStep {
  switch (e.kind) {
    case "gear":
      return open ? { open: false, focus: "gear", consumed: true } : { open: true, focus: "popover", consumed: true };
    case "escape":
      return open ? { open: false, focus: "gear", consumed: true } : { open: false, focus: null, consumed: false };
    case "press":
      // a press inside changes a setting; one on the gear is the gear's own toggle
      if (!open || e.inPopover || e.onGear) return { open, focus: null, consumed: false };
      return { open: false, focus: "gear-if-lost", consumed: false };
    case "sheet-closed":
      return { open: false, focus: null, consumed: false };
  }
}
