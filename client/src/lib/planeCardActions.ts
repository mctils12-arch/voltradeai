// THE PLANE CARD'S ACTION ROW (owner brief "The aircraft card: Watch vs
// Follow", 2026-12-16): "One mental model. Watch = save the tail to the watch
// list and keep its signal and chip updated (...). Follow = the camera stays
// locked on the plane (...). They are independent toggles with clear on/off
// states, side by side in one fixed action row at the top of the card that
// never scrolls away." And the card's layout: "Fixed header (identity + Watch
// + Follow), one scroll region for details, the altitude/time scrubber docked
// at the bottom with its minimize arrow working."
//
// The row itself is markup in pages/datamap.tsx. This module holds the two
// parts that are logic, so they are tested without a browser:
//
//   - planeActionRow: what each toggle says, whether it is lit, and whether it
//     can be pressed, for a given card state. Neither toggle reads the other's
//     state: the rule cannot tangle them.
//   - cardRoomAbove: how tall the side card may be so that it ends above the
//     docked altitude/time panel (Standing UI law: a card never covers other
//     UI), wherever the card has been dragged and at whatever size.

/** What the plane card knows when it draws the row. */
export interface PlaneActionInput {
  /** the aircraft's ICAO address, the watch list's key; "" when the card has none */
  hex: string;
  /** the address is on the watch list */
  watched: boolean;
  /** the plane's track holds two or more positions: what the camera locks onto */
  hasTrack: boolean;
  /** the Follow toggle's own state */
  following: boolean;
}

/** One toggle of the row, as drawn. */
export interface ToggleView {
  /** false: drawn disabled, and `title` says why */
  enabled: boolean;
  /** aria-pressed: the toggle's real state */
  pressed: boolean;
  /** filled: on AND in effect (a disabled toggle is never drawn lit) */
  lit: boolean;
  /** the words on the button: on and off read differently without a hint */
  label: string;
  /** hover / long-press text: what a press does, or why none is possible */
  title: string;
}

export const WATCH_LABEL = { off: "Watch", on: "Watching", noAddress: "Watch · no address" } as const;
export const FOLLOW_LABEL = { off: "Follow", on: "Following", noTrack: "Follow · no track", waiting: "Follow · waiting" } as const;

/** A watch-list key is a 24-bit ICAO address in hex (lib/air/watchlist.ts normalizeHex). */
const isAddress = (hex: string): boolean => /^[0-9a-f]{6}$/i.test(String(hex || "").trim());

/** The Watch toggle. Reads nothing about Follow. */
export function watchToggle(i: Pick<PlaneActionInput, "hex" | "watched">): ToggleView {
  if (!isAddress(i.hex)) {
    return {
      enabled: false, pressed: false, lit: false, label: WATCH_LABEL.noAddress,
      title: "This card carries no 24-bit ICAO address for the aircraft (the watch list's key), so it cannot be saved to the watch list.",
    };
  }
  return i.watched
    ? { enabled: true, pressed: true, lit: true, label: WATCH_LABEL.on,
        title: "On your watch list: its signal and chip stay updated. Press to remove it." }
    : { enabled: true, pressed: false, lit: false, label: WATCH_LABEL.off,
        title: "Save this aircraft to your watch list and keep its signal and chip updated." };
}

/** The Follow toggle. Reads nothing about Watch.
 *
 *  The camera follows the plane's TRACK (the nav rig's follow target is read
 *  from it), and a track is two or more positions. Until the card holds one
 *  there is nothing to lock onto, so the toggle is drawn disabled and says
 *  why; it is never hidden and never drawn lit while the camera is not
 *  following. Its `pressed` stays the real state: a pick arms Follow as its
 *  fly-in lands, which can be before the track is read. */
export function followToggle(i: Pick<PlaneActionInput, "hasTrack" | "following">): ToggleView {
  if (i.hasTrack) {
    return i.following
      ? { enabled: true, pressed: true, lit: true, label: FOLLOW_LABEL.on,
          title: "The camera is locked on this aircraft. Press to release it." }
      : { enabled: true, pressed: false, lit: false, label: FOLLOW_LABEL.off,
          title: "Lock the camera on this aircraft." };
  }
  return i.following
    ? { enabled: false, pressed: true, lit: false, label: FOLLOW_LABEL.waiting,
        title: "Follow is on and waiting for this aircraft's track: the camera locks on once two positions are held." }
    : { enabled: false, pressed: false, lit: false, label: FOLLOW_LABEL.noTrack,
        title: "No track of two or more positions is held for this aircraft yet (it is still being read, or fewer than two are known), so the camera has nothing to follow." };
}

/** Both toggles of the row. */
export function planeActionRow(i: PlaneActionInput): { watch: ToggleView; follow: ToggleView } {
  return { watch: watchToggle(i), follow: followToggle(i) };
}

// ── the side card ends above the docked altitude/time panel ────────────────

/** Clear space kept between the card's bottom edge and the panel's top edge (CSS px). */
export const CARD_PANEL_GAP_PX = 12;
/** The least height the card keeps above the panel: its header, the action row
 *  and a few rows of the scroll region. A card dragged lower than this allows
 *  is lifted to keep it. */
export const CARD_MIN_ROOM_PX = 200;

/** Does the panel stand BESIDE the card (a short window, where the timeline
 *  starts to the card's right) instead of under it? Then the card may use the
 *  page's whole height. Lefts and widths in the page's CSS px, as drawn. */
export function panelBesideCard(cardLeft: number, cardDrawnWidth: number, panelLeft: number): boolean {
  return panelLeft >= cardLeft + cardDrawnWidth;
}

export interface CardRoomInput {
  /** the card's top edge inside the map page (offsetTop, CSS px) */
  cardTop: number;
  /** the panel's top edge inside the map page (offsetTop, CSS px) */
  panelTop: number;
  /** the card's remembered scale (a CSS transform from its top-left corner); 1 = none */
  scale?: number;
}

export interface CardRoom {
  /** the card's max-height in its own (unscaled) CSS px */
  maxHeight: number;
  /** a new top for a card that sits too low to keep CARD_MIN_ROOM_PX above the panel; null = leave it */
  top: number | null;
}

/** How tall the card may be, and whether it has to move up, so that its drawn
 *  bottom edge stays CARD_PANEL_GAP_PX above the panel. Pure: positions in,
 *  numbers out. It never moves a card down and never returns a negative
 *  height. */
export function cardRoomAbove(i: CardRoomInput): CardRoom {
  const s = Number.isFinite(i.scale) && (i.scale as number) > 0 ? (i.scale as number) : 1;
  const limit = i.panelTop - CARD_PANEL_GAP_PX;
  let top = i.cardTop;
  let lifted: number | null = null;
  if (limit - top < CARD_MIN_ROOM_PX * s) {
    const want = Math.max(0, limit - CARD_MIN_ROOM_PX * s);
    if (want < top) { top = want; lifted = want; }
  }
  return { maxHeight: Math.max(0, Math.floor((limit - top) / s)), top: lifted };
}
