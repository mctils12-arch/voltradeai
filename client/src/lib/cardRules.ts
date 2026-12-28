// Small rules every card on the map follows, whatever opened it.
//
// Hermetic: `npx tsx --test client/src/lib/cardRules.test.ts`.

export interface CardId { kind: string; trailId?: string | number | null; trailKind?: string | null }

/** A title is words. The planes' and alerts' titles still carry a typed picture in front; it is not drawn. */
export function plainTitle(title: string): string {
  return title.replace(/^(?:[\p{Extended_Pictographic}\u25A0-\u25FF]\uFE0F?\s*)+/u, "").trim() || title;
}

/** The layer an open card lives on. Its buttons and its live figures need that layer, so the card goes with it.
 *  A cable ship's card (no trail) belongs to its own layer. */
export function layerOfCard(c: CardId): "orbital_sats" | "space_junk" | "vessels" | "cable_ships" | null {
  if (c.kind === "satellite") return "orbital_sats";
  if (c.kind === "space_junk") return "space_junk";
  if (c.kind === "vessel") return c.trailId ? "vessels" : "cable_ships";
  return null;
}

/** Flood zones, county health figures and clean-up sites are facts about a piece of land. */
export function hasLandFacts(kind: string): boolean {
  return kind !== "vessel" && kind !== "satellite" && kind !== "space_junk";
}

/** Whether the dotted trail that was read for a ship or train is still the open card's. */
export function trailIsFor(card: CardId | null, kind: string, id: string): boolean {
  return !!card && card.trailKind === kind && String(card.trailId ?? "") === id;
}

/** The view that shows a moving thing again after it left the screen: a ship from near by; a piece of junk from above
 *  it, looking straight down, or it would be behind the camera. `cameraKm` is the camera's height now. */
export function backView(at: { altM?: number }, zoom: number, cameraKm: number | null): { zoom: number; pitch?: number } {
  const altKm = (at.altM ?? 0) / 1000;
  if (altKm < 1) return { zoom: Math.max(zoom, 7.5) };
  // each zoom step out doubles the camera's height; 2.5 times the piece's own keeps it well in front
  const out = cameraKm && cameraKm > 0 ? Math.log2((2.5 * altKm) / cameraKm) : zoom;
  return { zoom: Math.max(0, out > 0 ? zoom - out : zoom), pitch: 0 };
}
