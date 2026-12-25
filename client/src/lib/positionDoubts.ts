// Markers whose record contradicts itself: the point stands on land in another state than the one
// the record names (scripts/position_audit.py writes the list). Drawn faded, said on the card.
import doc from "./positionDoubts.json";

export type DoubtLayer = keyof typeof doc.doubts;
export const DOUBT_OPACITY = 0.35;

const table = (l: DoubtLayer): Record<string, string> => doc.doubts[l];

/** Mapbox expression: is this feature on the layer's doubt list? */
export const doubtExpression = (layer: DoubtLayer, key: string): unknown[] =>
  ["in", ["to-string", ["get", key]], ["literal", Object.keys(table(layer))]];

/** The card's words, or null for a marker nothing contradicts. */
export function positionDoubt(layer: DoubtLayer, id: unknown): string | null {
  const named = table(layer)[String(id)];
  return named ? `Location uncertain: the record says ${named}, but its published coordinates are in a different state. The source has one of the two wrong` : null;
}
