// mapInteractions — attach click + hover-cursor handlers to one or more map
// layers and return a detach() that map.off()s every one.
//
// Fixes BUG 4: six hand-rolled /data layers (sites, powerplants, trains, fires,
// rivergauges, alerts) attached click/mouseenter/mouseleave ANONYMOUSLY and
// never removed them, so each toggle off→on stacked another set — after N
// cycles a single click fired N detail cards / N trail fetches. wireLivePoints
// (aircraft/vessels) already did this right with NAMED handlers + map.off in
// teardown; this generalizes that discipline. Callers MUST invoke the returned
// detach() in their effect cleanup.

import { symbolOfFeature, type MapSymbol } from "./layerSymbols.ts";

// Structural type so this is unit-testable with a fake map (no maplibre needed).
export interface InteractiveMap {
  on(type: string, layerId: string, handler: (e: any) => void): void;
  off(type: string, layerId: string, handler: (e: any) => void): void;
  getCanvas(): { style: { cursor: string } };
}

/** Where a clicked POINT feature really is, left on the click for the camera
 *  that centers it (datamap: "center what a click opened"). Lines and areas
 *  leave nothing: the clicked spot itself is centered. First handler wins. */
export function stampClickedPoint(oe: { __vtFeatPoint?: [number, number] }, feature: unknown): void {
  const g = (feature as { geometry?: { type?: string; coordinates?: unknown } } | undefined)?.geometry;
  const c = g?.type === "Point" ? (g.coordinates as number[]) : null;
  if (c && !oe.__vtFeatPoint && Number.isFinite(c[0]) && Number.isFinite(c[1])) oe.__vtFeatPoint = [c[0], c[1]];
}

/** What a feature click leaves on the shared DOM event for the page. */
export interface ClickStamp { __vtFeatPoint?: [number, number]; __vtFeatSymbol?: MapSymbol | null }

/** The symbol the clicked feature was drawn with, for the card it opens. Last handler wins, as the last card does. */
export function stampClickedSymbol(oe: ClickStamp, feature: unknown): void {
  oe.__vtFeatSymbol = symbolOfFeature(feature);
}

// CLICK-TARGET REGISTRY (2026-12-10, "click a line and it tells you what it
// is"): every layer handler bound here is also recorded per map, so the
// tolerant line picker (lib/linePick.ts) can hand a near-miss on a 1px line
// to the SAME handler an exact hit would have reached — one card per layer,
// never a second describer drifting from the first.
const clickTargets = new WeakMap<object, Map<string, (e: unknown) => void>>();

/** record `handler` as the click target for `layerId` on `map` */
export function registerClickTarget(map: object, layerId: string, handler: (e: unknown) => void): () => void {
  let m = clickTargets.get(map);
  if (!m) { m = new Map(); clickTargets.set(map, m); }
  m.set(layerId, handler);
  return () => { if (m!.get(layerId) === handler) m!.delete(layerId); };
}

/** the click handler a layer registered, or undefined */
export function clickTargetFor(map: object, layerId: string): ((e: unknown) => void) | undefined {
  return clickTargets.get(map)?.get(layerId);
}

export function attachLayerInteractions(
  map: InteractiveMap,
  layerIds: string | string[],
  onClick: (e: any) => void,
): () => void {
  const ids = Array.isArray(layerIds) ? layerIds : [layerIds];
  // AIRCRAFT CLICK CLAIM (2026-07-21): the 3D plane picker stamps
  // __vtAirClaim on the shared originalEvent when a plane is genuinely
  // under the cursor — a plane parked next to a mapped site must win the
  // click over the site marker. Ground handlers on the same click event
  // stand down; unclaimed clicks behave exactly as before.
  const guardedClick = (e: any) => {
    if (e?.originalEvent?.__vtAirClaim) return;
    // one decision per tap (lib/tapPick.ts): only the chosen thing's own
    // handler runs, and only when that decision calls it
    if (e?.originalEvent?.__vtPick && !e.vtChosen) return;
    // symmetric claim (round 16 "click off the plane … it keeps the
    // curtain"): a landed feature click marks the event so the deferred
    // click-off handler clears the plane's trail WITHOUT closing the card
    // this handler just opened (layer-scoped listeners only fire when the
    // layer was genuinely hit)
    try {
      if (e?.originalEvent) {
        e.originalEvent.__vtFeatClaim = true;
        stampClickedPoint(e.originalEvent, e.features?.[0]);
        stampClickedSymbol(e.originalEvent, e.features?.[0]);
      }
    } catch {}
    onClick(e);
  };
  const onEnter = () => { map.getCanvas().style.cursor = "pointer"; };
  const onLeave = () => { map.getCanvas().style.cursor = ""; };
  const unregister: Array<() => void> = [];
  for (const id of ids) {
    map.on("click", id, guardedClick);
    map.on("mouseenter", id, onEnter);
    map.on("mouseleave", id, onLeave);
    unregister.push(registerClickTarget(map, id, guardedClick));
  }
  return () => {
    unregister.forEach((u) => u());
    for (const id of ids) {
      try {
        map.off("click", id, guardedClick);
        map.off("mouseenter", id, onEnter);
        map.off("mouseleave", id, onLeave);
      } catch { /* layer already gone */ }
    }
  };
}
