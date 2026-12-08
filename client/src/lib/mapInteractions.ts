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

import { getPickRouter, isRoutableMap } from "./pickRouter.js";

// Structural type so this is unit-testable with a fake map (no maplibre needed).
export interface InteractiveMap {
  on(type: string, layerId: string, handler: (e: any) => void): void;
  off(type: string, layerId: string, handler: (e: any) => void): void;
  getCanvas(): { style: { cursor: string } };
}

export function attachLayerInteractions(
  map: InteractiveMap,
  layerIds: string | string[],
  onClick: (e: any) => void,
): () => void {
  const ids = Array.isArray(layerIds) ? layerIds : [layerIds];
  // PICK ROUTER (2026-12-08): on a real map, clicks are arbitrated by the
  // one router (lib/pickRouter.ts) — a padded screen-space query against
  // geometry projected through the live 3D camera, competing with the
  // satellite/aircraft pickers — instead of MapLibre's exact-pixel
  // layer-scoped hit test, which missed thin lines (cables) and let the
  // satellite coverage fallback take the click. Hover cursor stays on the
  // layer-scoped enter/leave events. Maps without query/project (the unit
  // fakes) keep the legacy layer-scoped binding below.
  if (isRoutableMap(map)) {
    const unregister = getPickRouter(map).registerLayers(ids, onClick);
    const onEnterR = () => { map.getCanvas().style.cursor = "pointer"; };
    const onLeaveR = () => { map.getCanvas().style.cursor = ""; };
    for (const id of ids) {
      map.on("mouseenter", id, onEnterR);
      map.on("mouseleave", id, onLeaveR);
    }
    return () => {
      unregister();
      // map.off for a layer id is a listener-list removal (no layer lookup),
      // so it is safe after the layer was removed
      for (const id of ids) {
        map.off("mouseenter", id, onEnterR);
        map.off("mouseleave", id, onLeaveR);
      }
    };
  }
  // AIRCRAFT CLICK CLAIM (2026-07-21): the 3D plane picker stamps
  // __vtAirClaim on the shared originalEvent when a plane is genuinely
  // under the cursor — a plane parked next to a mapped site must win the
  // click over the site marker. Ground handlers on the same click event
  // stand down; unclaimed clicks behave exactly as before.
  const guardedClick = (e: any) => {
    if (e?.originalEvent?.__vtAirClaim) return;
    // symmetric claim (round 16 "click off the plane … it keeps the
    // curtain"): a landed feature click marks the event so the deferred
    // click-off handler clears the plane's trail WITHOUT closing the card
    // this handler just opened (layer-scoped listeners only fire when the
    // layer was genuinely hit)
    try { if (e?.originalEvent) e.originalEvent.__vtFeatClaim = true; } catch {}
    onClick(e);
  };
  const onEnter = () => { map.getCanvas().style.cursor = "pointer"; };
  const onLeave = () => { map.getCanvas().style.cursor = ""; };
  for (const id of ids) {
    map.on("click", id, guardedClick);
    map.on("mouseenter", id, onEnter);
    map.on("mouseleave", id, onLeave);
  }
  return () => {
    for (const id of ids) {
      try {
        map.off("click", id, guardedClick);
        map.off("mouseenter", id, onEnter);
        map.off("mouseleave", id, onLeave);
      } catch { /* layer already gone */ }
    }
  };
}
