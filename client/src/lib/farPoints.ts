// Fixed instruments and stations seen from space (Mike, 2026-12-28: "those floating sensors in the ocean i can see them
// from space need to be a zoom level"). An icon keeps its size while the Earth shrinks, so thousands of stations cover
// it. A layer passed through zoomedInOnly draws nothing until a continent or an ocean fills the screen, then comes in
// softly over the next zoom steps. Events (quakes, storms, fires) are not here: seeing where they are on the whole
// Earth is their point. The Layers list says "zoom in to see these" while one is switched on and hidden.
import { useCallback, useSyncExternalStore } from "react";

export const FAR_HIDE_BELOW = 3;
export const FAR_FULL_FROM = 3.8;

/** registry ids of the layers drawn this way */
export const ZOOMED_IN_LAYERS: ReadonlySet<string> = new Set([
  "ocean_sensors", "buoys", "tide_gauges", "air_monitors", "airport_wx", "snow_depth",
  "comm_towers", "data_centers", "dams", "wind_turbines", "offshore_platforms", "plate_readers",
]);
export const ZOOM_IN_NOTE = "zoom in to see these";

type Def = Record<string, unknown>;

/** The symbol layer, hidden below FAR_HIDE_BELOW and fading in to its own opacity by FAR_FULL_FROM. */
export function zoomedInOnly<T extends Def>(def: T): T & { minzoom: number } {
  const paint = (def.paint ?? {}) as Def, layout = (def.layout ?? {}) as Def;
  const fade = (full: unknown) => ["interpolate", ["linear"], ["zoom"], FAR_HIDE_BELOW, 0, FAR_FULL_FROM, full ?? 1];
  return {
    ...def,
    minzoom: Math.max(FAR_HIDE_BELOW + 0.1, Number(def.minzoom ?? 0)), // a symbol too faint to see must not take a tap
    paint: { ...paint, "icon-opacity": fade(paint["icon-opacity"]), ...(layout["text-field"] ? { "text-opacity": fade(paint["text-opacity"]) } : {}) },
  };
}

interface ZoomMap { getZoom(): number; on(t: "zoom", f: () => void): unknown; off(t: "zoom", f: () => void): unknown }

/** true while such a layer is hidden or nearly so; changes only when that does */
export function useTooFar(map: ZoomMap | null): boolean {
  const subscribe = useCallback((f: () => void) => {
    if (!map) return () => {};
    map.on("zoom", f);
    return () => { map.off("zoom", f); };
  }, [map]);
  return useSyncExternalStore(subscribe, () => !!map && map.getZoom() < FAR_HIDE_BELOW + 0.2, () => false);
}
