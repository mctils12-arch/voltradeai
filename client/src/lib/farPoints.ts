// Fixed instruments and stations seen from space (Mike, 2026-12-28: "those floating sensors in the ocean i can see them
// from space need to be a zoom level"). An icon keeps its size while the Earth shrinks, so thousands of stations cover
// it. A layer passed through zoomedInOnly draws nothing until a continent or an ocean fills the screen, then comes in
// softly over the next zoom steps. Events (quakes, storms, fires) are not here: seeing where they are on the whole
// Earth is their point. The Layers list says "zoom in to see these" while one is switched on and hidden.
import { useCallback, useSyncExternalStore } from "react";

export interface FarRange { hideBelow: number; fullFrom: number }
export const ON_LAND: FarRange = { hideBelow: 3, fullFrom: 3.8 };
/** Instruments at sea wait longer: at zoom 3.3 a computer screen still shows the round Earth, and an open ocean has
 *  thousands of floats (Mike, 2026-12-28, again: "I still see the underwater sensors from space"). */
export const AT_SEA: FarRange = { hideBelow: 4, fullFrom: 4.6 };

/** registry ids of the layers drawn this way */
export const ZOOMED_IN_LAYERS: ReadonlyMap<string, FarRange> = new Map([
  ...["ocean_sensors", "buoys", "tide_gauges"].map((id) => [id, AT_SEA] as const),
  ...["air_monitors", "airport_wx", "snow_depth", "comm_towers", "data_centers", "dams", "wind_turbines", "offshore_platforms", "plate_readers"].map((id) => [id, ON_LAND] as const),
]);
export const ZOOM_IN_NOTE = "zoom in to see these";

type Def = Record<string, unknown>;

/** The symbol layer, hidden below `far.hideBelow` and fading in to its own opacity by `far.fullFrom`. */
export function zoomedInOnly<T extends Def>(def: T, far: FarRange = ON_LAND): T & { minzoom: number } {
  const paint = (def.paint ?? {}) as Def, layout = (def.layout ?? {}) as Def;
  const fade = (full: unknown) => ["interpolate", ["linear"], ["zoom"], far.hideBelow, 0, far.fullFrom, full ?? 1];
  return {
    ...def,
    minzoom: Math.max(far.hideBelow + 0.1, Number(def.minzoom ?? 0)), // a symbol too faint to see must not take a tap
    paint: { ...paint, "icon-opacity": fade(paint["icon-opacity"]), ...(layout["text-field"] ? { "text-opacity": fade(paint["text-opacity"]) } : {}) },
  };
}

interface ZoomMap { getZoom(): number; on(t: "zoom", f: () => void): unknown; off(t: "zoom", f: () => void): unknown }

const hiddenAt = (zoom: number, far: FarRange): boolean => zoom < far.hideBelow + 0.2;

/** Says of a registry id whether its symbols are hidden or nearly so; the page draws again only when that changes. */
export function useTooFar(map: ZoomMap | null): (id: string) => boolean {
  const subscribe = useCallback((f: () => void) => {
    if (!map) return () => {};
    map.on("zoom", f);
    return () => { map.off("zoom", f); };
  }, [map]);
  const step = useSyncExternalStore(subscribe, () => (map ? [AT_SEA, ON_LAND].filter((r) => hiddenAt(map.getZoom(), r)).length : 0), () => 0);
  return (id) => { const far = ZOOMED_IN_LAYERS.get(id); return !!far && step >= (far === AT_SEA ? 1 : 2); };
}
