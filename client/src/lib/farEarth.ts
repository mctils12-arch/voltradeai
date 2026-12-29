// THE EARTH FROM FAR OUT (owner 2026-12-27, phone screenshot: the whole Earth
// under a pile of plane icons, wind numbers spilling off its edge).
//
// An icon, a number or a line keeps its size on the screen while the Earth
// shrinks, so far enough out they cover it. Past the height where planes, ships
// and trains already fade (MARKER_LOD in pages/datamap.tsx) every other mark on
// the ground fades too, and comes back on the way in. What belongs to the Earth
// from far stays: the pictures laid on it, day and night, country borders, and
// everything that is really out there (satellites, solar storms: own layers).
//
// A faded layer has a constant opacity of 0, which MapLibre skips when it draws,
// so 47 layers cost the far view nothing.

type Value = unknown;
interface LayerSpec { id: string; type: string }
export interface FarMap {
  getLayersOrder(): string[];
  getLayer(id: string): LayerSpec | undefined;
  getPaintProperty(id: string, name: string): Value;
  setPaintProperty(id: string, name: string, value: Value, opts?: { validate?: boolean }): unknown;
}

const PROPS: Record<string, string[]> = {
  symbol: ["icon-opacity", "text-opacity"],
  circle: ["circle-opacity", "circle-stroke-opacity"],
  line: ["line-opacity"],
  fill: ["fill-opacity"],
  "fill-extrusion": ["fill-extrusion-opacity"],
  heatmap: ["heatmap-opacity"],
};
/** borders, day and night, and the lines and marks of the one thing the user picked */
const STAYS = /^(borders-(country|disputed)|daynight-|trail-|vt-trace|sat-)/;

/** the fade has some give, so a finger resting at that height doesn't blink it */
export const farNow = (was: boolean, markerOpacity: number): boolean => markerOpacity <= (was ? 0.6 : 0.4);

/** `owned`: layers another pass fades by itself */
export function farEarth(map: FarMap, owned: ReadonlySet<string>): { set(far: boolean): void; refresh(): void; release(): void } {
  const kept = new Map<string, Value>(); // "layer|property" -> the layer's own value
  let far = false;
  const hide = () => {
    for (const id of map.getLayersOrder()) {
      if (owned.has(id) || STAYS.test(id)) continue;
      for (const p of PROPS[map.getLayer(id)?.type ?? ""] ?? []) {
        const now = map.getPaintProperty(id, p);
        if (now === 0) continue; // faded already, by this or by the layer itself
        kept.set(`${id}|${p}`, now);
        map.setPaintProperty(id, p, 0, { validate: false });
      }
    }
  };
  const show = () => {
    for (const [k, v] of kept) {
      const [id, p] = k.split("|");
      // a value set meanwhile is newer than the one kept here
      if (map.getLayer(id) && map.getPaintProperty(id, p) === 0) map.setPaintProperty(id, p, v, { validate: false });
    }
    kept.clear();
  };
  return {
    set(next) { if (next !== far) { far = next; if (far) hide(); else show(); } },
    /** layers that arrived, or were drawn again, while far out */
    refresh() { if (far) hide(); },
    release() { far = false; show(); },
  };
}
