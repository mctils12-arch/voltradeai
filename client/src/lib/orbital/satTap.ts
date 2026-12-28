// A SATELLITE IS AS BIG TO THE FINGER AS IT IS TO THE EYE (owner 2026-12-28:
// satellites are "hard to click on", and the map "thinks i click on something
// else"). The one place that decides what a tap picks (lib/tapPick) measures
// how far away a thing is. For satellites that was the distance to the middle
// of the picture, 11 px at most for a mouse: a tap on the solar wing of a
// satellite drawn 300 px wide missed it, and took the bay below it instead.
// Here the distance is to the edge of what is drawn; on the picture it is 0.

import type { Map as MapLibreMap } from "maplibre-gl";
import type { OwnHit } from "../tapPick.js";
import { glideDtSecWarp, type SatLayer } from "./satLayer.js";
import { glidePositions } from "./spaceJunk.js";
import { nearInLayer } from "./spaceJunkLayer.js";
import { pickNearestSatelliteScreen, pickNearestSatelliteScreenMercator } from "./pick.js";
import type { GpRecord } from "./tle.js";

/** half the size of a plain satellite mark, px */
export const MARK_RADIUS_PX = 4;
/** the widest small picture (modelLayer's DESIGN_MINI_PIXELS), half of it */
export const MINI_RADIUS_PX = 29;

export interface Drawn {
  /** the followed satellite, drawn large; -1 = none */
  focus: number;
  /** half of its drawn size, px */
  focusRadius: number;
  /** half the drawn size of any other one, px */
  radiusOf(index: number): number;
}

/** Hits by distance to the picture's edge, nearest first, only those within `r`. */
export function byEdge(hits: readonly OwnHit[], r: number, radiusOf: (index: number) => number): OwnHit[] {
  return hits.map((h) => ({ ...h, dist: Math.max(0, h.dist - radiusOf(h.index)) })).filter((h) => h.dist <= r).sort((a, b) => a.dist - b.dist);
}

/** How far the tap is from the middle of ONE satellite, px; null when it is not on the screen's near side or out of `max`. */
export function distanceTo(layer: SatLayer, rec: GpRecord, index: number, map: MapLibreMap, p: { x: number; y: number }, max: number): number | null {
  const pass = layer.getPositions(), stride = layer.getStride();
  if (!pass || layer.getGlobalOpacity() <= 0) return null;
  const one = Float32Array.from(pass.subarray(index * stride, (index + 1) * stride)), at = layer.getTickTime();
  const pos = glidePositions(one, at == null ? 0 : glideDtSecWarp(performance.now(), at, layer.getTimeScale()));
  const c = map.getCanvas(), w = c.clientWidth || 1, h = c.clientHeight || 1, cam = layer.getGlobeCamera();
  const globe = layer.getGlobeProjection(), merc = layer.getMercatorProjection();
  const hit = globe ? pickNearestSatelliteScreen(pos, stride, [rec], globe, p.x, p.y, w, h, max, cam)
    : merc ? pickNearestSatelliteScreenMercator(pos, stride, [rec], merc, p.x, p.y, w, h, max, cam) : null;
  return hit?.distPx ?? null;
}

/** The satellites under or near a tap, by what is drawn. */
export function satellitesNear(
  layer: SatLayer | null, recs: readonly GpRecord[] | null, map: MapLibreMap, p: { x: number; y: number }, r: number, max: number,
  name: (g: GpRecord) => string, drawn: Drawn,
): OwnHit[] {
  const hits = nearInLayer(layer, recs, map, p, r + MINI_RADIUS_PX, max, name).filter((h) => h.index !== drawn.focus);
  const rec = recs?.[drawn.focus];
  if (layer && rec) {
    const dist = distanceTo(layer, rec, drawn.focus, map, p, r + drawn.focusRadius);
    if (dist != null) hits.push({ index: drawn.focus, dist, label: name(rec), height: layer.getPositions()?.[drawn.focus * layer.getStride() + 2] });
  }
  return byEdge(hits, r, (i) => (i === drawn.focus ? drawn.focusRadius : drawn.radiusOf(i)));
}
