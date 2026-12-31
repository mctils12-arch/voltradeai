// moonCraft: which lander or rover stands where on the Moon, how it faces and how big it is (2026-12-29, owner: "can we
// get 3d render of the stuff on the moon like the rover and the landers for the missions"). Pure data and maths; the
// drawing is moonLanders.ts, the shapes come from scripts/models/landers.mjs and nasa.mjs.
//
// PLACES are lunarMissions.ts's own surveyed ones, plus the parked cars and Yutu from the same LROC lists (Wagner et al.
// 2017, lroc.im-ldi.com). A rover whose resting place is not published there (Yutu-2, Pragyan) is not drawn, and neither
// is anything that crashed: nobody knows the shape of what is left. Those keep their symbol.
import { LUNAR_SITES } from "./lunarMissions.ts";
import { fmtMeters } from "../units.ts";
import { MOON_RADIUS_M, PATCH_SEGS, lonLatToBody, type DrawTile, type Vec3 } from "./moonGlobeMath.ts";

export interface MoonCraftSpot {
  /** the landing site whose card and symbol it belongs to. */
  site: string;
  model: string;
  lat: number; lon: number;
  /** where its front looks, degrees from north through east. */
  face: number;
  /** false = drawn facing some way, because no source says which. */
  faceKnown: boolean;
}
/** longest side and height as built, metres (checked against MODELS.json by the test). */
export const MODEL_M: Record<string, readonly [size: number, height: number]> = {
  nasa_lm: [9.45, 7.37], moon_lrv: [3.41, 2.38], moon_luna9: [1.01, 1.0], moon_luna13: [3.58, 1.0], moon_luna16: [3.95, 3.95], moon_luna17: [6.33, 1.61],
  moon_lunokhod: [4.09, 1.76], moon_surveyor: [3.8, 2.96], moon_surveyor3: [3.8, 2.96], moon_change3: [4.73, 2.9], moon_change5: [5.08, 3.25], moon_yutu: [2.17, 1.6],
  moon_vikram: [4.43, 2.5], moon_slim: [2.7, 2.44], moon_im1: [4.92, 2.78], moon_im2: [4.46, 3.56], moon_blueghost: [2.63, 2.35],
};

/** the craft of one body: where they stand, how big each model is, and the body's radius. */
export interface CraftSet { radiusM: number; spots: readonly MoonCraftSpot[]; sizes: Readonly<Record<string, readonly [size: number, height: number]>> }

/** Each stands at its site's own surveyed place, or at a `hardware` point of it (the parked cars, Yutu). */
const at = (model: string, siteId: string, face?: number, parked?: string): MoonCraftSpot => {
  const s = LUNAR_SITES.find((x) => x.id === siteId), p = parked ? s?.hardware?.find((h) => h.label === parked) : s;
  if (!p) throw new Error(`moonCraft: no place for ${siteId}`);
  return { site: siteId, model, lat: p.lat, lon: p.lon, face: face ?? 0, faceKnown: face !== undefined };
};
export const MOON_CRAFT: readonly MoonCraftSpot[] = [
  // every Apollo lander came down with the Sun behind it and its ladder to the west
  ...["apollo11", "apollo12", "apollo14", "apollo15", "apollo16", "apollo17"].map((s) => at("nasa_lm", s, 270)),
  at("moon_lrv", "apollo15", undefined, "LRV final parking"), at("moon_lrv", "apollo16", 180, "LRV final parking"), at("moon_lrv", "apollo17", undefined, "LRV final parking"),
  at("moon_luna9", "luna9"), at("moon_luna13", "luna13"), ...["luna16", "luna20", "luna24"].map((s) => at("moon_luna16", s)),
  at("moon_luna17", "luna17"), at("moon_luna17", "luna21"), at("moon_lunokhod", "lunokhod1"), at("moon_lunokhod", "lunokhod2"),
  at("moon_surveyor", "surveyor1"), at("moon_surveyor3", "surveyor3"),
  at("moon_change3", "change3"), at("moon_yutu", "change3", undefined, "Yutu final parking"), at("moon_change3", "change4"),
  at("moon_change5", "change5"), at("moon_change5", "change6"), at("moon_vikram", "chandrayaan3"),
  at("moon_slim", "slim", 90),        // its solar side, the back of the model once it stands on its nose, looks west
  at("moon_im1", "im1"), at("moon_im2", "im2"), at("moon_blueghost", "blueghost1"),
];
export const MOON_SET: CraftSet = { radiusM: MOON_RADIUS_M, spots: MOON_CRAFT, sizes: MODEL_M };
/** the one a site is known by: its lander, or the rover where the site is the rover's. */
export const siteCraft = (siteId: string, set: CraftSet = MOON_SET): MoonCraftSpot | undefined => set.spots.find((c) => c.site === siteId);
/** the rover parked near a site's lander, where there is one. */
export const parkedRover = (siteId: string, set: CraftSet = MOON_SET): MoonCraftSpot | undefined => set.spots.filter((c) => c.site === siteId)[1];
export const craftSizeM = (c: MoonCraftSpot, set: CraftSet = MOON_SET): number => set.sizes[c.model][0];

const D2R = Math.PI / 180;
/** east, north and up of a place, in the Moon's own axes. */
export function placeAxes(lonDeg: number, latDeg: number): { e: Vec3; n: Vec3; up: Vec3 } {
  const lo = lonDeg * D2R, la = latDeg * D2R;
  return { e: { x: -Math.sin(lo), y: Math.cos(lo), z: 0 }, n: { x: -Math.sin(la) * Math.cos(lo), y: -Math.sin(la) * Math.sin(lo), z: Math.cos(la) }, up: lonLatToBody(lonDeg, latDeg) };
}
/** metres along the ground between two places a few kilometres apart at most, east and north. */
export function groundOffsetM(fromLon: number, fromLat: number, lon: number, lat: number, radiusM = MOON_RADIUS_M): { e: number; n: number } {
  const dLon = ((lon - fromLon + 540) % 360) - 180;
  return { e: dLon * D2R * Math.cos(fromLat * D2R) * radiusM, n: (lat - fromLat) * D2R * radiusM };
}

/** How far from its middle the ground is held flat under a craft, and where it is the elevation's own again, metres: past
 *  its feet by a mesh step and a half, so every corner of the pieces they stand on is held. */
export function footing(sizeM: number, stepM: number): [hold: number, go: number] {
  const hold = sizeM * 0.75 + Math.min(stepM, 40) * 1.5;
  return [hold, hold + Math.max(sizeM, stepM * 2, 6)];
}
/** The longest mesh step of the drawn ground a craft's feet are on, metres. */
export function meshStepM(tiles: readonly DrawTile[], c: Pick<MoonCraftSpot, "lat" | "lon" | "model">): number {
  let most = 0;
  for (const { frame: f } of tiles) {
    const o = groundOffsetM(c.lon, c.lat, f.lon0 / D2R, f.lat0 / D2R), half = f.half * MOON_RADIUS_M, foot = MODEL_M[c.model][0] * 0.75;
    if (Math.abs(o.e) <= half * Math.cos(c.lat * D2R) + foot && Math.abs(o.n) <= half + foot) most = Math.max(most, (half * 2) / PATCH_SEGS);
  }
  return most || 3;
}

/** how near the camera comes, in lengths of the craft. */
const CLOSE = 1.15;
/** The nearest craft to a point on the ground and how far it is, metres; null when none is within `reachM`. */
export function nearestCraft(lonDeg: number, latDeg: number, reachM = 3000, set: CraftSet = MOON_SET): { c: MoonCraftSpot; distM: number } | null {
  const reachDeg = reachM / set.radiusM / D2R;
  let best: { c: MoonCraftSpot; distM: number } | null = null;
  for (const c of set.spots) {
    if (Math.abs(c.lat - latDeg) > reachDeg) continue;
    const o = groundOffsetM(c.lon, c.lat, lonDeg, latDeg, set.radiusM), d = Math.hypot(o.e, o.n);
    if (d <= reachM && (!best || d < best.distM)) best = { c, distM: d };
  }
  return best;
}
/** Lowest camera distance over a point: beside a craft down to the craft itself, rising to `usual` as you leave it. */
export function craftFloorM(lonDeg: number, latDeg: number, usual: number, set: CraftSet = MOON_SET): number {
  const near = nearestCraft(lonDeg, latDeg, usual, set);
  if (!near) return usual;
  const close = Math.min(usual, craftSizeM(near.c, set) * CLOSE);
  return close + (usual - close) * (near.distM / usual);
}

/** How far over the ground the camera's middle is held beside a craft, metres: nearly half its height, gone a few lengths away. */
export function liftM(lonDeg: number, latDeg: number, set: CraftSet = MOON_SET): number {
  const near = nearestCraft(lonDeg, latDeg, 30, set);
  return near ? set.sizes[near.c.model][1] * 0.45 * Math.max(0, 1 - near.distM / (craftSizeM(near.c, set) * 3)) : 0;
}

/** What the card says about the model, or null where only the symbol stands. */
export function craftNote(siteId: string, uncertain: boolean): string | null {
  const c = siteCraft(siteId);
  if (!c) return null;
  const lm = c.model === "nasa_lm", out: string[] = [];
  out.push(lm ? "The 3D lander is NASA's own model, at its real size." : c.model === "moon_change5" ? "The 3D lander is drawn by us from the mission's photos; its exact size is not published, so it is an estimate." : "The 3D model is drawn by us from its published size and the mission's photos.");
  if (lm || c.model === "moon_luna16" || c.model === "moon_change5") out.push("It is shown as it landed. The upper half took off again, and the lower half still stands there.");
  if (uncertain) out.push("Its exact spot was never found, so it stands at the reported one.");
  const r = parkedRover(siteId);
  if (r) {
    const o = groundOffsetM(c.lon, c.lat, r.lon, r.lat), way = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"][Math.round(((Math.atan2(o.e, o.n) / D2R + 360) % 360) / 45) % 8];
    out.push(`Its rover stands where it was parked, ${fmtMeters(Math.round(Math.hypot(o.e, o.n) / 10) * 10)} to the ${way}. Press Rover to go there.`);
  }
  if (!c.faceKnown) out.push("Which way it faces is not known.");
  out.push("Very close up the ground's fine grain is drawn, not photographed.");
  return out.join(" ");
}
