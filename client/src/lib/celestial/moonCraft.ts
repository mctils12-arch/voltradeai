// moonCraft: which lander or rover stands where on the Moon, how it faces and how big it is (2026-12-29, owner: "can we
// get 3d render of the stuff on the moon like the rover and the landers for the missions"). Pure data and maths; the
// drawing is moonLanders.ts, the shapes come from scripts/models/landers.mjs and nasa.mjs.
//
// PLACES are lunarMissions.ts's own surveyed ones, plus the parked cars and Yutu from the same LROC lists (Wagner et al.
// 2017, lroc.im-ldi.com). A rover whose resting place is not published there (Yutu-2, Pragyan) is not drawn, and neither
// is anything that crashed: nobody knows the shape of what is left. Those keep their symbol.
import { MOON_RADIUS_M, lonLatToBody, type Vec3 } from "./moonGlobeMath.ts";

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

const at = (site: string, model: string, lat: number, lon: number, face?: number): MoonCraftSpot => ({ site, model, lat, lon, face: face ?? 0, faceKnown: face !== undefined });
export const MOON_CRAFT: readonly MoonCraftSpot[] = [
  // every Apollo lander came down with the Sun behind it and its ladder to the west
  at("apollo11", "nasa_lm", 0.67416, 23.47314, 270), at("apollo12", "nasa_lm", -3.0128, -23.4219, 270), at("apollo14", "nasa_lm", -3.64589, -17.47194, 270),
  at("apollo15", "nasa_lm", 26.13239, 3.6333, 270), at("apollo16", "nasa_lm", -8.9734, 15.5011, 270), at("apollo17", "nasa_lm", 20.1911, 30.7723, 270),
  at("apollo15", "moon_lrv", 26.13174, 3.63803), at("apollo16", "moon_lrv", -8.9729, 15.5037, 180), at("apollo17", "moon_lrv", 20.1896, 30.7769),
  at("luna9", "moon_luna9", 7.08, -64.37), at("luna13", "moon_luna13", 18.87, -62.05),
  at("luna16", "moon_luna16", -0.5137, 56.3638), at("luna20", "moon_luna16", 3.7863, 56.6242), at("luna24", "moon_luna16", 12.7142, 62.2129),
  at("luna17", "moon_luna17", 38.23764, -35.00163), at("luna21", "moon_luna17", 25.9994, 30.4076),
  at("lunokhod1", "moon_lunokhod", 38.315, -35.0081), at("lunokhod2", "moon_lunokhod", 25.8323, 30.9222),
  at("surveyor1", "moon_surveyor", -2.4745, -43.3398), at("surveyor3", "moon_surveyor3", -3.0162, -23.418),
  at("change3", "moon_change3", 44.1214, -19.5116), at("change3", "moon_yutu", 44.1208, -19.5122), at("change4", "moon_change3", -45.457, 177.589),
  at("change5", "moon_change5", 43.0576, -51.9161), at("change6", "moon_change5", -41.6385, -153.9852),
  at("chandrayaan3", "moon_vikram", -69.3741, 32.32),
  at("slim", "moon_slim", -13.316, 25.251, 90),        // its solar side, the back of the model once it stands on its nose, looks west
  at("im1", "moon_im1", -80.13, 1.44), at("im2", "moon_im2", -84.7906, 29.1957), at("blueghost1", "moon_blueghost", 18.562, 61.81),
];
/** the one a site is known by: its lander, or the rover where the site is the rover's. */
export const siteCraft = (siteId: string): MoonCraftSpot | undefined => MOON_CRAFT.find((c) => c.site === siteId);
export const craftSizeM = (c: MoonCraftSpot): number => MODEL_M[c.model][0];

const D2R = Math.PI / 180;
/** east, north and up of a place, in the Moon's own axes. */
export function placeAxes(lonDeg: number, latDeg: number): { e: Vec3; n: Vec3; up: Vec3 } {
  const lo = lonDeg * D2R, la = latDeg * D2R;
  return { e: { x: -Math.sin(lo), y: Math.cos(lo), z: 0 }, n: { x: -Math.sin(la) * Math.cos(lo), y: -Math.sin(la) * Math.sin(lo), z: Math.cos(la) }, up: lonLatToBody(lonDeg, latDeg) };
}
/** metres along the ground between two places a few kilometres apart at most, east and north. */
export function groundOffsetM(fromLon: number, fromLat: number, lon: number, lat: number): { e: number; n: number } {
  const dLon = ((lon - fromLon + 540) % 360) - 180;
  return { e: dLon * D2R * Math.cos(fromLat * D2R) * MOON_RADIUS_M, n: (lat - fromLat) * D2R * MOON_RADIUS_M };
}

/** how near the camera comes, in lengths of the craft. */
const CLOSE = 1.15;
/** The nearest craft to a point on the ground and how far it is, metres; null when none is within `reachM`. */
export function nearestCraft(lonDeg: number, latDeg: number, reachM = 3000): { c: MoonCraftSpot; distM: number } | null {
  const reachDeg = reachM / MOON_RADIUS_M / D2R;
  let best: { c: MoonCraftSpot; distM: number } | null = null;
  for (const c of MOON_CRAFT) {
    if (Math.abs(c.lat - latDeg) > reachDeg) continue;
    const o = groundOffsetM(c.lon, c.lat, lonDeg, latDeg), d = Math.hypot(o.e, o.n);
    if (d <= reachM && (!best || d < best.distM)) best = { c, distM: d };
  }
  return best;
}
/** Lowest camera distance over a point: beside a craft down to the craft itself, rising to `usual` as you leave it. */
export function craftFloorM(lonDeg: number, latDeg: number, usual: number): number {
  const near = nearestCraft(lonDeg, latDeg, usual);
  if (!near) return usual;
  const close = Math.min(usual, craftSizeM(near.c) * CLOSE);
  return close + (usual - close) * (near.distM / usual);
}

/** How far over the ground the camera's middle is held beside a craft, metres: nearly half its height, gone a few lengths away. */
export function liftM(lonDeg: number, latDeg: number): number {
  const near = nearestCraft(lonDeg, latDeg, 30);
  return near ? MODEL_M[near.c.model][1] * 0.45 * Math.max(0, 1 - near.distM / (craftSizeM(near.c) * 3)) : 0;
}

/** What the card says about the model, or null where only the symbol stands. */
export function craftNote(siteId: string, uncertain: boolean): string | null {
  const c = siteCraft(siteId);
  if (!c) return null;
  const lm = c.model === "nasa_lm", out: string[] = [];
  out.push(lm ? "The 3D lander is NASA's own model, at its real size." : c.model === "moon_change5" ? "The 3D lander is drawn by us from the mission's photos; its exact size is not published, so it is an estimate." : "The 3D model is drawn by us from its published size and the mission's photos.");
  if (lm || c.model === "moon_luna16" || c.model === "moon_change5") out.push("It is shown as it landed. The upper half took off again, and the lower half still stands there.");
  if (uncertain) out.push("Its exact spot was never found, so it stands at the reported one.");
  if (!c.faceKnown) out.push("Which way it faces is not known.");
  out.push("Very close up the ground's fine grain is drawn, not photographed.");
  return out.join(" ");
}
