// column - one column of air: from what the satellites, the radar, the airports
// and the forecast model say about a spot to the cloud that is drawn there.
//
// WHAT IS MEASURED AND WHAT IS NOT (the panel and the tap say so too)
//  · Where cloud is, and how cold and how thick its top is: MEASURED, from
//    space, all over the world between about 72 S and 72 N once an hour (NOAA's
//    mosaic of five weather satellites) and every 10 minutes at 2 km over the
//    Americas (NOAA's own cloud top height and optical depth from GOES).
//  · Height of the top outside the GOES close-up: ESTIMATED from how cold it
//    is, with the forecast model's temperatures. Tested on 2026-12-29 against
//    NOAA's own heights for the same moment (research/clouds_3d.md has the
//    numbers): thick cloud half a kilometre to one and a half low, thin high
//    cloud much rougher.
//  · Height of the base: MEASURED at airports (their laser ceilometers and
//    observers), up to 12,000 ft at most US ones. Elsewhere ESTIMATED: the top
//    less the thickness its optical depth suggests, or the level where moist
//    ground air starts to condense.
//  · Low cloud under high cloud, and cloud past 72 degrees: the forecast MODEL.
//
// Never for flying. Pure.

/** m per step of a stored height: 255 steps reach 19.1 km */
export const M_STEP = 75;
export const TOP_KM = (255 * M_STEP) / 1000;
/** how thick the thickest cloud is held to be, in the drawing's own optical depth (stored 0..255) */
export const TAU_MAX = 3.5;

/** where a base height comes from: how sure the drawing may look */
export const BASE_FROM = { none: 0, model: 1, satellite: 2, airport: 3 } as const;

const clamp = (v: number, a: number, b: number): number => Math.min(b, Math.max(a, v));
const logistic = (x: number): number => 1 / (1 + Math.exp(-x));

/** The mosaic's 0..255 to the temperature it stands for, K (the weather services' own scale; checked against GOES to 1 K). */
export const kelvinOf = (count: number): number => (count > 176 ? 418 - count : 330 - count / 2);

export interface Seen {
  /** K: infrared window, water vapour */
  ir: number; wv: number;
  /** K: the ground or sea, the air at 2 m (model) */
  skin: number; air2: number;
  land: number;
  /** model cloud cover, 0..1 */
  low: number; mid: number; high: number;
}

/**
 * How sure we are that a dot is cloud, 0..1: mostly how much colder it is than
 * the ground under it. The weights are a fit to NOAA's own cloud mask (60,000
 * dots, 2026-12-29 20 UTC): right on 81 of 100 dots it was not fitted to.
 */
export function cloudChance(s: Seen): number {
  const d = Math.min(s.skin - s.ir, 40), d2 = Math.min(s.air2 - s.ir, 40), gap = s.ir - s.wv;
  const sea = 27.305 + 0.062 * d + 0.181 * d2 + 1.259 * s.low + 0.041 * s.mid + 0.05 * s.high - 0.126 * gap - 0.089 * s.wv;
  const ground = 4.936 + 0.204 * d - 0.115 * d2 + 1.547 * s.low + 0.978 * s.mid + 0.939 * s.high - 0.068 * gap - 0.013 * s.wv;
  return logistic(sea * (1 - s.land) + ground * s.land);
}

/** Optical depth from the same dots (fit as above; within a factor of about four). GOES measures it, this fills in elsewhere. */
export const depthFromTemps = (s: Seen, topM: number): number =>
  // over snow in a polar night cloud and ground are equally cold: little contrast says little about thickness
  (s.skin < 262 ? clamp((s.skin - s.ir) / 25, 0.12, 1) : 1) * clamp(Math.exp(3.179 - 0.048 * Math.min(s.skin - s.ir, 60) - 0.055 * (s.ir - s.wv) + 0.244 * (topM / 1000)), 0.3, 100);

/** Thin high cloud lets the warm ground shine through and seems lower than it is; the water vapour picture sees it better. */
export function topOf(s: Seen, atIr: number, atWv: number): number {
  const w = clamp((240 - s.wv) / 8 + (s.high - 0.5) * 0.8, 0, 1);
  return atIr + (Math.max(atIr, atWv) - atIr) * w;
}

/** How dense a cloud of this optical depth is drawn: it hides the share of the ground that a real one throws back as white (a depth of 6 half, 30 nearly nine tenths). */
export const lookOf = (depth: number): number => clamp(1.3 * Math.log(1 + Math.max(0, depth) / 7.7), 0, TAU_MAX);

/**
 * Metres from top to base for an optical depth. A sheet of water cloud low down
 * is a few hundred metres, ice up high is spread over kilometres, a storm fills
 * the whole height. The two curves are a fit to the bases of NOAA's VIIRS on
 * 2026-12-29 (7,986 dots off the US west coast and in the tropics) and were
 * checked on another pass; research/clouds_3d.md has the numbers.
 */
export const thicknessM = (depth: number, topM: number): number => {
  const d = Math.max(0.1, depth), high = clamp((topM - 2500) / 5500, 0, 1);
  return clamp(380 * d ** 0.42 * (1 - high) + 850 * d ** 0.64 * high, 250, Math.max(300, topM));
};

/** Height above the ground where air lifted from it starts to condense, m (125 m for every degree between it and its dew point). */
export const condensesAt = (tK: number, dewK: number): number => clamp(125 * (tK - dewK), 60, 4000);

/** the spread-out top of a storm, m thick where it is dry below */
export const ANVIL_M = 4200;
/**
 * A storm's top spreads far past the storm itself. From above both look alike;
 * the radar tells them apart: where nothing falls under a tall cloud, it hangs
 * in the air and does not stand on the ground. Estimated; low cloud under it
 * becomes a layer of its own.
 */
export function hang(c: Column, groundM: number, rain: number | null, lowCover: number): Column {
  const tall = clamp((c.topM - groundM - 8500) / 2500, 0, 1);
  if (rain == null || !c.look || !tall || c.topM - c.baseM <= ANVIL_M) return c;
  const k = tall * (1 - clamp(rain * 1.5, 0, 1)), baseM = c.baseM + (c.topM - ANVIL_M - c.baseM) * k;
  return k < 0.02 ? c : { ...c, baseM, from: k > 0.3 ? BASE_FROM.satellite : c.from, under: Math.max(c.under, k * Math.max(lowCover, c.from === BASE_FROM.airport ? 0.7 : 0)) };
}

export interface Column { topM: number; baseM: number; look: number; under: number; from: number }

/**
 * The cloud over one spot. `lowBaseM` is where low cloud would start here;
 * `measured` says that an airport close by measured it.
 */
export function columnOf(topM: number, depth: number, chance: number, lowBaseM: number, groundM: number, lowCover: number, measured: boolean): Column {
  const seen = clamp((chance - 0.55) / 0.3, 0, 1);
  if (seen <= 0) return { topM: 0, baseM: 0, look: 0, under: 0, from: BASE_FROM.none };
  const top = Math.max(topM, groundM + 250);
  let base = top - thicknessM(depth, top - groundM), from: number = BASE_FROM.satellite;
  // cloud that reaches down to where low cloud starts, stands on it: that is what makes bases flat
  if (base < lowBaseM + 900) { base = Math.min(lowBaseM, top - 200); from = measured ? BASE_FROM.airport : base === lowBaseM ? BASE_FROM.model : BASE_FROM.satellite; }
  base = Math.max(base, groundM);
  const through = Math.exp(-lookOf(depth) * 0.8); // what a satellite can't see under thick cloud isn't drawn twice
  return { topM: top, baseM: base, look: lookOf(depth) * seen, under: base > lowBaseM + 1200 ? lowCover * seen * (0.35 + 0.65 * through) : 0, from };
}
