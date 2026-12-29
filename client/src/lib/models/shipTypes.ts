// SHIP -> MODEL. AIS says what KIND of ship it is and how big, never which
// design, so every ship model is a general shape of its class, stretched to
// the ship's own broadcast length and beam. The card always says so.
//
// Within one AIS class ("cargo", "tanker", "passenger") the data does not say
// what sort of ship it is. There the shape is the usual one for that size, and
// the card says it is "drawn as" that and nothing more. A sort is stated only
// when the ship's own name gives it away (a container line's prefix, "LNG").

import { fmtMeters } from "../units";

export interface ShipModel {
  model: string;
  /** class in words: what AIS (or the name) really says */
  of: string;
  /** the shape used where AIS leaves the sort open */
  as?: string;
  /** model's own size, m */
  lengthM: number;
  beamM: number;
}

const M = {
  containerL: { model: "ship_container_l", of: "large container ship", lengthM: 366, beamM: 51 },
  containerS: { model: "ship_container_s", of: "container ship", lengthM: 170, beamM: 27 },
  bulk: { model: "ship_bulk", of: "cargo ship", as: "a bulk carrier", lengthM: 229, beamM: 32.3 },
  bulkGeared: { model: "ship_bulk_g", of: "cargo ship", as: "a bulk carrier with cranes", lengthM: 190, beamM: 32.3 },
  coaster: { model: "ship_cargo", of: "cargo ship", as: "a small coastal freighter", lengthM: 90, beamM: 14 },
  carCarrier: { model: "ship_carcarrier", of: "car carrier", lengthM: 200, beamM: 32.3 },
  tanker: { model: "ship_tanker", of: "tanker", lengthM: 250, beamM: 44 },
  tankerSmall: { model: "ship_chem", of: "tanker", as: "a small product tanker", lengthM: 145, beamM: 23 },
  lpg: { model: "ship_lpg", of: "gas carrier", lengthM: 180, beamM: 29 },
  lng: { model: "ship_lng", of: "LNG carrier", lengthM: 290, beamM: 46 },
  lngMoss: { model: "ship_lng_moss", of: "LNG carrier with round tanks", lengthM: 290, beamM: 46 },
  cruise: { model: "ship_cruise", of: "large passenger ship", as: "a cruise ship", lengthM: 300, beamM: 37 },
  ropax: { model: "ship_ropax", of: "passenger ship", as: "a car ferry", lengthM: 170, beamM: 27 },
  ferry: { model: "ship_ferry", of: "passenger ship", as: "a small ferry", lengthM: 45, beamM: 12 },
  hsc: { model: "ship_hsc", of: "high-speed craft", as: "a catamaran ferry", lengthM: 45, beamM: 12.3 },
  tug: { model: "ship_tug", of: "tug", lengthM: 30, beamM: 11 },
  tugOcean: { model: "ship_tug_o", of: "large tug", lengthM: 52, beamM: 14 },
  trawler: { model: "ship_fishing", of: "fishing vessel", as: "a trawler", lengthM: 34, beamM: 9 },
  fishingSmall: { model: "ship_fishing_s", of: "small fishing boat", lengthM: 12, beamM: 4.1 },
  sail: { model: "ship_sail", of: "sailing vessel", lengthM: 14, beamM: 4.3 },
  motorBoat: { model: "ship_motorboat", of: "pleasure craft", as: "a motor boat", lengthM: 12, beamM: 3.9 },
  yacht: { model: "ship_yacht", of: "pleasure craft", as: "a motor yacht", lengthM: 28, beamM: 6.6 },
  superyacht: { model: "ship_superyacht", of: "pleasure craft", as: "a large yacht", lengthM: 70, beamM: 12 },
  navy: { model: "ship_navy", of: "military vessel", as: "a frigate", lengthM: 140, beamM: 18 },
  patrol: { model: "ship_cutter", of: "patrol or rescue vessel", as: "a patrol cutter", lengthM: 60, beamM: 10.2 },
  navySmall: { model: "ship_cutter", of: "military vessel", as: "a patrol ship", lengthM: 60, beamM: 10.2 },
  pilot: { model: "ship_pilot", of: "pilot, rescue or patrol boat", lengthM: 17, beamM: 5.2 },
  dredger: { model: "ship_dredger", of: "dredger", lengthM: 110, beamM: 22 },
  offshore: { model: "ship_offshore", of: "work vessel", as: "an offshore supply vessel", lengthM: 80, beamM: 18 },
} satisfies Record<string, ShipModel>;
export const SHIP_MODEL_IDS: string[] = [...new Set(Object.values(M).map((m) => m.model))];

const CONTAINER_LINE = /^(MSC|MAERSK|EVER|CMA CGM|COSCO|ONE|HMM|HYUNDAI|OOCL|YM|ZIM|APL|WAN HAI|SEALAND|NYK|MOL|KMTC|SITC|X-PRESS) |MAERSK$|EXPRESS$/;
// Car carriers: the operators' own naming habits. Size is checked too.
const CAR_CARRIER = /^(HOEGH|GLOVIS|MORNING) |^AUTO ?(ECO|ENERGY|BAY|BALTIC|PRESTIGE|PRIDE|PREMIER|PROGRESS|SKY|STAR|SUN|RACER|ASPIRE|ACHIEVE|ADVANCE)$| (HIGHWAY|LEADER)$/;
const LNG_NAME = /\bLNGC?\b|^(GASLOG|MARAN GAS|METHANE|FLEX|GOLAR) /;
// LNG ships with round tanks, by name: the first Qatar ships, the Australian
// North West Shelf fleet and four Norwegian ones.
const MOSS = /^(NORTHWEST (SANDERLING|SNIPE|SHEARWATER|SEAEAGLE|SANDPIPER|STORMPETREL)|ARCTIC (PRINCESS|LADY|VOYAGER|DISCOVERER)|AL (ZUBARAH|KHOR|RAYYAN|WAJBAH|BIDDA|JASRA|WAKRAH)|BROOG|ZEKREET)$/;
const GAS_NAME = /\b(LPG|GAS)\b/;
const FERRY_LINE = /^(STENA|FINN|COLOR|SPIRIT OF|PRIDE OF|SILJA|MOBY|SCANDLINES) ?| SEAWAYS$/;

const plausible = (v: number | null | undefined, lo: number, hi: number): number | null => {
  const n = Number(v); return v != null && Number.isFinite(n) && n >= lo && n <= hi ? n : null;
};

/** The class model for an AIS ship type, or null when the type is unknown. */
export function shipModelFor(shiptype: number | null | undefined, name?: string | null, lengthM?: number | null): ShipModel | null {
  const t = Number(shiptype); if (shiptype == null || !Number.isFinite(t) || t <= 0) return null;
  const L = plausible(lengthM, 4, 460), n = String(name ?? "").trim().toUpperCase();
  if (t >= 70 && t <= 79) {
    if (CONTAINER_LINE.test(n)) return L != null && L < 230 ? M.containerS : M.containerL;
    if (CAR_CARRIER.test(n) && L != null && L >= 95 && L <= 240) return M.carCarrier;
    return L != null && L < 125 ? M.coaster : L != null && L >= 205 ? M.bulk : M.bulkGeared;
  }
  if (t >= 80 && t <= 89) {
    if (L != null && L >= 210) { if (MOSS.test(n)) return M.lngMoss; if (LNG_NAME.test(n)) return M.lng; }
    if (GAS_NAME.test(n) && !LNG_NAME.test(n)) return M.lpg;
    return L != null && L < 165 ? M.tankerSmall : M.tanker;
  }
  if (t >= 60 && t <= 69) return L == null || L < 70 ? M.ferry : L >= 180 && !(L < 245 && FERRY_LINE.test(n)) ? M.cruise : M.ropax;
  if (t >= 40 && t <= 49) return M.hsc;
  if (t === 30) return L != null && L < 18 ? M.fishingSmall : M.trawler;
  if (t === 31 || t === 32 || t === 52) return L != null && L >= 40 ? M.tugOcean : M.tug;
  if (t === 35) return L != null && L < 90 ? M.navySmall : M.navy;
  if (t === 36) return M.sail;
  if (t === 37) return L == null || (L >= 18 && L < 42) ? M.yacht : L < 18 ? M.motorBoat : M.superyacht;
  if (t === 51 || t === 55) return L != null && L >= 32 ? M.patrol : M.pilot;
  if (t === 50 || t === 58) return M.pilot;
  if (t === 33) return M.dredger;
  if (t === 53) return L != null && L < 30 ? M.pilot : M.offshore;
  if (t === 34 || t === 54) return M.offshore;
  return null;
}

/** Stretch to the broadcast size; unknown or impossible sizes keep the
 *  model's own. Beam follows length when only length is known. */
export function shipScale(m: ShipModel, lengthM?: number | null, beamM?: number | null): { sx: number; sy: number; known: boolean } {
  const L = plausible(lengthM, 4, 460), B = plausible(beamM, 1.5, 75);
  if (L == null) return { sx: 1, sy: 1, known: false };
  const sy = L / m.lengthM, ok = B != null && L / B > 2.2 && L / B < 14;
  return { sx: ok ? (B as number) / m.beamM : sy, sy, known: true };
}

/** One card line saying what the 3D shape is. */
export function shipModelLabel(shiptype: number | null | undefined, name?: string | null, lengthM?: number | null, beamM?: number | null): string {
  const m = shipModelFor(shiptype, name, lengthM);
  if (!m) return "Plain symbol: this ship does not say what type it is";
  const s = shipScale(m, lengthM, beamM);
  return `General ${m.of} shape${m.as ? ` (drawn as ${m.as})` : ""}${s.known ? `, sized to this ship's broadcast ${fmtMeters(lengthM)}` : ", typical size"}; not this ship's own design`;
}
