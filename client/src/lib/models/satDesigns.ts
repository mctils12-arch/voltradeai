// SATELLITE -> MODEL, from the public catalogue: name first (it carries the
// design for most of what flies), then object type and radar size.
//   exact   a model of that satellite or of the design it was built to
//   family  a sister design, said to be one
//   class   a general shape for "small satellite", "rocket stage"...
// Debris keeps the old fragment marker: nobody knows its shape.

import type { ObjectType, RcsSize } from "../orbital/tle.js";
import { fmtMeters } from "../units.js";

export type SatTier = "exact" | "family" | "class";
export interface SatDesign { model: string; tier: SatTier; /** what the model is of */ of: string; /** where the shape comes from */ source: string }

const NASA = "NASA model, public domain", OWN = "built from published sizes and the maker's pictures";
const d = (model: string, of: string, tier: SatTier = "exact", source = model.startsWith("nasa_") ? NASA : OWN): SatDesign => ({ model, of, tier, source });

const starlink = (n: number, name: string): SatDesign => {
  if (/DTC/.test(name) || (n >= 11000 && n < 12000)) return d("sat_starlink_d2c", "Starlink v2 Mini, direct to cell");
  if (n >= 30000) return d("sat_starlink_v2", "Starlink v2 Mini");
  if (n >= 1000 && n < 7000) return d("sat_starlink_v1", "Starlink v1.0 / v1.5");
  return d("sat_starlink_v2", "Starlink v2 Mini", "family");
};
const num = (m: RegExpMatchArray): number => Number(m[1]);

/** [pattern on the upper-cased catalogue name, design]. First match wins. */
const PAYLOADS: [RegExp, SatDesign | ((m: RegExpMatchArray, name: string) => SatDesign | null)][] = [
  [/^ISS \(|^ISS$|^ZARYA$/, d("nasa_iss", "International Space Station")],
  [/^STARLINK-(\d+)/, (m, n) => starlink(num(m), n)],
  [/^ONEWEB-/, d("sat_oneweb", "OneWeb satellite")],
  [/^IRIDIUM (1\d\d)\b/, d("sat_iridium_next", "Iridium NEXT")],
  [/^GLOBALSTAR M(\d+)/, (m) => (num(m) >= 73 ? d("sat_globalstar2", "second-generation Globalstar") : null)],
  [/^GPS BIII|^NAVSTAR (?:7[7-9]|8\d)\b/, d("sat_gps_iii", "GPS III")],
  [/^GPS BIIF|^NAVSTAR (?:6[5-9]|7[0-6])\b/, d("sat_gps_iif", "GPS Block IIF")],
  [/^GPS BIIR|^NAVSTAR (?:4[3-9]|5\d|6[0-4])\b/, d("sat_gps_iir", "GPS Block IIR")],
  [/^GSAT0[12]\d\d|^GALILEO/, d("sat_galileo", "Galileo")],
  [/^COSMOS \d+ \(7\d\d\)|GLONASS-M/, d("sat_glonass", "GLONASS-M")],
  [/^BEIDOU-3 M/, d("sat_beidou3", "BeiDou-3 medium-orbit satellite")],
  [/^(?:FLOCK|SUPERDOVE|DOVE)\b/, d("sat_superdove", "Planet Dove")],
  [/^LEMUR/, d("sat_lemur2", "Spire Lemur-2")],
  [/^SKYSAT/, d("sat_skysat", "Planet SkySat")],
  [/^SENTINEL-1/, d("sat_sentinel1", "Sentinel-1")],
  [/^SENTINEL-2/, d("sat_sentinel2", "Sentinel-2")],
  [/^SENTINEL-3/, d("sat_sentinel3", "Sentinel-3")],
  [/^SENTINEL-6/, d("nasa_sentinel6", "Sentinel-6")],
  [/^GOES (\d+)/, (m) => (num(m) >= 16 ? d("sat_goesr", "GOES-R series") : num(m) >= 8 && num(m) <= 12 ? d("nasa_goes", "GOES 8 to 12") : null)],
  [/^NOAA (\d+)/, (m) => (num(m) === 20 ? d("nasa_npp", "Suomi NPP", "family") : num(m) >= 15 && num(m) <= 19 ? d("nasa_poes", "NOAA polar weather satellite") : null)],
  [/^METOP/, d("sat_metop", "MetOp")],
  [/^SUOMI NPP/, d("nasa_npp", "Suomi NPP")],
  [/^(?:WORLDVIEW-[23]|WV03?)\b/, d("sat_worldview", "WorldView-2 / WorldView-3")],
  [/^ICEYE/, d("sat_iceye", "ICEYE")],
  [/^CAPELLA/, d("sat_capella", "Capella")],
  [/^CSS \(|^TIANHE|^WENTIAN|^MENGTIAN/, d("sat_tiangong", "Tiangong space station")],
  [/^(?:CREW DRAGON|DRAGON CREW|DRAGON (?:FREEDOM|ENDEAVOUR|RESILIENCE|ENDURANCE|GRACE))/, d("sat_dragon_crew", "Crew Dragon")],
  [/^DRAGON CRS/, (m, n) => (Number(/CRS-?(\d+)/.exec(n)?.[1] ?? 0) >= 21 ? d("sat_dragon_cargo", "Cargo Dragon") : null)],
  [/^SOYUZ-MS/, d("sat_soyuz", "Soyuz MS")],
  [/^PROGRESS-MS/, d("sat_progress", "Progress MS")],
  [/^SHENZHOU/, d("sat_shenzhou", "Shenzhou")],
  [/^TIANZHOU/, d("sat_tianzhou", "Tianzhou")],
  [/^CYGNUS/, d("sat_cygnus", "Cygnus")],
  [/^HST$|^HUBBLE/, d("nasa_hubble", "Hubble Space Telescope")],
  [/^AQUA$/, d("nasa_aqua", "Aqua")],
  [/^AURA$/, d("nasa_aura", "Aura")],
  [/^TERRA$/, d("nasa_terra", "Terra")],
  [/^CALIPSO/, d("nasa_calipso", "CALIPSO")],
  [/^CLOUDSAT/, d("nasa_cloudsat", "CloudSat")],
  [/^CYGFM|^CYGNSS/, d("nasa_cygnss", "CYGNSS")],
  [/^FGRST|^GLAST|^FERMI/, d("nasa_fermi", "Fermi Gamma-ray Space Telescope")],
  [/^GRACE[ -]?FO/, d("nasa_grace", "GRACE", "family")],
  [/^GRACE \d/, d("nasa_grace", "GRACE")],
  [/^HINODE/, d("nasa_hinode", "Hinode")],
  [/^ICESAT-2/, d("nasa_icesat2", "ICESat-2")],
  [/^JASON(?:-1)?$/, d("nasa_jason1", "Jason-1")],
  [/^JASON-[23]|^OSTM/, d("nasa_jason2", "Jason-2 / Jason-3")],
  [/^LANDSAT (\d)/, (m) => { const n = num(m); return n <= 3 ? d("nasa_landsat13", "Landsat 1 to 3") : n <= 5 ? d("nasa_landsat45", "Landsat 4 and 5") : n === 7 ? d("nasa_landsat7", "Landsat 7") : n >= 8 ? d("nasa_landsat8", "Landsat 8", n === 8 ? "exact" : "family") : null; }],
  [/^OCO 2|^OCO-2/, d("nasa_oco2", "OCO-2")],
  [/^SWIFT/, d("nasa_swift", "Swift")],
  [/^TOPEX/, d("nasa_topex", "TOPEX/Poseidon")],
  [/^THEMIS/, d("nasa_themis", "THEMIS")],
  [/^TDRS (\d+)/, (m) => (num(m) >= 8 && num(m) <= 13 ? d("nasa_tdrs2", "TDRS 8 to 13") : null)],
  [/^TESS$/, d("nasa_tess", "TESS")],
  [/^CXO$|^CHANDRA/, d("nasa_chandra", "Chandra X-ray Observatory")],
  [/^MMS \d/, d("nasa_mms", "MMS")],
  [/^GPM/, d("nasa_gpm", "GPM Core Observatory")],
  [/^COSMOS (1603|1656|1697|1714|1833|1844|1943|1980|2082|2219|2227|2237|2263|2278|2297|2322|2333|2360|2369|2406|2428)\b/, d("nasa_tselina2", "Tselina-2")],
  [/^AIM$/, d("nasa_aim", "AIM")],
  [/^QUIKSCAT/, d("nasa_quikscat", "QuikSCAT")],
  [/^RADARSAT-1|^RADARSAT$/, d("nasa_radarsat1", "RADARSAT-1")],
  [/^SDO$/, d("nasa_sdo", "Solar Dynamics Observatory")],
  [/^SORCE/, d("nasa_sorce", "SORCE")],
  [/^SAC-C/, d("nasa_sacc", "SAC-C")],
  [/^ORBVIEW[ -]2|^SEASTAR/, d("nasa_seastar", "SeaStar / OrbView-2")],
  [/^ACRIMSAT/, d("nasa_acrimsat", "ACRIMSAT")],
  [/^EO-1/, d("nasa_eo1", "EO-1")],
  [/^SWAS/, d("nasa_swas", "SWAS")],
  [/^IBEX/, d("nasa_ibex", "IBEX")],
  [/^ICON$/, d("nasa_icon", "ICON")],
  [/^(?:KUIPER|QIANFAN|HULIANWANG|GUOWANG|AMAZON LEO)/, d("sat_gen_flat", "flat-panel internet satellite", "class")],
];

const ROCKETS: [RegExp, SatDesign][] = [
  [/^FALCON 9/, d("sat_rb_falcon9", "Falcon 9 second stage")],
  [/^SL-8 /, d("sat_rb_sl8", "Kosmos-3M second stage")],
  [/^SL-16 /, d("sat_rb_sl16", "Zenit second stage")],
  [/CENTAUR/, d("sat_rb_centaur", "Centaur upper stage")],
  [/^ARIANE 5/, d("sat_rb_ariane5", "Ariane 5 upper stage")],
  [/^CZ-/, d("sat_rb_cz", "Long March upper stage", "class")],
  [/^DELTA [12] /, d("sat_rb_delta2", "Delta second stage")],
  [/^FREGAT/, d("sat_rb_fregat", "Fregat upper stage")],
  [/^BREEZE-M/, d("sat_rb_breezem", "Breeze-M upper stage")],
  [/AGENA/, d("nasa_agena", "Agena stage")],
];

/** The design to draw, or null = no spacecraft shape is honest (debris,
 *  unknown objects): the caller keeps its fragment marker. */
export function satDesignFor(o: { name?: string | null; objectType: ObjectType | null; rcsSize?: RcsSize | null; altKm?: number | null }): SatDesign | null {
  const n = String(o.name ?? "").trim().toUpperCase();
  if (o.objectType === "DEBRIS" || /\bDEB\b/.test(n)) return null;
  if (o.objectType === "ROCKET BODY") {
    for (const [re, x] of ROCKETS) if (re.test(n)) return x;
    return d("sat_gen_rocket", "spent rocket stage", "class");
  }
  if (o.objectType !== "PAYLOAD") return null;
  for (const [re, x] of PAYLOADS) {
    const m = n.match(re); if (!m) continue;
    const r = typeof x === "function" ? x(m, n) : x; if (r) return r;
  }
  if (o.altKm != null && o.altKm > 34000 && o.altKm < 37500 && o.rcsSize !== "SMALL") return d("sat_gen_geo", "communications satellite", "class");
  if (o.rcsSize === "SMALL") return d("sat_gen_cubesat", "small CubeSat", "class");
  if (o.rcsSize === "LARGE") return d("sat_gen_bus", "large satellite", "class");
  return d("sat_gen_smallsat", "small satellite", "class");
}

/** Every model id a catalogue name can lead to (test: each one exists). */
export const SAT_MODEL_IDS: string[] = Array.from(new Set([
  ...PAYLOADS.flatMap(([, x]) => (typeof x === "function" ? [] : [x.model])), ...ROCKETS.map(([, x]) => x.model),
  "sat_starlink_v1", "sat_starlink_v2", "sat_starlink_d2c", "sat_globalstar2", "sat_goesr", "nasa_goes", "nasa_npp", "nasa_poes", "sat_dragon_cargo", "nasa_landsat13", "nasa_landsat45", "nasa_landsat7", "nasa_landsat8", "nasa_tdrs2",
  "sat_gen_geo", "sat_gen_cubesat", "sat_gen_bus", "sat_gen_smallsat", "sat_gen_rocket",
]));

/** Longest side of each model as built, metres, solar wings out (test: the meshes agree). */
export const SAT_SIZE_M: Record<string, number> = { nasa_acrimsat: 1.8, nasa_agena: 7.9, nasa_aim: 2.5, nasa_aqua: 16.7, nasa_aura: 17, nasa_calipso: 9.7, nasa_chandra: 19.5, nasa_cloudsat: 5.1, nasa_cygnss: 1.6, nasa_eo1: 4, nasa_fermi: 15, nasa_goes: 27, nasa_gpm: 12.9, nasa_grace: 3.1, nasa_hinode: 10, nasa_hubble: 13.2, nasa_ibex: 0.9, nasa_icesat2: 9, nasa_icon: 3.8, nasa_iss: 109, nasa_jason1: 9.7, nasa_jason2: 9.7, nasa_landsat13: 4, nasa_landsat45: 7, nasa_landsat7: 9, nasa_landsat8: 10, nasa_mms: 3.5, nasa_npp: 9, nasa_oco2: 9.4, nasa_poes: 7.4, nasa_quikscat: 6, nasa_radarsat1: 15, nasa_sacc: 3, nasa_sdo: 6.2, nasa_seastar: 3.5, nasa_sentinel6: 5.8, nasa_sorce: 3.4, nasa_swas: 4.5, nasa_swift: 5.6, nasa_tdrs2: 21, nasa_terra: 12, nasa_tess: 3.9, nasa_themis: 4, nasa_topex: 11.5, nasa_tselina2: 12, sat_beidou3: 16.6, sat_capella: 3.8, sat_cygnus: 11.5, sat_dragon_cargo: 7.1, sat_dragon_crew: 7.1, sat_galileo: 14.4, sat_gen_bus: 15.9, sat_gen_cubesat: 0.5, sat_gen_flat: 15.6, sat_gen_geo: 31.7, sat_gen_rocket: 9.3, sat_gen_smallsat: 5.4, sat_globalstar2: 10.4, sat_glonass: 6.9, sat_goesr: 10.9, sat_gps_iif: 16.7, sat_gps_iii: 14.1, sat_gps_iir: 11.3, sat_iceye: 3.2, sat_iridium_next: 9.4, sat_lemur2: 0.7, sat_metop: 13, sat_oneweb: 4.9, sat_progress: 10.4, sat_rb_ariane5: 6.3, sat_rb_breezem: 4, sat_rb_centaur: 12.7, sat_rb_cz: 9.5, sat_rb_delta2: 7.8, sat_rb_falcon9: 13.3, sat_rb_fregat: 3.3, sat_rb_sl16: 11.3, sat_rb_sl8: 7, sat_sentinel1: 20, sat_sentinel2: 8.4, sat_sentinel3: 8.2, sat_shenzhou: 16.7, sat_skysat: 1.6, sat_soyuz: 10.4, sat_starlink_d2c: 27.9, sat_starlink_v1: 9.7, sat_starlink_v2: 27.9, sat_superdove: 0.6, sat_tiangong: 52.1, sat_tianzhou: 14.7, sat_worldview: 7, nasa_juno: 18.54, nasa_jwst: 22.73, nasa_lro: 5.5, nasa_maven: 13.13, nasa_mro: 13.6, nasa_parker: 6.8, nasa_soho: 9.5, nasa_voyager: 16.28, sat_marsexpress: 40, sat_newhorizons: 3.39, sat_tracegasorbiter: 17.44 };
/** long thin booms are left off or cut short in these models, so their size is not the craft's */
const BOOMS_CUT = new Set(["nasa_themis", "nasa_mms"]);

/** Models whose light version lost the craft itself (thin trusses, meshes and booms go first when triangles are cut):
 *  these are drawn whole at any size. One of each flies, so it costs nothing that shows. */
export const DRAW_WHOLE = new Set(["nasa_iss", "nasa_hinode", "nasa_aqua", "nasa_goes", "nasa_gpm", "nasa_tdrs2", "nasa_mms", "nasa_calipso"]);

/** Pure: how much larger or smaller than a 12 m craft one of this size is drawn from afar. At true scale nothing in
 *  orbit covers a pixel, so sizes are squeezed together, but the order holds: the station is the largest, a CubeSat small. */
export const satSizeShare = (model: string): number => { const m = SAT_SIZE_M[model]; return m ? Math.min(1.7, Math.max(0.65, (m / 12) ** 0.3)) : 1; };

/** The real size for the card, or null where the shape is a general one and nobody told us this craft's size. */
export function satSizeText(x: SatDesign): string | null {
  const m = SAT_SIZE_M[x.model]; if (!m || x.tier === "class" || BOOMS_CUT.has(x.model)) return null;
  return `${fmtMeters(m, m < 10 ? 1 : 0)} at its longest${x.tier === "family" ? ", for the sister design" : ""}`;
}

/** One card line saying what the 3D shape is and where it comes from. */
export function satDesignLabel(x: SatDesign, name?: string | null): string {
  if (x.model === "nasa_iss" && name && /^ISS \((?!ZARYA)/i.test(name.trim())) return `Model of the whole ${x.of} (${x.source}); this entry is one of its modules`;
  if (x.tier === "exact") return `Model of the ${x.of} design (${x.source}); not a photo of this unit`;
  if (x.tier === "family") return `Shown as ${x.of}, a sister design (${x.source}); not this satellite's exact shape`;
  return `General ${x.of} shape; this satellite's own design is not modelled`;
}
