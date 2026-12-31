// galaxy/starCards: what the page's card says about a star or a place in the galaxy. Pure.
import type { SpaceCard } from "../celestial/spaceCards";
import { fmtCelsius, fmtKm } from "../units";
import { LY_M, PC_M, SUN_RADIUS_M } from "./types";
import { kelvinFromBv } from "./starList";

export interface StarFacts { name: string; hip: number; bayer: string; pc: number; mag: number; abs: number; bv: number; flags: number }

const LY_PC = PC_M / LY_M;
/** light years in words: finer the nearer. */
export function lightYears(ly: number): string {
  const n = ly < 20 ? Math.round(ly * 10) / 10 : ly < 1_000 ? Math.round(ly) : Number(ly.toPrecision(ly < 100_000 ? 3 : 2));
  return `${n.toLocaleString("en-US")} light year${n === 1 ? "" : "s"}`;
}
/** Light given off beside the Sun's, in the part of it we see. */
export const sunsOfLight = (abs: number): number => 10 ** (-0.4 * (abs - 4.83));
/** The share of a star's light that is visible, by temperature (a fit to the usual bolometric corrections): hot stars
 *  shine mostly in ultraviolet and cool ones in infrared. */
const bolometric = (k: number): number => { const t = Math.log10(k) - 3.79; return -0.05 - 8.3 * t * t - (t > 0 ? 2.2 * t : 0); };
/** Worked out from its light and colour, so a rough figure. */
export function starRadiusM(abs: number, bv: number): number {
  const k = kelvinFromBv(bv), l = 10 ** (-0.4 * (abs + bolometric(k) - 4.74));
  return SUN_RADIUS_M * Math.sqrt(l) * (5772 / k) ** 2;
}
const CON: Record<string, string> = { And: "Andromeda", Ant: "Antlia", Aps: "Apus", Aqr: "Aquarius", Aql: "Aquila", Ara: "Ara", Ari: "Aries", Aur: "Auriga", Boo: "Boötes", Cae: "Caelum", Cam: "Camelopardalis", Cnc: "Cancer", CVn: "Canes Venatici", CMa: "Canis Major", CMi: "Canis Minor", Cap: "Capricornus", Car: "Carina", Cas: "Cassiopeia", Cen: "Centaurus", Cep: "Cepheus", Cet: "Cetus", Cha: "Chamaeleon", Cir: "Circinus", Col: "Columba", Com: "Coma Berenices", CrA: "Corona Australis", CrB: "Corona Borealis", Crv: "Corvus", Crt: "Crater", Cru: "Crux", Cyg: "Cygnus", Del: "Delphinus", Dor: "Dorado", Dra: "Draco", Equ: "Equuleus", Eri: "Eridanus", For: "Fornax", Gem: "Gemini", Gru: "Grus", Her: "Hercules", Hor: "Horologium", Hya: "Hydra", Hyi: "Hydrus", Ind: "Indus", Lac: "Lacerta", Leo: "Leo", LMi: "Leo Minor", Lep: "Lepus", Lib: "Libra", Lup: "Lupus", Lyn: "Lynx", Lyr: "Lyra", Men: "Mensa", Mic: "Microscopium", Mon: "Monoceros", Mus: "Musca", Nor: "Norma", Oct: "Octans", Oph: "Ophiuchus", Ori: "Orion", Pav: "Pavo", Peg: "Pegasus", Per: "Perseus", Phe: "Phoenix", Pic: "Pictor", Psc: "Pisces", PsA: "Piscis Austrinus", Pup: "Puppis", Pyx: "Pyxis", Ret: "Reticulum", Sge: "Sagitta", Sgr: "Sagittarius", Sco: "Scorpius", Scl: "Sculptor", Sct: "Scutum", Ser: "Serpens", Sex: "Sextans", Tau: "Taurus", Tel: "Telescopium", Tri: "Triangulum", TrA: "Triangulum Australe", Tuc: "Tucana", UMa: "Ursa Major", UMi: "Ursa Minor", Vel: "Vela", Vir: "Virgo", Vol: "Volans", Vul: "Vulpecula" };
const about = (n: number): string => (n >= 100 ? Number(n.toPrecision(2)).toLocaleString("en-US") : n >= 10 ? String(Math.round(n)) : n >= 1 ? n.toFixed(1) : n >= 0.01 ? String(Number(n.toPrecision(1))) : "under 0.01");
const kind = (k: number, r: number): string => { const c = k > 10_000 ? "Blue" : k > 7_300 ? "White" : k > 6_000 ? "Yellow-white" : k > 5_200 ? "Yellow" : k > 3_800 ? "Orange" : "Red"; return `${c} ${r > 70 ? "supergiant" : r > 8 ? "giant" : r < 0.75 && k < 5_200 ? "dwarf star" : "star"}`; };

export function starCard(s: StarFacts, camDistM: number): SpaceCard {
  const ly = s.pc * LY_PC, k = kelvinFromBv(s.bv), r = starRadiusM(s.abs, s.bv) / SUN_RADIUS_M, unsure = (s.flags & 2) !== 0, rough = (s.flags & 1) !== 0;
  const con = CON[s.bayer.split(" ").pop() ?? ""], dist = unsure ? `Over ${lightYears(3_000)}` : `${rough ? "About " : ""}${lightYears(ly)}`, light = sunsOfLight(s.abs);
  const stats = [{ label: "From the Sun", value: dist }, { label: "Shines like", value: unsure ? "Not known" : `${about(light)} Suns` }, { label: "Surface", value: fmtCelsius(k - 273.15) }];
  return {
    title: s.name, subtitle: `${kind(k, unsure ? 1 : r)}${con ? ` in ${con}` : ""}`, stats, peek: `${dist} · ${kind(k, unsure ? 1 : r)}`,
    facts: [
      ...(unsure ? [] : [{ label: "Width", value: `About ${about(r)} times the Sun's` }, { label: "Its light left", value: `${Math.round(ly) < 2 ? "Over a year" : `${rough ? "About " : ""}${Number(ly.toPrecision(rough ? 2 : 3)).toLocaleString("en-US", { maximumFractionDigits: ly < 20 ? 1 : 0 })} years`} ago` }]),
      { label: "You are", value: camDistM < 0.05 * LY_M ? `${fmtKm(camDistM / 1000)} away` : `${lightYears(camDistM / LY_M)} away` },
    ],
    body: `${unsure ? "Its place in the sky is measured, its distance is not: it is too far for the satellite that measured the others, so how far out it stands here is a guess past 3,000 light years." : rough ? "Its place in the sky is exact. Its distance is measured but rough, and could be off by a third or more." : "Its place and distance are measured by satellite."} How hot and how wide it is are worked out from its color and brightness. Up close you see an artist's view: no telescope shows the face of a star like this one well.`,
    technical: [{ label: "Hipparcos number", value: `HIP ${s.hip}` }, ...(s.bayer ? [{ label: "Designation", value: s.bayer }] : []), { label: "Magnitude from Earth", value: s.mag.toFixed(2) }, { label: "Absolute magnitude", value: unsure ? "Not known" : s.abs.toFixed(2) }, { label: "Color index B-V", value: s.bv.toFixed(2) }, { label: "Parallax distance", value: unsure ? "Not significant" : `${s.pc.toFixed(s.pc < 100 ? 2 : 0)} parsecs` }],
    sourceUrl: "https://www.cosmos.esa.int/web/hipparcos",
  };
}

export function centreCard(camDistM: number): SpaceCard {
  return {
    title: "The middle of the Milky Way", subtitle: "Where our galaxy turns", peek: "26,700 light years from us",
    stats: [{ label: "From the Sun", value: "26,700 light years" }, { label: "Our galaxy", value: "About 100,000 light years wide" }, { label: "One turn at the Sun", value: "About 230 million years" }],
    facts: [{ label: "You are", value: `${lightYears(camDistM / LY_M)} away` }, { label: "Stars in all", value: "100 to 400 billion" }],
    body: "How far it is was measured by following stars round the black hole at its heart. The arms near us are drawn where young stars have been measured, the long bar and the nearest dark clouds too. Nobody has seen our galaxy from outside: its far side, and every wisp of gas, are an artist's view.",
    technical: [{ label: "Distance", value: "8,178 parsecs, give or take 35 (GRAVITY 2019)" }, { label: "Arms", value: "Reid et al. 2019, radio parallaxes of about 200 star-forming regions" }, { label: "Bar", value: "28 degrees off our line of sight, about 5,000 parsecs long each way" }, { label: "Dark clouds near the Sun", value: "Zucker et al. 2019 and 2020" }],
    sourceUrl: "https://www.aanda.org/articles/aa/full_html/2019/05/aa35656-19/aa35656-19.html",
  };
}

export function galaxyCard(camDistM: number): SpaceCard {
  const c = centreCard(camDistM);
  return {
    ...c, title: "The Milky Way", subtitle: "Our galaxy, a barred spiral", peek: "About 100,000 light years wide",
    stats: [{ label: "Width", value: "About 100,000 light years" }, { label: "Stars", value: "100 to 400 billion" }, { label: "We are", value: "26,700 light years from the middle" }],
    facts: [{ label: "The middle is", value: `${lightYears(camDistM / LY_M)} away` }, { label: "One turn at the Sun", value: "About 230 million years" }],
  };
}
