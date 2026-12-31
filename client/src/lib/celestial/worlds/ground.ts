// The solid worlds: Mercury, the big moons, the dwarf planets. Each is its maps, a few numbers for how its ground takes the
// light, and where its picture came from. The maps are baked by scripts/worlds_bake.py from the published mosaics.
//
// What nobody has seen yet is said in the credits: ground filled in where no spacecraft looked, bodies known only as a dot.
import { ROCK_GLSL, type World } from "./world.ts";

interface Look {
  /** how strong the measured heights bend the light. */
  high?: number;
  /** made-up craters: tiles a radius to start at (1.5 = all of them, 40 = only finer than the map), and how deep. */
  from?: number; depth?: number;
  /** brighter or darker than the map. */
  gain?: number;
  /** more GLSL inside surface(), after the map is read into `c`. */
  more?: string;
  /** replaces surface() altogether. */
  glsl?: string;
}
const FINE = "craters finer than the map are drawn";
type Body = Omit<World, "glsl" | "credits" | "lowest"> & { lowest?: number; look?: Look; credit: string; short: string };

export function ground(b: Body): World {
  const { look = {}, credit, short, ...rest } = b, f = (v: number): string => v.toFixed(4);
  return {
    lowest: 0.05, pits: true, ...rest,
    glsl: `${ROCK_GLSL}\n${look.glsl ?? `void surface(inout Spot s){ vec3 c=mapAt(s.lon,s.lat,s.foot,s.mu)*${f(look.gain ?? 1)}; ${look.more ?? ""} rock(s,c,${f(look.high ?? 0)},${f(look.from ?? 40)},${f(look.depth ?? 0.5)}); }`}`,
    credits: [{ text: credit, short }],
  };
}
const maps = (id: string, large = true): World["map"] => ({ small: `${id}_s.webp`, ...(large ? { large: `${id}_l.webp` } : {}) });
const USGS = "NASA, USGS";

// ── by the Sun ──
export const MERCURY = ground({
  id: "mercury", map: maps("mercury"), high: { file: "mercury_h.webp", m: 5545 }, look: { high: 1.5, gain: 1.25, depth: 0.45 },
  credit: `Mercury: NASA's MESSENGER, 2011 to 2015, mapped by USGS (public domain); ${FINE}`, short: USGS,
});

// ── Jupiter's four ──
export const IO = ground({
  id: "io", map: maps("io"), look: { gain: 1.15, from: 46, depth: 0.16 },
  credit: "Io: NASA's Voyager and Galileo, mapped by USGS (public domain); its poles were barely seen and are filled in", short: USGS,
});
export const EUROPA = ground({
  id: "europa", map: maps("europa"), look: { gain: 1.1, from: 60, depth: 0.12 },
  credit: "Europa: NASA's Voyager and Galileo, mapped by USGS (public domain) in grey; its brown is laid over it after Galileo's color pictures", short: USGS,
});
export const GANYMEDE = ground({
  id: "ganymede", map: maps("ganymede"), look: { gain: 1.3, from: 44, depth: 0.35 },
  credit: `Ganymede: NASA's Voyager and Galileo, mapped by USGS (public domain); ${FINE}`, short: USGS,
});
export const CALLISTO = ground({
  id: "callisto", map: maps("callisto"), look: { gain: 1.5, from: 36, depth: 0.5 },
  credit: `Callisto: NASA's Voyager and Galileo, mapped by USGS (public domain); ${FINE}`, short: USGS,
});

// ── Saturn's ──
const cassini = (name: string, more = FINE): string => `${name}: NASA's Cassini, mapped by DLR and USGS (public domain); ${more}`;
export const MIMAS = ground({ id: "mimas", map: maps("mimas"), axes: [1.0484, 0.9924, 0.9617], look: { gain: 1.5 }, credit: cassini("Mimas"), short: "NASA, DLR" });
export const ENCELADUS = ground({
  id: "enceladus", map: maps("enceladus"), axes: [1.0178, 0.9972, 0.9849], high: { file: "enceladus_h.webp", m: 1000 }, look: { high: 0.7, gain: 1.35, from: 50, depth: 0.15 },
  air: { color: [0.8, 0.9, 1], h: 0.012, bright: 0.12 }, credit: cassini("Enceladus"), short: "NASA, USGS",
});
export const TETHYS = ground({ id: "tethys", map: maps("tethys"), axes: [1.0139, 0.9949, 0.9911], look: { gain: 1.6 }, credit: cassini("Tethys"), short: "NASA, DLR" });
export const DIONE = ground({ id: "dione", map: maps("dione"), look: { gain: 1.5 }, credit: cassini("Dione"), short: "NASA, DLR" });
export const RHEA = ground({ id: "rhea", map: maps("rhea"), look: { gain: 1.5 }, credit: cassini("Rhea"), short: "NASA, DLR" });
export const IAPETUS = ground({ id: "iapetus", map: maps("iapetus"), flat: 0.045, look: { gain: 1.25 }, credit: cassini("Iapetus"), short: "NASA, DLR" });
/** Titan: orange smog from afar, which clears as you come down to the ground Cassini saw through it in the infrared. */
export const TITAN = ground({
  id: "titan", map: maps("titan"), lowest: 0.06, pits: false,
  air: { color: [0.94, 0.62, 0.30], h: 0.022, bright: 0.8 },
  look: { glsl: `void surface(inout Spot s){
    vec3 g=mapAt(s.lon,s.lat,s.foot,s.mu);
    float n=noiseAt(vec2(s.lon*2.2,s.lat*5.),s.foot*5.).r-.5;
    vec3 smog=vec3(.80,.45,.145)*(1.+.10*sin(s.lat*2.+.6)+n*.05);           // the north a little darker, as Cassini saw it
    float clear=smoothstep(1.9,.75,uDist-1.)*s.mu;
    s.color=mix(smog,g*1.35*(1.+n*.12),.93*clear); s.limb=mix(.95,.75,clear);
  }` },
  credit: "Titan: its smog as the eye would see it. Close up it clears, to the ground NASA's Cassini saw through it in the infrared, mapped by USGS (public domain)", short: USGS,
});

// ── Uranus' ──
const voyager = (name: string): string => `${name}: NASA's Voyager 2 saw only its southern half, in 1986 (public domain). The rest is made up to match`;
const UR = { from: 1.6, depth: 0.5 };
export const MIRANDA = ground({ id: "miranda", map: maps("miranda"), axes: [1.0195, 0.9932, 0.9877], look: { ...UR, from: 6, gain: 1.3 }, credit: voyager("Miranda"), short: "NASA" });
export const ARIEL = ground({ id: "ariel", map: maps("ariel"), look: { ...UR, from: 6, gain: 1.45 }, credit: voyager("Ariel"), short: "NASA" });
export const UMBRIEL = ground({ id: "umbriel", map: maps("umbriel"), look: { ...UR, from: 4, gain: 0.8 }, credit: voyager("Umbriel"), short: "NASA" });
export const TITANIA = ground({ id: "titania", map: maps("titania"), look: { ...UR, from: 6, gain: 1.2 }, credit: voyager("Titania"), short: "NASA" });
export const OBERON = ground({ id: "oberon", map: maps("oberon"), look: { ...UR, from: 5, gain: 1.1 }, credit: voyager("Oberon"), short: "NASA" });

// ── Neptune's, Mars' ──
export const TRITON = ground({
  id: "triton", map: maps("triton"), look: { gain: 1.3, from: 40, depth: 0.18 }, air: { color: [0.62, 0.78, 1], h: 0.008, bright: 0.2 },
  credit: "Triton: NASA's Voyager 2, 1989, mapped by USGS (public domain). Voyager saw a little over a third of it well; the rest is filled in", short: USGS,
});
export const PHOBOS = ground({ id: "phobos", map: maps("phobos"), axes: [1.1705, 1.0289, 0.8240], lowest: 0.12, look: { gain: 1.0, from: 14, depth: 0.45 }, credit: `Phobos: NASA's Viking, mapped by DLR (public domain), on an egg of its measured size; ${FINE}`, short: "NASA, DLR" });
export const DEIMOS = ground({ id: "deimos", map: maps("deimos"), axes: [1.2968, 0.9839, 0.8226], lowest: 0.12, look: { gain: 1.0, from: 8, depth: 0.22 }, credit: "Deimos: NASA's Viking (public domain), on an egg of its measured size; parts never seen are filled in", short: "NASA" });

// ── the dwarf planets ──
export const CERES = ground({ id: "ceres", map: maps("ceres"), flat: 0.0748, high: { file: "ceres_h.webp", m: 5648 }, look: { high: 0.7, gain: 0.95 }, credit: `Ceres: NASA's Dawn, 2015, mapped by DLR and USGS (public domain); ${FINE}`, short: "NASA, DLR" });
export const VESTA = ground({ id: "vesta", map: maps("vesta"), axes: [1.1051, 1.0707, 0.8757], high: { file: "vesta_h.webp", m: 13662 }, look: { high: 0.5, gain: 1.2 }, credit: `Vesta: NASA's Dawn, 2011, mapped by DLR (public domain); ${FINE}`, short: "NASA, DLR" });
export const PLUTO = ground({
  id: "pluto", map: maps("pluto"), high: { file: "pluto_h.webp", m: 2892 }, look: { high: 1.1, gain: 1.15, from: 40, depth: 0.22 }, air: { color: [0.45, 0.66, 1], h: 0.022, bright: 0.38 },
  credit: "Pluto: NASA's New Horizons, July 2015, mapped by USGS (public domain) and tinted after its color camera. The south was in the dark and is made up", short: USGS,
});
export const CHARON = ground({
  id: "charon", map: maps("charon"), high: { file: "charon_h.webp", m: 7293 }, look: { high: 0.9, gain: 1.15, from: 7, depth: 0.32 },
  credit: "Charon: NASA's New Horizons, July 2015, mapped by USGS (public domain). The south was in the dark and is made up", short: USGS,
});
const dot = (name: string, known: string): string => `${name}: no spacecraft has been there, so its ground is made up. What is known: ${known}`;
export const ERIS = ground({ id: "eris", map: maps("eris", false), look: { gain: 1.25, from: 1.4, depth: 0.4 }, credit: dot("Eris", "its size, its place, and a surface of fresh white methane frost"), short: "Eris: artist's view" });
export const HAUMEA = ground({
  id: "haumea", map: maps("haumea", false), axes: [1.4885, 1.0923, 0.6577], look: { gain: 1.2, from: 1.4, depth: 0.35 },
  rings: { strip: "haumea_rings.webp", inner: 2210 / 780, outer: 2365 / 780 }, view: { offPlaneDeg: 20, reach: 1.5 },
  credit: dot("Haumea", "its stretched shape, its four-hour day, its clean ice with one reddish spot, and a thin ring (seen in 2017; drawn brighter than real)"), short: "Haumea: artist's view",
});
export const MAKEMAKE = ground({ id: "makemake", map: maps("makemake", false), look: { gain: 1.15, from: 1.4, depth: 0.32 }, credit: dot("Makemake", "its size, its day, and a bright reddish surface of methane ice"), short: "Makemake: artist's view" });
export const GONGGONG = ground({ id: "gonggong", map: maps("gonggong", false), look: { from: 1.4, depth: 0.5 }, credit: dot("Gonggong", "its size, its place, and that it is one of the reddest"), short: "Gonggong: artist's view" });
export const QUAOAR = ground({
  id: "quaoar", map: maps("quaoar", false), look: { from: 1.4, depth: 0.5 },
  rings: { strip: "quaoar_rings.webp", inner: 2450 / 545, outer: 4130 / 545 }, view: { offPlaneDeg: 20, reach: 2.2 },
  credit: dot("Quaoar", "its size, water ice on it, and two thin rings (found in 2023; drawn brighter than real)"), short: "Quaoar: artist's view",
});
export const ORCUS = ground({ id: "orcus", map: maps("orcus", false), look: { from: 1.4, depth: 0.5 }, credit: dot("Orcus", "its size, its place, and grey water ice"), short: "Orcus: artist's view" });
export const SEDNA = ground({ id: "sedna", map: maps("sedna", false), look: { from: 1.4, depth: 0.42 }, credit: dot("Sedna", "its size, its 12,700-year orbit, and that it is nearly as red as Mars"), short: "Sedna: artist's view" });
