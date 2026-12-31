// systems/looks: what a planet nobody has photographed is drawn as. An artist's view, led by what is known: how big it is
// (rock, or a deep envelope of gas), how warm (melted, bare, watery, frozen), and for the ones worth it a line in
// systems_notes.json that names the family outright. The same planet always looks the same.
import { chance } from "./orbits";
import type { PlanetFacts } from "./catalog";

export type Rgb = readonly [number, number, number];
/** which GLSL surface draws it (systemGl.ts). */
export type Surface = "solid" | "gas";
export interface Look {
  surface: Surface;
  family: string;
  /** what the card calls it. */
  words: string;
  /** low ground, high ground, a third tone, and the air at its edge. Linear light. */
  a: Rgb; b: Rgb; c: Rgb; air: Rgb;
  /** how thick the air is: 0 none, 1 a clear blue-sky rim, 2 deep haze. */
  haze: number;
  craters: number; cracks: number; glow: number; sea: number; ice: number; clouds: number; relief: number;
  /** gas: how sharp the bands are, how many, how stormy. */
  bands: number; bandN: number; storm: number;
  seed: number;
}

const hex = (h: string): Rgb => [0, 2, 4].map((i) => (parseInt(h.slice(i, i + 2), 16) / 255) ** 2.2) as unknown as Rgb;
const base: Omit<Look, "surface" | "family" | "words" | "a" | "b" | "c" | "air" | "seed"> = {
  haze: 0, craters: 0, cracks: 0, glow: 0, sea: 0, ice: 0, clouds: 0, relief: 1, bands: 0, bandN: 0, storm: 0,
};
type Kind = Partial<Look> & Pick<Look, "surface" | "words" | "a" | "b" | "c" | "air">;

const KINDS: Record<string, Kind> = {
  char: { surface: "solid", words: "Bare dark rock", a: hex("2a2523"), b: hex("5d534d"), c: hex("8b7a6c"), air: [0, 0, 0], craters: 0.85, cracks: 0.25, relief: 1.2 },
  rock: { surface: "solid", words: "Bare rock", a: hex("6d6258"), b: hex("a99a89"), c: hex("d0c2b0"), air: [0, 0, 0], craters: 1, relief: 1.1 },
  lava: { surface: "solid", words: "Molten rock", a: hex("15100e"), b: hex("3a2b25"), c: hex("5a4034"), air: hex("ff7a3a"), haze: 0.25, craters: 0.15, cracks: 1, glow: 1, relief: 1 },
  dry: { surface: "solid", words: "Dry rocky world", a: hex("6b4a38"), b: hex("b28e70"), c: hex("ddc8ad"), air: hex("d9bfa2"), haze: 0.55, craters: 0.35, clouds: 0.12, relief: 1.1 },
  sea: { surface: "solid", words: "Rocky world with seas", a: hex("0c2c4a"), b: hex("8a6f4e"), c: hex("b9a583"), air: hex("7fb4ff"), haze: 0.9, sea: 0.55, ice: 0.35, clouds: 0.62, relief: 1 },
  eye: { surface: "solid", words: "Frozen world with an open sea", a: hex("0a2f4d"), b: hex("6f6a60"), c: hex("d9e6ee"), air: hex("86b8ff"), haze: 0.9, sea: 0.9, ice: 1, clouds: 0.5, cracks: 0.3, relief: 0.7 },
  ice: { surface: "solid", words: "Frozen rocky world", a: hex("86a3b8"), b: hex("e2ecf2"), c: hex("9a8274"), air: hex("a9c8e8"), haze: 0.35, craters: 0.3, cracks: 0.7, relief: 0.8 },
  haze: { surface: "gas", words: "Small world under deep haze", a: hex("c9b48e"), b: hex("e9dcc0"), c: hex("a98f6b"), air: hex("ffe0b0"), haze: 1.8, bands: 0.18, bandN: 5, storm: 0.1 },
  neptune: { surface: "gas", words: "Neptune-like world", a: hex("2d63b8"), b: hex("6fa4e4"), c: hex("dcebfa"), air: hex("8fc0ff"), haze: 1.4, bands: 0.35, bandN: 7, storm: 0.3 },
  jupiter: { surface: "gas", words: "Gas giant", a: hex("a8784f"), b: hex("ecdcc2"), c: hex("c9a176"), air: hex("d8c4a0"), haze: 0.7, bands: 1, bandN: 13, storm: 1 },
  water: { surface: "gas", words: "Gas giant with white water clouds", a: hex("b9c4cf"), b: hex("f3f5f6"), c: hex("8fa3b8"), air: hex("bcd6f2"), haze: 0.9, bands: 0.7, bandN: 11, storm: 0.8 },
  blue: { surface: "gas", words: "Cloudless gas giant", a: hex("1c3f86"), b: hex("4c7cc4"), c: hex("7fa6dc"), air: hex("7fb0ff"), haze: 1.2, bands: 0.45, bandN: 9, storm: 0.4 },
  hot: { surface: "gas", words: "Hot gas giant", a: hex("24202a"), b: hex("5b4a55"), c: hex("8c6a5e"), air: hex("a98cff"), haze: 0.8, bands: 0.7, bandN: 7, storm: 0.7, glow: 0.55 },
  furnace: { surface: "gas", words: "Glowing gas giant", a: hex("5a2a1c"), b: hex("b3623a"), c: hex("ffb27a"), air: hex("ff9c6a"), haze: 0.9, bands: 0.6, bandN: 6, storm: 0.8, glow: 1 },
};
export const FAMILIES = Object.keys(KINDS);

/** Above about 1.7 Earths across, nearly every measured planet is too light to be bare rock. */
export function familyOf(p: Pick<PlanetFacts, "r" | "m" | "T" | "look" | "x">): string {
  if (p.look && KINDS[p.look]) return p.look;
  const t = p.T ?? 300, measured = !/[rm]/.test(p.x), density = p.m ? (p.m / p.r ** 3) * 5.51 : 5;
  const rocky = p.r < 1.7 || (measured && p.r < 2.3 && density > 5);
  if (rocky) return t > 1100 ? "lava" : t > 480 ? "char" : t > 320 ? "rock" : t > 262 ? (chance(`${p.r}${t}`) < 0.5 ? "sea" : "dry") : t > 225 ? "eye" : "ice";
  if (p.r < 6) return t > 330 ? "haze" : "neptune";
  return t > 1500 ? "furnace" : t > 850 ? "hot" : t > 320 ? "blue" : t > 160 ? "water" : "jupiter";
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
/** a colour turned a little round the wheel (radians) and made lighter or darker. */
function shift(c: Rgb, turn: number, light: number): Rgb {
  const k = 1 / 3, s = Math.sin(turn) * Math.sqrt(k), co = Math.cos(turn), g = (1 - co) * k;
  const m = (x: number, y: number, z: number): number => Math.max(0, (x * (co + g) + y * (g - s) + z * (g + s)) * light);
  return [m(c[0], c[1], c[2]), m(c[1], c[2], c[0]), m(c[2], c[0], c[1])];
}

export function lookOf(id: string, p: PlanetFacts): Look {
  const family = familyOf(p), k = KINDS[family], r = (n: number): number => chance(id, n);
  const turn = (r(11) - 0.5) * (k.surface === "gas" ? 0.6 : 0.3), light = 0.85 + 0.3 * r(12);
  const l: Look = { ...base, ...k, family, seed: r(13) * 50, a: shift(k.a, turn, light), b: shift(k.b, turn, light), c: shift(k.c, turn * 0.5, 1) };
  // frozen worlds run from blue-white to the pink-brown of old, sunburnt ice; colder ones are browner
  if (family === "ice") { const old = Math.min(1, Math.max(0, (205 - (p.T ?? 200)) / 60)); l.b = mix(l.b, hex("d8c3b4"), old * 0.6); l.a = mix(l.a, hex("80604f"), old * 0.5); l.haze = 0.5 * (1 - old) + 0.12; }
  if (k.surface === "gas") { l.bandN *= 0.8 + 0.5 * r(14); l.storm *= 0.5 + r(15); }
  else { l.craters *= 0.7 + 0.5 * r(14); l.relief *= 0.8 + 0.4 * r(15); }
  return l;
}

/** The colour of a glowing body at a temperature, linear light, brightest channel 1. */
export function glowRgb(tempK: number): Rgb {
  const t = Math.min(40000, Math.max(800, tempK)) / 100;
  const s = [
    t <= 66 ? 255 : 329.7 * (t - 60) ** -0.1332,
    t <= 66 ? 99.47 * Math.log(t) - 161.12 : 288.12 * (t - 60) ** -0.0755,
    t >= 66 ? 255 : t <= 19 ? 0 : 138.52 * Math.log(t - 10) - 305.04,
  ].map((v) => (Math.min(255, Math.max(0, v)) / 255) ** 2.2);
  const m = Math.max(...s);
  return [s[0] / m, s[1] / m, s[2] / m];
}
/** Light from a star as eyes that got used to it see it: its own colour, a little over half way back to white, at the same strength. */
export function lightRgb(tempK: number): Rgb {
  const c = mix(glowRgb(tempK), [1, 1, 1], 0.55), l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  return [c[0] / l, c[1] / l, c[2] / l];
}
