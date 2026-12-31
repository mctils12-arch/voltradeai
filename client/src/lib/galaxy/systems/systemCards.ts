// systems/systemCards: what the space view's card says about another star and its planets. Every figure is the
// catalogue's, or worked out from it and said to be; what nobody has measured is said to be unknown.
import type { SpaceCard } from "../../celestial/spaceCards";
import type { CardRow } from "../../liveCard";
import { fmtCelsius, fmtKm } from "../../units";
import { AU_M, EARTH_RADIUS_M, SUN_RADIUS_M } from "../types";
import { keepsOneSide, lightYears, temperateBand, type PlanetFacts, type SystemFacts, type SystemRow, type Systems } from "./catalog";
import { lookOf } from "./looks";

const n = (v: number, d = 1): string => v.toLocaleString("en-US", { maximumFractionDigits: v >= 100 ? 0 : v >= 10 ? Math.min(d, 1) : v >= 1 ? d : Math.max(d, 2) });
const temp = (k: number): string => fmtCelsius(k - 273.15, 0);
export const spanWords = (days: number): string => (days < 2 ? `${n(days * 24, 1)} hours` : days < 1000 ? `${n(days, days < 100 ? 1 : 0)} days` : `${n(days / 365.25, 1)} years`);
/** temperatures inside a note are written {490K}, so they follow the reader's own units. */
const words = (s: string): string => s.replace(/\{(\d+)K\}/g, (_, k: string) => temp(+k));
const HOW: Record<string, string> = { transit: "It crosses its star and dims it", RV: "Its pull makes the star wobble", imaging: "Seen directly", microlensing: "Its pull bent the light of a star behind it", timing: "It makes its star's signals come early and late", astrometry: "Its star moves on the sky" };
const dateWords = (iso: string): string => new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

/** Half of a class M star's name is no use to anyone: what it is, in words. */
export function starWords(t: number | undefined, kind?: string): string {
  if (kind === "pulsar") return "Pulsar, the spinning core of a dead star";
  if (kind === "white dwarf") return "White dwarf, the ember of a star like the Sun";
  const k = t ?? 5000;
  return k < 2400 ? "Brown dwarf or ultracool star" : k < 3900 ? "Red dwarf star" : k < 5300 ? "Orange star, cooler than the Sun" : k < 6000 ? "Yellow star like the Sun" : k < 7500 ? "Yellow-white star, hotter than the Sun" : k < 10000 ? "White star" : "Blue-white star";
}
const distance = (m: number): string => { const y = lightYears(m); return `${n(y, 1)} light years`; };

export function systemCard(row: SystemRow, f: SystemFacts | null, all: Systems): SpaceCard {
  const s = f?.stars[0], count = f?.planets.length ?? row.planets, r = s?.r ?? row.radiusSun, t = s?.t ?? row.tempK;
  const band = f?.L ? temperateBand(f.L, t) : null, mild = band && f ? f.planets.filter((p) => { const a = p.a * AU_M; return a > band.inner && a < band.outer; }).map((p) => p.n) : [];
  const facts: CardRow[] = [
    { label: "Across", value: `${fmtKm((2 * r * SUN_RADIUS_M) / 1000)}, ${n(r, 2)} times the Sun` },
    { label: "Surface", value: temp(t) },
    ...(f?.L ? [{ label: "Shines", value: f.L > 0.1 ? `${n(f.L, 2)} times as bright as the Sun` : `1/${n(1 / f.L, 0)} as bright as the Sun` }] : []),
    ...(s?.age ? [{ label: "Age", value: `about ${n(s.age, 1)} billion years` }] : []),
    ...(f?.pair ? [{ label: "Two stars", value: `They circle each other every ${spanWords(f.pair.P)}; the planets go round both` }] : []),
    ...(f?.comp?.length ? [{ label: "Also in this system", value: `${f.comp.map((c) => c.n).join(", ")}${f.comp[0].au ? `, about ${n(f.comp[0].au, 0)} times the Earth to Sun distance away` : ""} (not drawn)` }] : []),
    ...(mild.length ? [{ label: "In the temperate band", value: mild.join(", ") }] : []),
  ];
  const far = f ? f.planets[f.planets.length - 1] : null;
  return {
    title: row.name,
    subtitle: `${starWords(t, s?.k)} · ${count} known ${count === 1 ? "planet" : "planets"}`,
    peek: `${distance(row.pc * 3.0856775814913673e16)} away · ${count} ${count === 1 ? "planet" : "planets"}`,
    stats: [
      { label: "Distance", value: distance(row.pc * 3.0856775814913673e16) },
      { label: "Planets", value: String(count) },
      { label: far && far.a >= 0.1 ? "Widest orbit" : "All within", value: far ? fmtKm((far.a * AU_M) / 1000) : "…" },
    ],
    facts,
    body: [f?.about ? words(f.about) : "", "Orbits, sizes and distances come from real measurements. Planets are drawn larger than they are until you come close. Which way the whole system is turned is not measured unless it says so.",
      "The green band is where a planet with air like ours could keep water liquid."].filter(Boolean).join("\n\n"),
    technical: [
      ...(s?.sp ? [{ label: "Spectral type", value: s.sp }] : []),
      ...(s?.m ? [{ label: "Mass", value: `${n(s.m, 3)} Suns` }] : []),
      ...(band ? [{ label: "Temperate band", value: `${n(band.inner / AU_M, 3)} to ${n(band.outer / AU_M, 3)} AU` }] : []),
      { label: "Catalogue", value: `${all.source}, as of ${dateWords(all.asOf)}` },
    ],
    sourceUrl: f?.src?.[0]?.href ?? all.url,
    links: f?.src?.slice(1),
  };
}

export function planetCard(row: SystemRow, f: SystemFacts, p: PlanetFacts, all: Systems): SpaceCard {
  const star = f.stars[0], look = lookOf(`${row.slug}:${p.n}`, p), est = (c: string): boolean => p.x.includes(c), one = keepsOneSide(p, star.m);
  const light = f.L ? f.L / (p.a * p.a) : null, starWide = star.r ? (2 * Math.atan((star.r * SUN_RADIUS_M) / (p.a * AU_M)) * 180) / Math.PI / 0.533 : null;
  const facts: CardRow[] = [
    { label: "Across", value: `${fmtKm((2 * p.r * EARTH_RADIUS_M) / 1000)}, ${n(p.r, 2)} times Earth${est("r") ? " (estimated from its mass)" : ""}` },
    ...(p.m && !est("m") ? [{ label: "Mass", value: `${est("l") ? "at least " : ""}${n(p.m, 2)} times Earth` }] : [{ label: "Mass", value: "Not measured" }]),
    ...(p.T ? [{ label: "Warmth", value: p.by === "imaging" ? `about ${temp(p.T)}, still hot from its birth` : `${temp(p.T)} on average without air${est("t") ? " (worked out from its star's light)" : ""}` }] : []),
    ...(light ? [{ label: "Light from its star", value: `${n(light, 2)} times what Earth gets` }] : []),
    ...(starWide ? [{ label: "Its star in the sky", value: `${n(starWide, 1)} times as wide as our Sun looks` }] : []),
    { label: "Day", value: one ? "Not measured. This close, one side is thought to always face the star" : "How fast it turns is not known, so it is drawn still" },
    ...(p.y ? [{ label: "Found", value: `${p.y}. ${HOW[p.by ?? ""] ?? "From its star's light"}` }] : []),
  ];
  return {
    title: `${row.name} ${p.n.length === 1 ? p.n : ""}`.trim() === row.name ? p.n : `${row.name} ${p.n}`,
    subtitle: `${look.words} · artist's view`,
    peek: `Year of ${spanWords(p.P)} · artist's view`,
    stats: [
      { label: "Year", value: spanWords(p.P) },
      { label: "From its star", value: fmtKm((p.a * AU_M) / 1000) },
      { label: "Size", value: `${n(p.r, 2)} × Earth` },
    ],
    facts,
    body: [p.note ? words(p.note) : "",
      "Nobody has seen this planet's surface. The picture is an artist's view made from its size, mass and warmth. Its orbit and size are real.",
      est("p") ? "Where it is on its orbit today is not known, so its place is a guess. Its speed is real." : "Its place on the orbit is worked out for the time shown."].filter(Boolean).join("\n\n"),
    technical: [
      { label: "Orbit", value: `${n(p.a, 4)} AU, stretch ${est("e") ? "not measured" : n(p.e, 3)}` },
      { label: "Tilt to our line of sight", value: est("i") ? "Not measured" : `${n(p.i ?? 90, 2)}°` },
      ...(p.m && !est("m") && !est("r") && !est("l") ? [{ label: "Density", value: `${n((p.m / p.r ** 3) * 5.51, 1)} g/cm³ (Earth 5.5)` }] : []),
      { label: "Catalogue", value: `${all.source}, as of ${dateWords(all.asOf)}` },
    ],
    sourceUrl: f.src?.[0]?.href ?? all.url,
    links: f.src?.slice(1),
  };
}
