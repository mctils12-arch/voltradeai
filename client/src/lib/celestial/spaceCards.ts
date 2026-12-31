// spaceCards: what the page's one card (pages/datamap.tsx, `Detail`) says about a landing site on the Moon or a body in
// space. Until 2026-12-29 these two had cards of their own on the right of the screen, with none of the plane card's
// functions (owner: "can I get the pop-up card on the left of the screen like the plane cards and the same functions").
// Every figure is a published one or worked out from the ephemeris; how well a place is known stays on the card.
import { craftNote } from "./moonCraft.ts";
import { marsCraftNote } from "./marsCraft.ts";
import { fmtKm, fmtMeters } from "../units";
import type { CardFace, CardRow } from "../liveCard";
import { APOLLO_SITE_IDS, LUNAR_SITES, lrocFeaturedUrl, type LunarSite } from "./lunarMissions";
import { marsSite, type MarsSite } from "./marsMissions";
import { marsMetresPerTexel } from "./marsTiles";
import { KIND_LABEL, OUTCOME_LABEL } from "./lunarSymbols";
import { finestMetresPerTexel } from "./moonGlobeMath";
import { fmtDateTime } from "../timeDisplay";
import type { BodyCardInfo, SpaceView } from "./spaceFrame";
import type { SunInfo } from "./sunGlobe";
import { SUN_SPEEDUP } from "./sunModel.ts";

/** The view buttons, in the plane and satellite cards' own words. */
export const SPACE_VIEWS: readonly { view: SpaceView; label: string; title: string }[] = [
  { view: "fly", label: "Fly to", title: "Fly there and see the whole of it" },
  { view: "inspect", label: "Inspect", title: "Go down as close as it stays sharp" },
  { view: "orbit", label: "Orbit", title: "Circle it slowly. Drag to stop, zoom as you like" },
  { view: "rover", label: "Rover", title: "Go to the rover where it was parked" },
];

/** Bodies with a ground to go down to (the ones with a published surface map); the Sun and the gas planets have none. */
export const GROUND_BODIES: ReadonlySet<string> = new Set(["moon", "mars", "mercury", "venus"]);

export interface SpaceCard extends CardFace { peek: string; sourceUrl?: string; links?: { label: string; href: string }[] }

const small = (m: number): string => fmtMeters(m, m < 10 ? 1 : 0);
const HOW: Record<LunarSite["outcome"], string> = { landed: "Landed", partial: "Landed, tipped over,", crashed: "Crashed", impact_intentional: "Steered into the ground" };

/** "Jul 20, 1969", in UTC as published. */
export const siteDate = (s: Pick<LunarSite, "date_utc">): string =>
  new Date(`${s.date_utc.slice(0, 10)}T12:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

/** How well the place is known, in one sentence. */
export function siteCertainty(s: LunarSite): string {
  const within = s.uncertainty_m != null ? `, to within ${small(s.uncertainty_m)}` : "";
  const at = s.coord_confidence === "surveyed_lro" ? `The craft itself was found in pictures from NASA's Lunar Reconnaissance Orbiter${within}.`
    : s.coord_confidence === "published_precise" ? `Published by the mission${within}. The craft has not been picked out in a picture.`
      : s.coord_confidence === "catalogued" ? "Reported from radio tracking at the time, good to a few miles. The craft has never been found in a picture."
        : `Only the area is known${s.uncertainty_deg != null ? `, give or take ${fmtKm(s.uncertainty_deg * 30.3)}` : ""}. The crater has never been found.`;
  return at + (s.attribution_certain === false ? " That this spot is this mission's is likely, not proven." : "");
}

/** What our own pictures can show there, from the finest ones published for that spot. */
export function siteSharpness(s: Pick<LunarSite, "lon" | "lat">): string {
  const m = finestMetresPerTexel(s.lon, s.lat);
  return `Our sharpest pictures here show ${small(m)} to a dot${m < 2 ? ", so the craft and the tracks around it can be made out." : ", too coarse to show the craft itself."}`;
}

export function moonSiteCard(id: string): SpaceCard | null {
  const s = LUNAR_SITES.find((x) => x.id === id);
  if (!s) return null;
  const facts: CardRow[] = s.crew ? [
    { label: "Walked on the Moon", value: s.crew.surface.join(", ") },
    { label: "Stayed in orbit", value: s.crew.cmp },
    { label: "Moonwalks", value: `${s.crew.evas}, ${s.crew.eva_hours.toFixed(1)} hours in all` },
    // the farthest documented point, never a path length
    { label: "Farthest from the lander", value: `${s.crew.max_eva_km < 1 ? fmtMeters(s.crew.max_eva_km * 1000) : fmtKm(s.crew.max_eva_km, 1)}, ${s.crew.rover ? "by rover" : "on foot"}` },
  ] : [
    { label: "Sent by", value: s.agency },
    ...(s.rover_name ? [{ label: "Rover", value: s.rover_name }] : []),
    { label: "What happened", value: OUTCOME_LABEL[s.outcome][0].toUpperCase() + OUTCOME_LABEL[s.outcome].slice(1) },
  ];
  const apollo = (APOLLO_SITE_IDS as readonly string[]).includes(s.id);
  return {
    title: s.mission,
    subtitle: `${HOW[s.outcome]} ${siteDate(s)} · ${s.region}`,
    stats: [
      { label: "Country", value: s.country },
      { label: "Kind", value: KIND_LABEL[s.kind] },
      { label: "Side", value: s.near_side ? "Near side" : "Far side" },
    ],
    peek: `${siteDate(s)} · ${KIND_LABEL[s.kind]}`,
    facts,
    body: [s.note, `${siteCertainty(s)} ${siteSharpness(s)}`, craftNote(s.id, s.coord_confidence !== "surveyed_lro")].filter(Boolean).join("\n\n"),
    technical: [
      { label: "Coordinates", value: `${s.lat.toFixed(4)}°, ${s.lon.toFixed(4)}° E` },
      ...(s.date_is_day_only ? [] : [{ label: "Time (UTC)", value: `${s.date_utc.slice(0, 10)} ${s.date_utc.slice(11, 16)}` }]),
      // surveyed points of their own: no route is drawn between them
      ...(s.hardware ?? []).map((h) => ({ label: h.label, value: `${h.lat.toFixed(4)}°, ${h.lon.toFixed(4)}° E${h.uncertainty_m != null ? ` ±${small(h.uncertainty_m)}` : ""}` })),
    ],
    sourceUrl: s.source_url,
    links: [
      ...(s.second_source_url ? [{ label: "Second source", href: s.second_source_url }] : []),
      ...(apollo ? [{ label: "Pictures of this site from orbit", href: lrocFeaturedUrl(s.id) }] : []),
    ],
  };
}

const MARS_HOW: Record<MarsSite["outcome"], string> = { landed: "Landed", partial: "Landed, then silent,", crashed: "Crashed", impact_intentional: "Steered into the ground" };
const dayOf = (iso: string): string => siteDate({ date_utc: iso });

/** How well a place on Mars is known, and how old it is for a rover that drives on. */
export function marsCertainty(s: MarsSite): string {
  if (s.coord_confidence === "estimated") return `Only the area is known${s.about_km ? `, give or take ${fmtKm(s.about_km)}` : ""}. It has never been found for certain.`;
  const at = s.asOf ? `This is where NASA last reported it, on ${dayOf(s.asOf.date)}, its Martian day ${s.asOf.sol.toLocaleString("en-US")}. It may have driven on since.` : "The craft itself was found in pictures from orbit.";
  return `${at} Places on Mars are known to within about 1,000 ft (300 m), so the ground around it may be that far off.`;
}

export function marsSiteCard(id: string): SpaceCard | null {
  const s = marsSite(id);
  if (!s) return null;
  const m = marsMetresPerTexel(s.lon, s.lat);
  return {
    title: s.mission,
    subtitle: `${s.kind === "helicopter" ? "First flew" : MARS_HOW[s.outcome]} ${siteDate(s)} · ${s.region}`,
    stats: [
      { label: "Country", value: s.country },
      { label: "Kind", value: KIND_LABEL[s.kind] },
      { label: "State", value: s.active ? "Working" : s.outcome === "crashed" ? "Lost" : "Ended" },
    ],
    peek: `${siteDate(s)} · ${KIND_LABEL[s.kind]}`,
    facts: [{ label: "Sent by", value: s.agency }, { label: "What became of it", value: s.status }],
    body: [s.note, `${marsCertainty(s)} Our sharpest pictures here show ${small(m)} to a dot${m < 1 ? ", fine enough to make out a rover." : ", too coarse to show the craft itself."}`, marsCraftNote(s.id)].filter(Boolean).join("\n\n"),
    technical: [
      { label: "Coordinates", value: `${s.lat.toFixed(4)}°, ${s.lon.toFixed(4)}° E` },
      ...(s.date_is_day_only ? [] : [{ label: "Time (UTC)", value: `${s.date_utc.slice(0, 10)} ${s.date_utc.slice(11, 16)}` }]),
      ...(s.hardware ?? []).map((h) => ({ label: h.label, value: `${h.lat.toFixed(4)}°, ${h.lon.toFixed(4)}° E` })),
      { label: "Ground heights", value: "A computer's estimate from orbiter pictures, set to NASA's laser heights" },
    ],
    sourceUrl: s.source_url,
    links: s.second_source_url ? [{ label: "Second source", href: s.second_source_url }] : [],
  };
}
/** the card of a landing site on whichever body has one by that id. */
export const surfaceSiteCard = (id: string): SpaceCard | null => moonSiteCard(id) ?? marsSiteCard(id);

const row = (b: BodyCardInfo, label: string): string => b.rows.find((r) => r.label === label)?.value ?? "—";

/** The Moon, a planet, one of its moons or the Sun. Written again every second while it is open: the distances move. */
/** Bodies whose Inspect goes somewhere of its own: the Sun's to the group that flares most. */
export const canInspect = (id: string): boolean => GROUND_BODIES.has(id) || id === "sun";

/** The Sun: which parts are measured, which are drawn, how old the lists are and how much its motion is sped up. */
function sunWords(s: SunInfo | undefined): Pick<SpaceCard, "facts" | "body" | "technical"> {
  const colors = "The colors are the false ones of ultraviolet pictures: to the eye the Sun is white.";
  const drawn = `The moving surface, the loops and the shape of each flare are drawn, about ${SUN_SPEEDUP} times faster than on the real Sun.`;
  if (!s || s.state !== "real") return {
    facts: [{ label: "Sunspots", value: s?.state === "made-up" ? "Made up: NOAA's list has not come" : "Shown once you are closer" }],
    body: `${s?.state === "made-up" ? "NOAA's lists could not be read just now, so the spots and flares you see are made up. It asks again by itself. " : ""}${drawn} ${colors}`,
    technical: [{ label: "Sunspots and flares", value: "NOAA Space Weather Prediction Center" }],
  };
  const f = s.play?.flare, what = (x: { label: string; maxMs: number }): string => `${x.label}, ${fmtDateTime(x.maxMs)}`;
  return {
    facts: [
      { label: "Sunspot groups now", value: `${s.groups} on the side facing Earth` },
      { label: `Flares, last ${s.days} days`, value: s.flares ? String(s.flares) : "None" },
      ...(s.biggest ? [{ label: "Strongest of them", value: what(s.biggest) }] : []),
      { label: "On screen", value: f ? (s.play!.now ? `${what(f)}, happening now` : what(f)) : s.flares ? "Between two flares" : "No flare" },
    ],
    body: `Each group of dark spots is a real one, where NOAA places it today, and each flare is a real one from the group it came from, played one after another. ${drawn} ${colors}`,
    technical: [
      { label: "Sunspots and flares", value: "NOAA Space Weather Prediction Center" },
      { label: "List made", value: fmtDateTime(s.listMs) },
      { label: "Read", value: fmtDateTime(s.readMs) },
      ...(s.hidden ? [{ label: "Far side", value: `${s.hidden} where last seen, up to two weeks ago` }] : []),
      { label: "Flare strength", value: "GOES X-rays. M is 10 times C, X is 10 times M" },
    ],
  };
}

export function bodyCard(b: BodyCardInfo): SpaceCard {
  const kind = b.typeLabel[0] + b.typeLabel.slice(1).replace(/^[A-Z]+/, (w) => w.toLowerCase());
  const dist = row(b, "distance"), [far, from] = dist.split(" from ");
  const stats = [
    ...(from ? [{ label: `From ${from}`, value: far }] : []),
    { label: "Radius", value: row(b, "radius") },
    { label: "Day", value: row(b, "day length") },
  ];
  const sun = b.id === "sun" ? sunWords(b.sun) : null;
  return {
    title: b.name,
    subtitle: kind,
    stats,
    peek: stats.slice(0, 2).map((x) => `${x.label} ${x.value}`).join(" · "),
    facts: [
      ...(row(b, "orbit period") !== "—" ? [{ label: "Goes round in", value: row(b, "orbit period") }] : []),
      ...(row(b, "axial tilt") !== "—" ? [{ label: "Axis leans", value: row(b, "axial tilt") }] : []),
      ...(sun?.facts ?? []),
    ],
    body: sun ? sun.body : "Where it is and how far away are worked out for this moment and keep moving. The view may squeeze the distances to fit; these figures never are.",
    technical: [...(sun?.technical ?? []), { label: "Positions", value: "Schlyter / van Flandern, about an arc minute" }, { label: "Turning", value: "IAU rotation model" }],
  };
}
