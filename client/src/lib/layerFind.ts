// FIND A LAYER BY NAME (2026-12-28 audit: 301 layers, and the only way to one was to open fourteen groups). Pure: which
// of the layers panel's entries a few typed letters mean. A word counts where a word of the name, or of the group's
// name, starts with it; the everyday words below also stand for the names the sources use ("ship" for "vessels").

export interface FindEntry {
  id: string;
  name: string;
  /** the heading it stands under */
  group: string;
  /** more words it goes by: a region family's states and countries */
  also?: readonly string[];
}

/** words people use for the same thing; every one of them finds every other */
const SAME: readonly (readonly string[])[] = [
  ["plane", "airplane", "flight", "aircraft", "jet"],
  ["ship", "boat", "vessel", "tanker"],
  ["earthquake", "quake", "seismic"],
  ["fire", "wildfire", "blaze"],
  ["hurricane", "typhoon", "cyclone", "tropical storm"],
  ["storm", "severe weather", "thunderstorm"],
  ["rain", "radar", "precipitation"],
  ["train", "rail", "railway", "railroad"],
  ["road", "highway", "street"],
  ["power", "electricity", "electric", "transmission", "power line"],
  ["oil", "petroleum", "refinery"],
  ["internet", "submarine cable", "undersea", "underwater"],
  ["camera", "webcam", "cctv"],
  ["border", "boundary", "frontier"],
  ["city", "town", "places"],
  ["satellite", "spacecraft"],
  ["debris", "space junk"],
  ["temperature", "heat"],
  ["nuclear", "atomic", "reactor"],
  ["pollution", "smog", "air quality", "nitrogen dioxide", "sulfur dioxide", "aerosol"],
  ["snow", "ski"],
  ["water", "river", "flood"],
  ["tide", "sea level", "water-level"],
  ["army", "base", "military"],
  ["gps", "jamming"],
  ["photo", "imagery"],
  ["elevation", "mountain", "terrain"],
  ["night", "lights"],
  ["cell", "phone tower", "communication tower"],
];

const plain = (s: string) => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, " ").trim();
/** "planes" is looked for as "plane": a name may have either */
const stem = (w: string) => (w.length > 3 && w.endsWith("ies") ? `${w.slice(0, -3)}y` : w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w);
const words = (s: string) => ` ${plain(s).split(" ").map(stem).join(" ")} `;
const has = (text: string, start: string) => text.includes(` ${start}`);

const SAME_WORDS = SAME.map((set) => set.map((w) => words(w).trim()));

/** what one typed word may stand for: itself first */
function meanings(token: string): string[] {
  const out = [token];
  // two letters are not yet a word anyone could mean
  if (token.length >= 3) for (const set of SAME_WORDS) if (set.some((w) => w.startsWith(token))) out.push(...set);
  return out;
}

/** The entries a query means, best first: named so, then named so in other words, then only their group. Order kept inside each. */
export function findLayers<T extends FindEntry>(entries: readonly T[], query: string): T[] {
  const tokens = plain(query).split(" ").filter(Boolean).map(stem);
  if (!tokens.length) return [];
  const asked = tokens.map(meanings);
  const ranked: T[][] = [[], [], []];
  for (const e of entries) {
    const name = words(e.name), more = words((e.also ?? []).join(" ")), group = words(e.group);
    let worst = 0;
    for (const m of asked) {
      const rank = has(name, m[0]) || has(more, m[0]) ? 0 : m.slice(1).some((w) => has(name, w)) ? 1 : has(group, m[0]) ? 2 : 9;
      worst = Math.max(worst, rank);
    }
    if (worst < 3) ranked[worst].push(e);
  }
  return ranked.flat();
}

/** rows drawn at once: a single letter means half the list */
export const FIND_ROW_CAP = 40;
