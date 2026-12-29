// craftFacts: what the card says about each craft far from Earth (shared/deepSpace.ts lists them). Names, owners and
// launch days are the agencies' own; what a craft is doing was read up on CHECKED, from the pages named beside it, and
// says so on the card: nobody tells us when one falls silent.

/** working: heard from this year. unsure: we found no word of it from this year. The rest speak for themselves. */
export type CraftState = "working" | "unsure" | "silent" | "retired";

export interface CraftFacts {
  name: string;
  who: string;
  /** UTC day it left Earth. */
  launched: string;
  /** what it is and does, one or two short sentences. */
  what: string;
  state: CraftState;
  /** when it stopped, or what is not certain. */
  since?: string;
  /** where it is, when "around its body" does not say it. */
  where?: string;
  /** its own 3D model (client/public/models), once there is one; the symbol stands in until then. */
  model?: string;
  /** half its largest side, metres, for the model. */
  halfM?: number;
}

export const CHECKED = "Dec 29, 2026";

const f = (name: string, who: string, launched: string, what: string, state: CraftState = "working", since?: string, where?: string): CraftFacts => ({ name, who, launched, what, state, since, where });

export const CRAFT_FACTS: Readonly<Record<string, CraftFacts>> = Object.freeze({
  webb: f("James Webb", "NASA, ESA and CSA", "2021-12-25", "The largest space telescope, seeing heat from the first galaxies. It circles a still point behind the Earth, always in the shade of its own sunshield."),
  euclid: f("Euclid", "ESA", "2023-07-01", "A telescope mapping a third of the sky to find out what dark matter and dark energy do."),
  roman: f("Roman", "NASA", "2026-08-30", "A telescope as sharp as Hubble with a view a hundred times wider. It reached its place behind the Earth in December 2026 and is being made ready."),  // science.nasa.gov/blogs/roman, Dec 11, 2026
  soho: f("SOHO", "ESA and NASA", "1995-12-02", "Watches the Sun without a break and has found more than 5,000 comets on the side."),
  ace: f("ACE", "NASA", "1997-08-25", "Samples the solar wind about an hour before it reaches Earth.", "unsure"),
  wind: f("Wind", "NASA", "1994-11-01", "Measures the solar wind and its magnetic field ahead of the Earth.", "unsure"),
  dscovr: f("DSCOVR", "NOAA and NASA", "2015-02-11", "Took over the solar storm watch from ACE and photographs the whole sunlit Earth.", "unsure", "It has had long outages since July 2025"),   // ospo.noaa.gov, earthdata.nasa.gov
  solar1: f("SOLAR-1", "NOAA", "2025-09-24", "The solar storm watch for the United States since June 2026. It was called SWFO-L1 at launch."),  // ospo.noaa.gov MSG_20260610_2105
  imap: f("IMAP", "NASA", "2025-09-24", "Maps the edge of the bubble that the solar wind blows around the planets."),
  carruthers: f("Carruthers", "NASA", "2025-09-24", "Photographs the glow of the outermost air of the Earth, which reaches past the Moon."),
  lro: f("LRO", "NASA", "2009-06-18", "The Lunar Reconnaissance Orbiter. Its camera took many of the Moon pictures you see here, the landing sites among them."),
  danuri: f("Danuri", "KARI, South Korea", "2022-08-04", "South Korea's first Moon craft. It maps the ground and looks into the dark craters at the poles."),
  chandrayaan2: f("Chandrayaan-2", "ISRO, India", "2019-07-22", "Maps the Moon's ground, minerals and ice. Its lander was lost in 2019; the orbiter works on."),
  "artemis-p1": f("ARTEMIS P1", "NASA", "2007-02-17", "One of a pair that studies how the solar wind meets the Moon, on long loops around it. No relation to the crewed Artemis flights."),
  "artemis-p2": f("ARTEMIS P2", "NASA", "2007-02-17", "The other of the pair that studies how the solar wind meets the Moon."),
  mro: f("Mars Reconnaissance Orbiter", "NASA", "2005-08-12", "Photographs Mars down to things the size of a desk, and passes on what the rovers send."),
  tgo: f("Trace Gas Orbiter", "ESA and Roscosmos", "2016-03-14", "Sniffs the air of Mars for rare gases and carries most of the rovers' data home."),
  "mars-express": f("Mars Express", "ESA", "2003-06-02", "Europe's first Mars craft, still mapping the planet and its ice in color and by radar."),
  hope: f("Hope", "UAE Space Agency", "2020-07-19", "The first Arab craft at another planet. It watches the weather of all of Mars from high up."),
  bepicolombo: f("BepiColombo", "ESA", "2018-10-20", "Reached Mercury on Nov 21, 2026. This is the European half; the Japanese one, Mio, went its own way in December. Its science starts in spring 2027."),  // dlr.de, 2026
  juno: f("Juno", "NASA", "2011-08-05", "Swoops over the poles of Jupiter once a month to look under its clouds. It was built to last until 2018."),
  parker: f("Parker Solar Probe", "NASA", "2018-08-12", "The fastest thing people have made. It dives through the Sun's outer air at up to 430,000 mph."),
  "solar-orbiter": f("Solar Orbiter", "ESA and NASA", "2020-02-10", "Takes the closest pictures of the Sun and is the first to look down on its poles."),
  "stereo-a": f("STEREO-A", "NASA", "2006-10-26", "Sees the Sun from the side, so storms heading for Earth show up. Its twin was lost in 2016."),
  clipper: f("Europa Clipper", "NASA", "2024-10-14", "On its way to Jupiter's moon Europa, to find out whether life could live in the sea under its ice. Arrives in 2030."),
  juice: f("JUICE", "ESA", "2023-04-14", "On its way to Jupiter's icy moons Ganymede, Callisto and Europa. Arrives in 2031."),
  psyche: f("Psyche", "NASA", "2023-10-13", "On its way to a metal asteroid of the same name. Arrives in 2029."),
  lucy: f("Lucy", "NASA", "2021-10-16", "On a tour of the Trojans, asteroids that share Jupiter's path. The first is due in August 2027."),
  hera: f("Hera", "ESA", "2024-10-07", "Reached the asteroid pair Didymos in November 2026, to see what NASA's DART did when it hit the smaller one.", "working", undefined, "At the asteroids Didymos and Dimorphos"),  // esa.int, Nov 11, 2026
  hayabusa2: f("Hayabusa2", "JAXA, Japan", "2014-12-03", "Brought home dust from the asteroid Ryugu in 2020 and flew past Torifune in July 2026. Next is a tiny asteroid in 2031."),
  "osiris-apex": f("OSIRIS-APEX", "NASA", "2016-09-08", "Dropped off a piece of the asteroid Bennu in 2023, as OSIRIS-REx. It meets Apophis when that one skims past Earth in 2029."),
  mmx: f("MMX", "JAXA, Japan", "2026-10-19", "On its way to Mars's moon Phobos, to land there and bring a piece home."),
  "escapade-blue": f("ESCAPADE Blue", "NASA and UC Berkeley", "2025-11-13", "One of twins on their way to Mars, to see how the solar wind strips its air. They left Earth's side in November 2026."),
  "escapade-gold": f("ESCAPADE Gold", "NASA and UC Berkeley", "2025-11-13", "The other of the twins on their way to Mars."),
  "new-horizons": f("New Horizons", "NASA", "2006-01-19", "Flew past Pluto in 2015 and Arrokoth in 2019, and flies on through the Kuiper belt. It woke from a long sleep in June 2026.", "working", undefined, "On its way out of the solar system"),  // science.nasa.gov, July 7, 2026
  voyager1: f("Voyager 1", "NASA", "1977-09-05", "The farthest thing people have made. It passed Jupiter and Saturn, left the Sun's bubble in 2012, and still calls home.", "working", undefined, "On its way out of the solar system"),
  voyager2: f("Voyager 2", "NASA", "1977-08-20", "The only craft to have visited Uranus and Neptune. It left the Sun's bubble in 2018 and still calls home.", "working", undefined, "On its way out of the solar system"),
  pioneer10: f("Pioneer 10", "NASA", "1972-03-03", "The first craft through the asteroid belt and past Jupiter.", "silent", "Last heard in January 2003", "On its way out of the solar system"),
  pioneer11: f("Pioneer 11", "NASA", "1973-04-06", "The first craft past Saturn.", "silent", "Last heard in November 1995", "On its way out of the solar system"),
  gaia: f("Gaia", "ESA", "2013-12-19", "Measured the places of nearly two billion stars, the best map of our galaxy there is.", "retired", "Switched off in March 2025"),
  kepler: f("Kepler", "NASA", "2009-03-07", "Found more than 2,700 planets around other stars.", "retired", "Switched off in November 2018"),
  spitzer: f("Spitzer", "NASA", "2003-08-25", "A telescope for heat, Webb's forerunner.", "retired", "Switched off in January 2020"),
  herschel: f("Herschel", "ESA", "2009-05-14", "A telescope that watched stars form in cold dust.", "retired", "Switched off in June 2013"),
  planck: f("Planck", "ESA", "2009-05-14", "Mapped the oldest light in the universe.", "retired", "Switched off in October 2013"),
  ulysses: f("Ulysses", "ESA and NASA", "1990-10-06", "The first craft to fly over the poles of the Sun.", "retired", "Switched off in June 2009"),
  dawn: f("Dawn", "NASA", "2007-09-27", "Circled the asteroid Vesta, then the dwarf planet Ceres, where it still is.", "retired", "Out of fuel since November 2018", "Around the dwarf planet Ceres"),
  roadster: f("SpaceX Roadster", "SpaceX", "2018-02-06", "The red car, with a dummy at the wheel, that flew on the first Falcon Heavy.", "retired", "Never sent anything after its first hours"),
});

export const STATE_WORDS: Record<CraftState, string> = { working: "Working", unsure: "No word found this year", silent: "Silent", retired: "Switched off" };
