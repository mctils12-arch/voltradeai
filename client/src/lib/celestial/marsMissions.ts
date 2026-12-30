// marsMissions: what people have put on the ground of Mars, where it is, and how well that is known (2026-12-29, owner:
// "then what about mars", asked beside the Moon's own missions).
//
// THE RULES are lunarMissions.ts's own. Every place is a published one, planetocentric, degrees, east positive, with its
// source. Nothing is made up: a craft nobody has found is `estimated`, drawn with the dashed ring, and its card says only
// the area is known. Rovers that still drive stand at the last place NASA published, with the day of it (`asOf`); the card
// says how old that is.
// TWO THINGS A READER SHOULD KNOW. Tying any of these to a map is good to 100 to 300 m (Planetary Science Journal 2026,
// Table 7), so a symbol may stand a few hundred metres from where the craft really is. The six marked `seen` do not: each
// was found in an orbiter's picture that was laid on this map by the ground round it, and stands there. Viking 1 and
// Pathfinder came out within 3 m of their published place in that picture, which is the check on the method. And the list is not
// complete: it leaves out Deep Space 2, which fell near the Polar Lander.
import type { LunarKind, LunarOutcome } from "./lunarMissions";

export interface MarsSite {
  id: string;
  mission: string;
  agency: string;
  country: string;
  lat: number;
  /** degrees east, -180..180. */
  lon: number;
  date_utc: string;
  date_is_day_only?: boolean;
  outcome: LunarOutcome;
  kind: LunarKind;
  /** the craft itself was found in pictures from orbit, or only an area is known. */
  coord_confidence: "surveyed_lro" | "estimated";
  /** picked out in an orbiter's picture laid on this map's ground (marsClose.ts): lat and lon are where it shows, this is
   *  the published place, which lies up to 350 m off because a map of Mars is only that good. */
  seen?: { lat: number; lon: number };
  /** give or take, km, where only an area is known. */
  about_km?: number;
  region: string;
  /** what became of it, for the card's list. */
  status: string;
  /** still at work. */
  active?: boolean;
  /** a rover that still drives: the Martian day and the date its place was published for. */
  asOf?: { sol: number; date: string };
  source_url: string;
  second_source_url?: string;
  note: string;
  hardware?: { label: string; lat: number; lon: number }[];
}

const PSJ = "https://iopscience.iop.org/article/10.3847/PSJ/ae9ba7";
const east = (lon: number): number => (lon > 180 ? Math.round((lon - 360) * 1e8) / 1e8 : lon);

export const MARS_SITES: readonly MarsSite[] = [
  {
    id: "perseverance", mission: "Perseverance", agency: "NASA", country: "USA", lat: 18.43556365, lon: 77.23274418, date_utc: "2021-02-18T20:43:49Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Jezero crater", active: true, asOf: { sol: 2072, date: "2026-12-18" },
    status: "Working. 28.1 miles (45.3 km) driven, the most on any other world",
    source_url: "https://mars.nasa.gov/mmgis-maps/M20/Layers/json/M20_waypoints_current.json", second_source_url: "https://pds-geosciences.wustl.edu/m2020/urn-nasa-pds-mars2020_rover_places/document/Mars2020_Rover_PLACES_PDS_SIS.pdf",
    note: "Looks for signs of ancient life in an old river delta and fills tubes with rock for a later mission to bring home. It carried the Ingenuity helicopter.",
    hardware: [{ label: "Landed at", lat: 18.444627, lon: 77.450886 }],
  },
  {
    id: "curiosity", mission: "Curiosity", agency: "NASA", country: "USA", lat: -4.82914945, lon: 137.3896942, date_utc: "2012-08-06T05:17:57Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Mount Sharp, Gale crater", active: true, asOf: { sol: 5109, date: "2026-12-20" },
    status: "Working. 24 miles (38.6 km) driven", source_url: "https://mars.nasa.gov/mmgis-maps/MSL/Layers/json/MSL_waypoints_current.json", second_source_url: "https://www.lpi.usra.edu/meetings/lpsc2013/pdf/2534.pdf",
    note: "Lowered to the ground on ropes from a hovering rocket stage. It climbs Mount Sharp layer by layer, reading how a wet world dried out. Since December 23, 2026 it is the longest working mission on the ground of Mars.",
    hardware: [{ label: "Landed at", lat: -4.589467, lon: 137.441633 }],
  },
  {
    id: "ingenuity", mission: "Ingenuity", agency: "NASA", country: "USA", lat: 18.49726866, lon: 77.32253449, date_utc: "2021-04-19T00:00:00Z", date_is_day_only: true,
    outcome: "landed", kind: "helicopter", coord_confidence: "surveyed_lro", region: "Valinor Hills, Jezero crater", status: "Grounded since January 18, 2024: its blades broke on the last landing",
    source_url: "https://mars.nasa.gov/mmgis-maps/M20/Layers/json/m20_heli_waypoints.json", second_source_url: "https://science.nasa.gov/mission/mars-2020-perseverance/ingenuity-mars-helicopter/",
    note: "The first aircraft to fly on another planet. Built for five flights, it made 72 and covered 10.5 miles (17 km).",
  },
  {
    id: "insight", mission: "InSight", agency: "NASA", country: "USA", lat: 4.502485, lon: 135.61881, seen: { lat: 4.50238417, lon: 135.6234469 }, date_utc: "2018-11-26T19:52:59Z",
    outcome: "landed", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Elysium Planitia", status: "Ended December 2022: dust covered its panels",
    source_url: "https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2020EA001248",
    note: "Listened to the inside of Mars for four years and heard marsquakes.",
  },
  {
    id: "zhurong", mission: "Tianwen-1 and Zhurong", agency: "CNSA", country: "China", lat: 25.066573, lon: 109.925974, seen: { lat: 25.066, lon: 109.925 }, date_utc: "2021-05-14T23:18:00Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Utopia Planitia", status: "Asleep since May 18, 2022 after 1.2 miles (1.9 km)",
    source_url: "https://www.mdpi.com/2072-4292/13/17/3439", second_source_url: "https://www.uahirise.org/ESP_069665_2055",
    note: "China's first landing on Mars. The symbol stands at the lander. The Zhurong rover stopped 0.9 miles (1.4 km) south of it and did not wake after its winter; its exact last place is not published.",
  },
  {
    id: "opportunity", mission: "Opportunity", agency: "NASA", country: "USA", lat: -2.33153, lon: east(354.6509), date_utc: "2004-01-25T04:55:00Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Perseverance Valley, Endeavour crater", status: "Ended June 10, 2018 in a planet-wide dust storm. 28.1 miles (45.2 km) driven",
    source_url: "https://science.nasa.gov/mission/mer-opportunity/", second_source_url: PSJ,
    note: "Planned for 90 days and one kilometer, it worked for 14 years.",
    hardware: [{ label: "Landed at", lat: -1.9462, lon: east(354.4734) }],
  },
  {
    id: "spirit", mission: "Spirit", agency: "NASA", country: "USA", lat: -14.604554, lon: 175.528204, seen: { lat: -14.60037, lon: 175.52538 }, date_utc: "2004-01-04T04:26:00Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Columbia Hills, Gusev crater", status: "Ended March 22, 2010, stuck in soft sand. 4.8 miles (7.7 km) driven",
    source_url: "https://science.nasa.gov/mission/mer-spirit/", second_source_url: "https://www.lpi.usra.edu/meetings/lpsc2004/pdf/2189.pdf",
    note: "Opportunity's twin. It climbed the hills beside its landing site and found the traces of hot springs with a wheel that no longer turned.",
    hardware: [{ label: "Landed at", lat: -14.5692, lon: 175.4729 }],
  },
  {
    id: "phoenix", mission: "Phoenix", agency: "NASA / University of Arizona", country: "USA", lat: 68.2184, lon: east(234.2487), date_utc: "2008-05-25T23:38:38Z",
    outcome: "landed", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Vastitas Borealis", status: "Ended November 2, 2008 as the polar winter came",
    source_url: "https://www.uahirise.org/PSP_008591_2485", second_source_url: "https://science.nasa.gov/mission/mars-phoenix/",
    note: "Dug into the northern plain and touched water ice. An orbiter photographed it hanging from its parachute on the way down.",
  },
  {
    id: "beagle2", mission: "Beagle 2", agency: "UK / ESA", country: "Europe", lat: 11.530189, lon: 90.430488, seen: { lat: 11.52879, lon: 90.43139 }, date_utc: "2003-12-25T02:54:00Z",
    outcome: "partial", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Isidis Planitia", status: "Never called home. Found in 2015, down safely with a panel still shut",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC5666264/",
    note: "Lost for 11 years, then found in pictures from orbit. A panel that did not unfold covered its radio.",
  },
  {
    id: "pathfinder", mission: "Pathfinder and Sojourner", agency: "NASA", country: "USA", lat: 19.099638, lon: -33.252061, seen: { lat: 19.0979, lon: east(326.7471) }, date_utc: "1997-07-04T16:56:55Z",
    outcome: "landed", kind: "rover", coord_confidence: "surveyed_lro", region: "Ares Vallis", status: "Ended October 7, 1997",
    source_url: PSJ, second_source_url: "https://www.uahirise.org/PSP_001890_1995",
    note: "Bounced to a stop inside airbags. Its Sojourner was the first rover to drive on Mars; it never went more than 12 m from the lander, and its last place is only a likely one.",
  },
  {
    id: "viking1", mission: "Viking 1", agency: "NASA", country: "USA", lat: 22.271255, lon: -47.94943, seen: { lat: 22.2692, lon: east(312.0495) }, date_utc: "1976-07-20T11:53:06Z",
    outcome: "landed", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Chryse Planitia", status: "Ended November 1982 after a wrong command",
    source_url: PSJ, second_source_url: "https://www.uahirise.org/PSP_001521_2025",
    note: "The first mission to work on the ground of Mars, and the first picture taken there. All of Mars's longitudes are counted from this lander today.",
  },
  {
    id: "viking2", mission: "Viking 2", agency: "NASA", country: "USA", lat: 47.6698, lon: 134.2803, date_utc: "1976-09-03T22:37:50Z",
    outcome: "landed", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Utopia Planitia", status: "Ended April 11, 1980",
    source_url: "https://hirise.lpl.arizona.edu/PSP_001501_2280", second_source_url: "https://science.nasa.gov/mission/viking-2/",
    note: "Stands leaning 8 degrees, one foot on a rock. It saw frost on the ground in winter.",
  },
  {
    id: "schiaparelli", mission: "Schiaparelli", agency: "ESA / Roscosmos", country: "Europe", lat: -2.0524, lon: east(353.7924), date_utc: "2016-10-19T14:46:45Z",
    outcome: "crashed", kind: "robotic_lander", coord_confidence: "surveyed_lro", region: "Meridiani Planum", status: "Let go of its parachute too soon and fell",
    source_url: "https://oro.open.ac.uk/56790/1/56790.pdf", second_source_url: "https://www.uahirise.org/ESP_048041_1780",
    note: "Hit the ground at more than 190 mph (300 km an hour). From orbit there is a dark spot 8 ft (2.4 m) across; the parachute lies about half a mile (1 km) south.",
  },
  {
    id: "mpl", mission: "Mars Polar Lander", agency: "NASA", country: "USA", lat: -76.57, lon: 165.2, date_utc: "1999-12-03T20:01:00Z", date_is_day_only: true,
    outcome: "crashed", kind: "robotic_lander", coord_confidence: "estimated", about_km: 30, region: "Planum Australe", status: "Never heard from again",
    source_url: "https://www.planetary.org/space-images/mars_landing_site_map_lakdawalla",
    note: "Its engines probably shut off too high: the jolt of the legs unfolding looked like touchdown.",
  },
  {
    id: "mars6", mission: "Mars 6", agency: "Soviet space program", country: "USSR", lat: -23.9, lon: east(340.58), date_utc: "1974-03-12T09:11:05Z",
    outcome: "crashed", kind: "robotic_lander", coord_confidence: "estimated", about_km: 60, region: "Margaritifer Terra", status: "Lost seconds before touchdown",
    source_url: "https://www.lpi.usra.edu/vexag/russian_plan_miss.pdf",
    note: "Sent back measurements of the air on its way down, the first from inside Mars's atmosphere.",
  },
  {
    id: "mars3", mission: "Mars 3", agency: "Soviet space program", country: "USSR", lat: -45, lon: east(202), date_utc: "1971-12-02T13:50:35Z",
    outcome: "landed", kind: "robotic_lander", coord_confidence: "estimated", about_km: 60, region: "Terra Sirenum", status: "Went silent within 20 seconds",
    source_url: "https://www.jpl.nasa.gov/news/nasa-mars-orbiter-images-may-show-1971-soviet-lander", second_source_url: "https://www.uahirise.org/ESP_031036_1345",
    note: "The first soft landing on Mars. An object 1.7 miles (2.8 km) from here in pictures from orbit may be it; that is not confirmed.",
  },
  {
    id: "mars2", mission: "Mars 2", agency: "Soviet space program", country: "USSR", lat: -45, lon: 47, date_utc: "1971-11-27T00:00:00Z", date_is_day_only: true,
    outcome: "crashed", kind: "robotic_lander", coord_confidence: "estimated", about_km: 600, region: "west of Hellas", status: "Crashed: its parachute did not open",
    source_url: "https://www.uahirise.org/ESP_037371_1350", second_source_url: "https://www.giss.nasa.gov/tools/mars24/help/landers.html",
    note: "The first thing people made that touched Mars. The published places for it lie far apart and it has never been found.",
  },
];

export const marsSite = (id: string): MarsSite | undefined => MARS_SITES.find((s) => s.id === id);
