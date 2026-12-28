// Plain words for the data sources page (client/src/pages/streams.tsx). The
// server's inventory comes from the working manifests, whose text also holds
// file paths, probe notes and server settings. These functions keep the
// statements a visitor can use and drop the working notes. A source whose
// text is nothing but notes still has its credit line, which the page always
// shows word for word.

/** Words that only a working note uses. */
const WORKING_NOTE = new RegExp([
  "server/", "scripts/", "datacore/", "/api/", String.raw`\.(ts|py|json|jsonl|csv|zip|txt)\b`, "[A-Z][A-Z0-9]+_[A-Z0-9_]+", "`",
  String.raw`\bprobed?\b`, "verified", "keyless", "dedup", "no-op", "boot", "census", "wishlist", "session-run", "tripwire", "bot-internal", "internal",
  "gate", "manifest", "railway", "cron", "volume or", String.raw`\bR2\b`, String.raw`\bpv\b`, "getcurrent", "the human", "stateCode", "feed=", "link scrape",
  "unverified", "conditional", "never exposed", "user-agent", "surfaceable", "explicit cap", "in code", "write time", "monetization", "resale", "requests?/", "cursor", "registry", "chips", "query-", String.raw`\bCLI\b`, "TLS", "pytrends", "workup",
].join("|"), "i");

/** Split into statements, never inside brackets and never at "U.S.". */
function statements(text: string): string[] {
  const out: string[] = [];
  let depth = 0, from = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === "(") depth++;
    else if (c === ")") depth = Math.max(0, depth - 1);
    if (depth > 0) continue;
    const sentence = c === "." && text[i + 1] === " " && !/[A-Z]/.test(text[i - 1] ?? "");
    const dash = (c === "—" || c === "–") && text[i - 1] === " " && text[i + 1] === " ";
    if (c === ";" || sentence || dash) { out.push(text.slice(from, i)); from = i + 1; }
  }
  out.push(text.slice(from));
  return out;
}

const tidy = (s: string): string => {
  const t = s.replace(/\([^()]*\)/g, (m) => (WORKING_NOTE.test(m) || m === "(fixture)" ? "" : m))
    .replace(/\s+/g, " ").replace(/\s+([,.)])/g, "$1").trim().replace(/[,:.]$/, "");
  return WORKING_NOTE.test(t) ? "" : t;
};
const sentenceCase = (s: string): string => (/^[a-z][a-z]/.test(s) && !/^\S+\.\w/.test(s) ? s.charAt(0).toUpperCase() + s.slice(1) : s);

/** The first statement of a field, which says what it is, or "" when that is
 *  itself a working note. The page leaves an empty line out. */
export const plainField = (text: string | null | undefined): string => sentenceCase(tidy(statements(text ?? "")[0]));

/** How often the source updates. */
export const plainCadence = (text: string | null | undefined): string => plainField(text).replace(/\bpoll(s)?\b/g, "check$1");

/** The terms, in the manifest's own words: every statement without a working
 *  note is kept, so a condition is never cut off a permission. */
export function plainTerms(text: string | null | undefined): string {
  const parts = statements(text ?? "").map(tidy).filter((x) => x.length > 0);
  return sentenceCase(parts.join("; "));
}

/** How old a file is, in words. */
export function fileAge(h: number | null): string {
  if (h === null) return "no file yet";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min ago`;
  if (h < 48) return `${Math.round(h)} h ago`;
  return `${Math.round(h / 24)} days ago`;
}

/** Why a source has the state it has. `status` is the freshness table's word;
 *  null means that the source is not on that table. */
export function stateWords(status: string | null | undefined, health: string, ageH: number | null): string {
  if (ageH === null || health === "no-data") return "We hold no file from this source yet.";
  const age = `The newest file is from ${fileAge(ageH)}`;
  switch (status) {
    case "fresh": return `${age}, which is on time.`;
    case "late": return `${age}. That is later than expected.`;
    case "stale": return `${age}. That is far later than expected.`;
    case "event": return `${age}. This source only writes when something happens, so its age is not judged.`;
    case "session": return `${age}. This source is updated by hand from time to time, so its age is not judged.`;
    case "off": return `${age}. The source is out of season.`;
    case "idle": return `${age}. The server has not asked for this source since it restarted.`;
    default: return health === "stale" ? `${age}. That is later than expected.` : `${age}.`;
  }
}

/** What each filter holds. Shown under the list. */
export const STATE_GLOSSARY =
  "On time, late and stale are judged against how often each source normally updates. "
  + "Not judged means that the source writes only when something happens, is updated by hand, or is out of season. "
  + "No data means that we hold no file from it yet. "
  + "The record count is for the newest file. The size and the number of files are for everything we hold.";

const STREAM_NAMES: Record<string, string> = {
  aircraft: "Aircraft positions",
  sky: "Recorded flights, day by day",
  aircraft_tracked: "Tracked aircraft",
  aircraftspine: "US aircraft register",
  airport_wx: "Airport weather",
  airquality: "Air quality",
  apiusage: "API use",
  appstore: "App Store charts",
  buoys: "Ocean buoys",
  cboevix: "Volatility indexes",
  cbpborderwait: "Border waiting times",
  censusimports: "US imports by port",
  cftccot: "Commodity futures positions",
  cftctff: "Financial futures positions",
  chokepoints: "Ship chokepoints",
  clinical_trials: "Clinical trials",
  cot: "Futures positions, history",
  cpcdegreedays: "Heating and cooling days",
  cropconditions: "Crop conditions",
  drought: "Drought monitor",
  dtccswaps: "Equity swaps",
  earnings8k: "Earnings releases",
  earthquakes: "Earthquakes",
  eiaweekly: "Weekly US oil and gas stocks",
  epacamd: "Power plant output",
  eudayaheadprices: "European power prices",
  eugenmix: "European power sources",
  euload: "European power demand",
  eumacro: "European economy",
  faastatus: "FAA airport delays",
  fda: "FDA approvals and meetings",
  fdicfailures: "Bank failures",
  filings: "Insider trades",
  filings13f: "Large investors' holdings",
  filings_10kq: "Annual and quarterly reports",
  finrablocks: "Block trades in private venues",
  finramonthly: "Private venue trading, monthly",
  finrashortinterest: "Short interest",
  finrashortvol: "Daily short sales",
  finrashortvolotc: "Daily short sales, over the counter",
  finrathreshold: "Lasting delivery failures",
  finraweekly: "Private venue trading, weekly",
  fireperimeters: "Wildfire outlines",
  fires: "Fire detections",
  flight_events: "Flight events",
  flight_plan_versions: "Filed flight plans",
  flightrestrictions: "Flight restrictions",
  fmcsaoos: "Trucking companies ordered off the road",
  fredmacro: "US economy",
  gdelt: "News events near facilities",
  gem: "Global Energy Monitor sites",
  github_activity: "GitHub activity",
  gnss_cells_hourly: "GPS trouble, hourly",
  griddemand: "US power demand",
  gridgeneration: "US power sources",
  gridvision: "Texas power lines",
  gtrends: "Google search interest",
  jodi: "World oil stocks",
  nhtsacomplaints: "Car complaints",
  nrcreactorstatus: "US nuclear reactors",
  nwsalerts: "Weather warnings",
  occvolume: "Options volume",
  optionchains: "Option prices",
  pipeline_health: "Our own health checks",
  railep724: "Rail traffic",
  satellites: "Satellite orbits",
  secftd: "Failed stock deliveries",
  secmidas: "How stocks trade",
  sentinel1chips: "Radar images of oil tanks",
  sentinel1readings: "Oil tank readings from radar",
  sentinel2: "Oil tank readings from images",
  sentinel2chips: "Satellite images of oil tanks",
  sentinel2sitechips: "Satellite images of facilities",
  sentinel2v2: "Oil tank readings, second method",
  settlementstress: "Settlement stress",
  spaceweather: "Space weather",
  squeeze_gex: "Dealer gamma",
  tide_gauges: "Tide gauges",
  trains: "Train positions",
  treasuryauctions: "Treasury auctions",
  treasurydts: "Treasury daily cash",
  uncomtrade: "US trade by partner",
  usaspending: "Government contracts",
  usgswater: "River levels",
  usgswater_national: "River levels, all of the US",
  vessels: "Ship positions",
  volcanoes: "Volcanoes",
  waitlist: "Sign-ups for updates",
  wikiattention: "Wikipedia page views",
  xbrlframes: "Company accounts",
};

/** A source's name. One nobody named yet shows its id as words. */
export const streamName = (id: string): string => STREAM_NAMES[id] ?? sentenceCase(id.replace(/[_-]+/g, " "));
export const hasStreamName = (id: string): boolean => id in STREAM_NAMES;
