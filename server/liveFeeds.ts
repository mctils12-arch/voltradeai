// liveFeeds.ts - the "feed" rows of the ONE freshness table (freshnessTable.ts):
// every live map layer that no archive, dataset or FAA cycle judges.
//
// WHY (owner, 2026-12-29: "that's what I want for every data piece that we add ...
// how are you going to know if the data is still working? You need to know that on
// the back end too"). 53 of 304 layers were listed as "served live, no record yet"
// or "fetched by the browser" and never judged. One of them, NASA's MODIS flood
// picture, had ended for good on 2026-12-16 and nothing said so.
//
// A FEED states two things and its row is the WORSE of the two:
//   the read   when we last got a good answer, against how often we ask
//   the data   how old the newest record in that answer is, against how often
//              the provider makes a new one (left out where it gives no time)
// Both by the table's own rule: fresh <= 2x, late <= 5x, stale beyond.
//
// WHO READS IT (`how`):
//   poll    the server asks on a timer
//   asked   the server asks while someone has the layer on; feedChecks.ts asks a
//           small question in between, so an unused layer is still known to work
//   built   the server works it out from its own archives
//   checked the browser reads the provider itself; feedChecks.ts asks the provider
//           one small question on a timer (a header, or a short listing)
//   page    the provider refuses this server (CelesTrak): the page says what it got
//
// PURE: facts in, rows out. feedChecks.ts does the asking.
import type { FreshRow, FreshStatus } from "../shared/freshnessTypes";
import { servingErrorText } from "./servingStats";

const HOUR = 3_600_000;
const DAY = 24;

/** One source of a feed that has several, each with its own pace. */
export interface FeedPart { name: string; dataMs: number | null; everyH: number }

/** What is known about a feed right now. */
export interface FeedFact {
  /** the last good answer; null = none known */
  okMs: number | null;
  /** the newest record's own time; null or absent = the provider gives none */
  dataMs?: number | null;
  /** why the last try failed; null after a good one */
  error?: string | null;
  /** the last try, good or bad (page feeds: whether anyone still looks) */
  triedMs?: number | null;
  parts?: readonly FeedPart[];
}

export interface FeedSpec {
  label: string;
  how: "poll" | "asked" | "built" | "checked" | "page";
  /** longest normal gap between two good answers, hours */
  readEveryH: number;
  /** longest normal age of the newest record when all is well, hours; absent = no time given, or the parts say */
  dataEveryH?: number;
  /** a closed set that never gets newer: only the read is judged */
  fixed?: string;
  /** how long after a start "nothing yet" is normal, hours (default 1) */
  graceH?: number;
}

const camera = (label: string): FeedSpec => ({ label: `${label} cameras`, how: "asked", readEveryH: DAY, dataEveryH: DAY });
const nasa = (label: string, dataEveryH: number): FeedSpec => ({ label, how: "checked", readEveryH: 3, dataEveryH });

/** Every feed, by its layer id. The ratchet in layerContract.test.ts requires one
 *  for each layer whose row is `feed:<id>`, and liveFeedSources.test.ts requires a
 *  wired source for each. */
export const FEEDS: Readonly<Record<string, FeedSpec>> = {
  // read by the browser
  weather: { label: "US weather radar (NOAA nowCOAST)", how: "checked", readEveryH: 0.5, dataEveryH: 0.5 },
  clouds_3d: { label: "3D clouds (NOAA satellites, radar and model)", how: "checked", readEveryH: 1 },
  nightlights: nasa("Night lights (NASA)", 2 * DAY),
  aerosol: nasa("Aerosol (NASA)", 2 * DAY),
  vegetation: nasa("Vegetation (NASA)", 5 * DAY),
  soilmoisture: nasa("Soil moisture (NASA)", 5 * DAY),
  no2: nasa("Nitrogen dioxide (NASA)", 2 * DAY),
  so2: nasa("Sulfur dioxide (NASA)", 2 * DAY),
  floods: nasa("Flood and water extent (NASA)", 2 * DAY),
  sst: nasa("Sea surface temperature (NASA)", 2 * DAY),
  firetemp: { label: "Fire heat (GOES-East, NASA)", how: "checked", readEveryH: 1, dataEveryH: 2 },
  biomass: { label: "Biomass density (NASA)", how: "checked", readEveryH: DAY, fixed: "April 2019 to March 2023" },
  surfacewater: { label: "Surface water (EC JRC)", how: "checked", readEveryH: DAY, fixed: "1984 to 2021" },
  forest: { label: "Forest cover (EC JRC)", how: "checked", readEveryH: DAY, fixed: "2020" },
  floodzones: { label: "Flood zones (FEMA)", how: "checked", readEveryH: 6, dataEveryH: 21 * DAY },
  orbital_sats: { label: "Satellites (CelesTrak)", how: "checked", readEveryH: 3, dataEveryH: 8 },
  space_junk: { label: "Space junk (CelesTrak)", how: "page", readEveryH: DAY, dataEveryH: 2 * DAY },
  // read by the server
  weather_temp: { label: "Temperature (OpenWeatherMap)", how: "asked", readEveryH: 1 },
  weather_wind: { label: "Wind (OpenWeatherMap)", how: "asked", readEveryH: 1 },
  superfund: { label: "Superfund sites (EPA)", how: "poll", readEveryH: 7 * DAY },
  waterviolators: { label: "Water violators (EPA)", how: "poll", readEveryH: 7 * DAY },
  radiation: { label: "Radiation monitors", how: "poll", readEveryH: 3 },
  meteors: { label: "Large meteors (NASA/JPL)", how: "poll", readEveryH: 6 },
  storm_reports: { label: "Storm reports (NOAA)", how: "poll", readEveryH: 0.25 },
  hurricanes: { label: "Hurricanes (NOAA)", how: "poll", readEveryH: 0.25 },
  airport_wx: { label: "Airport weather (NOAA)", how: "poll", readEveryH: 0.25, dataEveryH: 0.5 },
  tide_gauges: { label: "Tide gauges (NOAA)", how: "poll", readEveryH: 1, dataEveryH: 1 },
  air_monitors: { label: "Air monitors (EPA AirNow)", how: "poll", readEveryH: 1, dataEveryH: 2 },
  snow_depth: { label: "Snow depth (USDA)", how: "poll", readEveryH: 1 },
  radiation_belts: { label: "Radiation belts (NOAA)", how: "asked", readEveryH: 6 },
  fire_perimeters: { label: "Fire outlines (NIFC)", how: "asked", readEveryH: 6 },
  lightning: { label: "Lightning (NOAA GOES)", how: "asked", readEveryH: 1 },
  ocean_salinity: { label: "Ocean salinity (NASA and NOAA)", how: "asked", readEveryH: 12 },
  cameras_caltrans: camera("California"),
  cameras_wsdot: camera("Washington"),
  cameras_iowadot: camera("Iowa"),
  cameras_ncdot: camera("North Carolina"),
  cameras_ohgo: camera("Ohio"),
  cameras_ga511: camera("Georgia"),
  cameras_az511: camera("Arizona"),
  cameras_nv511: camera("Nevada"),
  cameras_id511: camera("Idaho"),
  cameras_udot511: camera("Utah"),
  cameras_usgs_ashcam: camera("USGS volcano"),
  cameras_ndbc_buoycam: camera("NOAA buoy"),
  cameras_nps_yellowstone: camera("Yellowstone"),
  cameras_usgs_rivers: camera("USGS river"),
  cameras_digitraffic_fi: camera("Finland"),
  cameras_drivebc: camera("British Columbia"),
  // worked out by the server from its own archives
  fleet_utilization: { label: "Fleet utilization", how: "built", readEveryH: DAY, graceH: 7 },
  // a restart in the middle of their long fold holds the next one back for up to 6 h (crashSafeRefresh.ts)
  shadowstats: { label: "Shadow fleet", how: "built", readEveryH: 3.5, graceH: 7 },
  portdwell: { label: "Port dwell", how: "built", readEveryH: 3.5, graceH: 7 },
  graph: { label: "Everything Graph", how: "built", readEveryH: 0.5 },
};

export const PAGE_FEEDS: readonly string[] = Object.keys(FEEDS).filter((k) => FEEDS[k].how === "page");

const round1 = (x: number): number => Math.round(x * 10) / 10;
const RANK: Record<string, number> = { fresh: 0, late: 1, stale: 2, dead: 3 };
/** The table's rule (freshnessTable.ts cadenceStatus), kept here so the two modules do not import each other;
 *  liveFeeds.test.ts holds them to the same answers. */
export function feedAgeStatus(ageH: number, everyH: number): FreshStatus {
  return ageH <= 2 * everyH ? "fresh" : ageH <= 5 * everyH ? "late" : "stale";
}

const utc = (ms: number): string => `${new Date(ms).toISOString().slice(0, 16).replace("T", " ")} UTC`;
const HOW: Record<FeedSpec["how"], string> = {
  poll: "asked by our server on a timer", asked: "asked by our server while someone has the layer on, and checked in between",
  built: "worked out by our server from its own records", checked: "read by the browser, and checked by our server",
  page: "read by the browser, which tells our server what it got (the source refuses our server)",
};

/** One feed's row. Never "fresh" without a good answer to point to. */
export function feedRow(id: string, spec: FeedSpec, fact: FeedFact | null | undefined, nowMs: number, bootMs: number): FreshRow {
  const base = { id: `feed:${id}`, group: "feed" as const, label: spec.label };
  const why = fact?.error ? `; the last try failed: ${servingErrorText(fact.error)}` : "";
  if (!fact) return { ...base, newest: null, cadence_h: spec.readEveryH, age_h: null, status: "dead", note: "nothing says how this feed is doing (no source wired)" };
  if (spec.how === "page") {
    // nobody has opened the layer: that says nothing about the source
    const seen = Math.max(fact.triedMs ?? 0, fact.okMs ?? 0);
    if (!seen || nowMs - seen > 2 * spec.readEveryH * HOUR) {
      return { ...base, newest: fact.dataMs != null ? new Date(fact.dataMs).toISOString() : null, cadence_h: spec.readEveryH, age_h: fact.dataMs != null ? round1((nowMs - fact.dataMs) / HOUR) : null,
        status: "idle", note: `${HOW.page}; ${seen ? `nobody has had it on since ${utc(seen)}` : "nobody has had it on yet"}, so it can't be judged until someone does` };
    }
  }
  if (fact.okMs == null) {
    const up = (nowMs - bootMs) / HOUR, waiting = up <= (spec.graceH ?? 1);
    return { ...base, newest: null, cadence_h: spec.readEveryH, age_h: null, status: waiting ? "idle" : "dead",
      note: `${HOW[spec.how]}; ${waiting ? `first answer still to come, the server started ${utc(bootMs)}` : `no answer since the server started ${utc(bootMs)}`}${why}` };
  }
  // future-dated records (a map revision that takes effect tomorrow) count as now
  const age = (ms: number): number => Math.max(0, round1((nowMs - ms) / HOUR));
  // a page feed's records are judged as they were when the page read them
  const dataNow = spec.how === "page" ? fact.okMs : nowMs;
  const readAge = age(fact.okMs);
  let worst: { status: FreshStatus; ms: number | null; every: number; what: string } =
    { status: feedAgeStatus(readAge, spec.readEveryH), ms: null, every: spec.readEveryH, what: "" };
  const parts: FeedPart[] = fact.parts?.length ? [...fact.parts]
    : fact.dataMs != null && spec.dataEveryH ? [{ name: "", dataMs: fact.dataMs, everyH: spec.dataEveryH }] : [];
  let shown: { ms: number; every: number } | null = null;
  for (const p of parts) {
    const status: FreshStatus = p.dataMs == null ? "dead" : feedAgeStatus(Math.max(0, (dataNow - p.dataMs) / HOUR), p.everyH);
    if (p.dataMs != null && (!shown || p.dataMs > shown.ms)) shown = { ms: p.dataMs, every: p.everyH };
    if (RANK[status] > RANK[worst.status]) worst = { status, ms: p.dataMs, every: p.everyH, what: p.name };
  }
  const newestMs = worst.ms ?? shown?.ms ?? fact.dataMs ?? fact.okMs;
  const partText = parts.filter((p) => p.name).map((p) => `${p.name} ${p.dataMs == null ? "nothing" : utc(p.dataMs)}`).join(", ");
  const dataText = spec.fixed ? `a finished set (${spec.fixed}) that gets no newer`
    : partText ? `newest: ${partText}` : parts.length || fact.dataMs != null ? `newest record ${utc(fact.dataMs ?? newestMs)}` : "the source gives its records no time";
  return {
    ...base,
    newest: new Date(Math.min(newestMs, nowMs)).toISOString(),
    cadence_h: worst.ms != null ? worst.every : shown && worst.status === "fresh" ? shown.every : spec.readEveryH,
    // a finished set has no age worth showing; its note says what it covers
    age_h: spec.fixed && worst.status === "fresh" ? null : worst.status !== "fresh" && worst.ms == null ? readAge : age(newestMs),
    status: worst.status,
    note: `${worst.status !== "fresh" ? `${worst.ms != null || worst.what ? `${worst.what || "the source"} has sent nothing new${worst.ms != null ? ` since ${utc(worst.ms)}` : ""}` : `no good answer since ${utc(fact.okMs)}`}; ` : ""}${dataText}; last good answer ${utc(fact.okMs)}; ${HOW[spec.how]}${why}`,
  };
}

// ── the wired sources ─────────────────────────────────────────────────────────
type Source = () => FeedFact | null;
const sources = new Map<string, Source>();
const savedChecks: { read: (id: string) => FeedFact | null } = { read: () => null };
/** A layer's module (or routes.ts, for state that lives there) says how its feed is doing. */
export function setFeedSource(id: string, fn: Source | null): void {
  if (fn) sources.set(id, fn); else sources.delete(id);
}
/** feedChecks.ts: what the small checks and the pages last found. */
export function setFeedCheckStore(read: (id: string) => FeedFact | null): void { savedChecks.read = read; }
export function wiredFeeds(): string[] { return [...sources.keys()]; }

/** Two witnesses of one feed: the later good answer, and the error of the later try. */
export function mergeFacts(a: FeedFact | null, b: FeedFact | null): FeedFact | null {
  if (!a || !b) return a ?? b;
  const [late, early] = (b.okMs ?? 0) > (a.okMs ?? 0) ? [b, a] : [a, b];
  const tried = (f: FeedFact): number => Math.max(f.triedMs ?? 0, f.okMs ?? 0);
  const last = tried(early) > tried(late) ? early : late;
  const dataMs = Math.max(late.dataMs ?? 0, early.dataMs ?? 0) || null;
  return { ...late, dataMs, ...(late.parts?.length ? {} : early.parts?.length ? { parts: early.parts } : {}), error: last.error ?? null, triedMs: Math.max(tried(late), tried(early)) || null };
}

const BOOT_MS = Date.now();
/** Every feed's row, from what is already in memory: nothing here fetches or scans. */
export function liveFeedRows(nowMs = Date.now(), bootMs = BOOT_MS): FreshRow[] {
  return Object.entries(FEEDS).map(([id, spec]) => {
    let live: FeedFact | null = null, broke: string | null = null;
    try { live = sources.get(id)?.() ?? null; } catch (e) { broke = e instanceof Error ? e.message : String(e); console.error("[freshness] feed", id, broke); }
    const wired = sources.has(id);
    const fact = mergeFacts(live, savedChecks.read(id)) ?? (wired ? { okMs: null, error: broke } : null);
    return feedRow(id, spec, fact, nowMs, bootMs);
  });
}
