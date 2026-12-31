// liveFeedSources.ts - what each live layer's own module already knows about its
// feed, handed to the freshness table (liveFeeds.ts). Reads memory only.
// State that lives inside routes.ts (meteors, belts, shadow fleet, port dwell,
// cameras) is wired there; the small timed questions are feedChecks.ts.
import { airNowStatus } from "./airNowMonitors";
import { airportWxFact } from "./airportWx";
import { latestAmbientRadiation, type RadiationStation } from "./ambientRadiation";
import { tidesFact } from "./coopsTides";
import { graphBuiltAt } from "./entityGraph";
import { perimetersFact } from "./firePerimeters";
import { peekFleetSeries } from "./fleetUtilization";
import { glmFact } from "./glmLightning";
import { setFeedSource, type FeedFact, type FeedPart } from "./liveFeeds";
import { latestStorms } from "./nhcStorms";
import { snotelStatus } from "./snotelStations";
import { buildPayload as stormReports } from "./spcReports";
import { latestSuperfund } from "./superfund";
import { latestWaterViolators, waterViolatorsLastError } from "./waterViolators";

const ms = (iso: string | null | undefined): number | null => { const t = Date.parse(iso ?? ""); return Number.isFinite(t) ? t : null; };

/** How late each network's newest reading normally is, hours (we ask every 3). */
const RADIATION_NETWORKS: ReadonlyArray<{ id: RadiationStation["network"]; name: string; everyH: number }> = [
  { id: "bfs-de", name: "Germany", everyH: 6 }, { id: "stuk-fi", name: "Finland", everyH: 6 },
  { id: "hc-ca", name: "Canada", everyH: 6 }, { id: "radnet-us", name: "United States", everyH: 24 },
];
export function radiationParts(stations: readonly RadiationStation[]): FeedPart[] {
  const newest = new Map<string, number>();
  for (const s of stations) { const t = ms(s.time); if (t != null && t > (newest.get(s.network) ?? 0)) newest.set(s.network, t); }
  return RADIATION_NETWORKS.map((n) => ({ name: n.name, everyH: n.everyH, dataMs: newest.get(n.id) ?? null }));
}
let radiation: { at: number; parts: FeedPart[] } | null = null; // worked out once per read of the networks

export function wireLiveFeeds(): void {
  setFeedSource("superfund", () => ({ okMs: latestSuperfund()?.at ?? null }));
  setFeedSource("waterviolators", () => ({ okMs: latestWaterViolators()?.at ?? null, error: waterViolatorsLastError() }));
  setFeedSource("radiation", () => {
    const c = latestAmbientRadiation();
    if (!c) return { okMs: null };
    if (radiation?.at !== c.at) radiation = { at: c.at, parts: radiationParts(c.stations) };
    return { okMs: c.at, parts: radiation.parts };
  });
  setFeedSource("storm_reports", (): FeedFact => {
    const p = stormReports(), today = ms(p?.days.find((d) => d.label === "today")?.fetched_at);
    return { okMs: today, error: p?.error ?? null, parts: [{ name: "today's reports", dataMs: today, everyH: 0.25 }, { name: "outlook", dataMs: ms(p?.outlook_fetched_at), everyH: 1 }] };
  });
  setFeedSource("hurricanes", () => { const s = latestStorms(); return { okMs: ms(s?.checked_at), error: s?.ok === false ? s.error ?? "failed" : null }; });
  setFeedSource("airport_wx", airportWxFact);
  setFeedSource("tide_gauges", tidesFact);
  setFeedSource("air_monitors", () => { const s = airNowStatus(); return { okMs: ms(s.fetched_at), dataMs: ms(s.newest), error: s.last_error }; });
  setFeedSource("snow_depth", () => { const s = snotelStatus(); return { okMs: ms(s.hourly_at), error: s.last_error }; });
  setFeedSource("fire_perimeters", perimetersFact);
  setFeedSource("lightning", glmFact);
  setFeedSource("fleet_utilization", () => ({ okMs: ms(peekFleetSeries()?.as_of) }));
  setFeedSource("graph", () => ({ okMs: graphBuiltAt() }));
}
