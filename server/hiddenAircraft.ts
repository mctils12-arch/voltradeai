// hiddenAircraft.ts: what may be shown of an aircraft on the FAA's private-aircraft list (2026-12-29).
//
// industryLadd.ts holds the list and quotes the clause. This file is the one rule every reader
// uses, and it goes BY SOURCE, value by value:
//   - what public receivers heard (RECEIVERS below) is shown to everybody, a listed aircraft's too;
//   - what came from the FAA's feeds, and what was worked out from it (filed plans, routes, times,
//     position reports, events against a plan), is not shown for a listed aircraft;
//   - a value whose source is not known counts as the FAA's.
//
// AS IF THERE WERE NONE. The list itself is controlled information, so an answer must not say that
// an aircraft is on it. Its filed plan answers like a plan nobody filed.
//
// WHERE. Dropped as it comes in (aircraftFixBus.ts, swimSfdps.ts), so nothing new is kept, and again
// where something kept is read (lineFilter, planHidden in filedPlanPrivacy.ts), because a list also
// covers what was recorded before it. The receivers' archive takes no other source's rows at all
// (datacoreArchive.ts), so tracks, saved days, searches and exports made from it are the receivers'.
//
// THE OWNER'S OWN SWITCH (ownerPlaneView.ts) does not loosen this rule: what is dropped goes past
// every store here to a holder of its own.
import path from "path";
import { industryLadd, type AircraftIds } from "./industryLadd";
import { laddRegistry } from "./laddRegistry";

/** The networks of public receivers, by the name each row carries. A new source belongs here only
 *  when receivers of its own heard what it sends; hiddenAircraft.test.ts asks about each one. */
export const RECEIVERS: ReadonlySet<string> = new Set(["adsblol", "airplaneslive", "adsbfi", "flyitalyadsb", "opensky", "adsbexchange"]);
export const fromReceivers = (src: string | null | undefined): boolean => !!src && RECEIVERS.has(src);

/** Is this aircraft on the list? `atSec` = the time of a past record. For values that are the FAA's
 *  or of no known source; what a receiver heard is not asked about (partHidden). */
export function isHidden(ids: AircraftIds, atSec: number | null = null): boolean {
  const l = industryLadd();
  if (l.lists(ids, atSec)) return true;
  // a list was put in place and nothing of it can be read: what receivers' own database marks is hidden
  return l.lost() && laddRegistry().isLadd(ids.hex, ids.callsign);
}

/** is there anything to hide? A reader may skip its check while there is not. */
export const nothingHidden = (): boolean => { const l = industryLadd(); return l.empty() && !l.lost(); };

/** May this value, from this source, not be shown for this aircraft? */
export const partHidden = (src: string | null | undefined, ids: AircraftIds, atSec: number | null = null): boolean => !fromReceivers(src) && isHidden(ids, atSec);

interface LiveRow { icao24?: string | null; callsign?: string | null; registration?: string | null; provider?: string | null }
/** A batch of live rows, parted: what may go to everybody, and what may not. */
export function partRows<T extends LiveRow>(rows: T[], provider: string | null | undefined): { shown: T[]; gone: T[] } {
  if (nothingHidden() || rows.every((r) => fromReceivers(r.provider ?? provider))) return { shown: rows, gone: [] };
  const shown: T[] = [], gone: T[] = [];
  for (const r of rows) (partHidden(r.provider ?? provider, { hex: r.icao24, callsign: r.callsign, registration: r.registration }) ? gone : shown).push(r);
  return { shown, gone };
}

// ── recorded lines ─────────────────────────────────────────────────────────
const PV = /"pv":"([^"\\]+)"/, PV_ALL = /"pv":\[([^\]]+)\]/, EVENT_SRC = /"src":"([A-Z_]+)"/;
const fixHeard = (l: string): boolean => { const pv = PV.exec(l)?.[1]; return pv ? fromReceivers(pv) : l.includes('"ft":1'); };
/** archive directories whose lines are about one aircraft each, and where a line says its source */
const STREAMS: Readonly<Record<string, (line: string) => boolean>> = {
  // `pv` = the network that sent the fix. `ft` without it = an adsb.lol day trace, the one kind of
  // line that was written without its name (trackedPlanes.ts, until 2026-12-29)
  aircraft: fixHeard,
  aircraft_tracked: fixHeard,
  // a day's summary names every network it was made from, or none
  aircraft_tracks: (l) => { const all = PV_ALL.exec(l)?.[1]; return !!all && all.split(",").every((x) => fromReceivers(x.replace(/"/g, ""))); },
  // an event against a filed plan says where the plan went
  flight_events: (l) => { const src = EVENT_SRC.exec(l)?.[1]; return (src === "ROUTE_DB_PREDICTED" || src === "HISTORY_PREDICTED") && !l.includes('"PLAN_AMENDED"'); },
  flight_plan_versions: () => false,
};
const streamOf = (fp: string): string | null => path.dirname(fp).split(/[\\/]/).filter((d) => Object.prototype.hasOwnProperty.call(STREAMS, d)).pop() ?? null;

const HEX = /"(?:i|hex|icao24)":"(~?[0-9a-fA-F]{6})"/;
const REG = /"(?:rg|reg|registration)":"([^"\\]{2,12})"/;
const CALL = /"(?:c|cs|callsign)":"([^"\\]{2,12})"/;
const TIME = /"t":(\d{9,13})/;

/** For one archive file: true = this line may be read. Null = every line may.
 *  Once a line of an address is hidden the rest of that address in the file that names no receiver
 *  is too: later lines may only hold what changed since the ones left out. */
export function lineFilter(fp: string): ((line: string) => boolean) | null {
  const stream = streamOf(fp);
  if (!stream || nothingHidden()) return null;
  const heard = STREAMS[stream], gone = new Set<string>();
  return (line) => {
    if (heard(line)) return true;
    const hex = HEX.exec(line)?.[1]?.toLowerCase() ?? null;
    if (hex && gone.has(hex)) return false;
    const registration = REG.exec(line)?.[1] ?? null, callsign = CALL.exec(line)?.[1] ?? null;
    if (!hex && !registration && !callsign) return true;
    const t = TIME.exec(line)?.[1];
    const at = t ? (t.length > 10 ? Number(t) / 1000 : Number(t)) : null;
    if (!isHidden({ hex, registration, callsign }, at)) return true;
    if (hex) gone.add(hex);
    return false;
  };
}

// ── answers built before a list came into force ────────────────────────────
const holders = new Set<() => void>();
let wired: unknown = null;
/** When another list comes into force: drop what was built under the old one. Every cache or store
 *  that holds the FAA's values for longer than a request registers here. */
export function onHiddenChange(fn: () => void): () => void {
  holders.add(fn);
  const l = industryLadd();
  if (wired !== l) { wired = l; l.onChange(() => { holders.forEach((h) => { try { h(); } catch (e: unknown) { console.error("[hidden-aircraft] clear:", e instanceof Error ? e.message : "failed"); } }); }); }
  return () => { holders.delete(fn); };
}
/** the usual case: caches that are simply emptied */
export const clearOnHiddenChange = (...caches: Array<{ clear(): void }>): void => { onHiddenChange(() => caches.forEach((c) => c.clear())); };

/** For a cache key: another list, another key. */
export const hiddenVersion = (): number => { const l = industryLadd(); return l.empty() ? 0 : l.generation; };
