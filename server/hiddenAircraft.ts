// hiddenAircraft.ts: an aircraft on the FAA's private-aircraft list is not here (2026-12-29).
//
// industryLadd.ts holds the list and quotes the clause. This file is the one rule every
// reader uses: live rows, tracks, recorded flights, search, cards, airport boards, filed
// plans, the API. It does not matter which receiver or feed a row came from, or who asks:
// nothing a visitor, an account or an API key can reach ever holds such an aircraft.
//
// THE OWNER'S OWN VIEW (ownerPlaneView.ts) does not loosen this rule. What is taken out of
// a batch goes past every store here to a holder of its own, which only the owner's own
// routes read. So no cache, link, export or other account can carry one out of that view.
//
// AS IF NEVER HEARD. The list itself is controlled information, so an answer must not say
// that an aircraft is on it. A hidden aircraft gets the same answer as one nobody ever
// received: rows are dropped where they are read, before anything is built from them.
//
// WHERE. Rows are dropped as they come in (aircraftTiling.ts mapPointAircraft,
// openskyGlobal.ts, aircraftFixBus.ts, trackedPlanes.ts), so nothing new is kept, and again
// where recorded data is read (datacoreArchive.ts streamJsonlLines and the readers with
// their own loop), because a list also covers what was recorded before it.
import path from "path";
import { industryLadd, type AircraftIds } from "./industryLadd";
import { laddRegistry } from "./laddRegistry";

/** May nothing be shown for this aircraft? `atSec` = the time of a past record. */
export function isHidden(ids: AircraftIds, atSec: number | null = null): boolean {
  const l = industryLadd();
  if (l.lists(ids, atSec)) return true;
  // a list was put in place and nothing of it can be read: what receivers' own database marks is hidden
  return l.lost() && laddRegistry().isLadd(ids.hex, ids.callsign);
}

/** is there anything to hide? A reader may skip its check while there is not. */
export const nothingHidden = (): boolean => { const l = industryLadd(); return l.empty() && !l.lost(); };

interface LiveRow { icao24?: string | null; callsign?: string | null; registration?: string | null }
export const rowHidden = (a: LiveRow, atSec: number | null = null): boolean => isHidden({ hex: a.icao24, callsign: a.callsign, registration: a.registration }, atSec);

const WITHHELD: unique symbol = Symbol("withheldRows");
/** Live rows without the hidden ones; the same array when there is nothing to take out.
 *  What was taken out rides on the new array under a symbol, for the fix bus alone
 *  (withheldRows): it is in no JSON, and any copy or filter of the array leaves it behind. */
export function shownRows<T extends LiveRow>(rows: T[]): T[] {
  if (nothingHidden()) return rows;
  const out: T[] = [], gone: T[] = [];
  for (const r of rows) (rowHidden(r) ? gone : out).push(r);
  if (!gone.length) return rows;
  Object.defineProperty(out, WITHHELD, { value: gone.concat(withheldRows(rows)), enumerable: false });
  return out;
}
export const withheldRows = <T extends LiveRow>(rows: T[]): T[] => (rows as T[] & { [WITHHELD]?: T[] })[WITHHELD] ?? [];

/** `into.push(...more)` that keeps what was taken out of `more` */
export function addShown<T extends LiveRow>(into: T[], more: T[]): void {
  into.push(...more);
  const gone = withheldRows(more);
  if (!gone.length) return;
  const had = withheldRows(into);
  if (had.length) had.push(...gone);
  else Object.defineProperty(into, WITHHELD, { value: gone.slice(), enumerable: false });
}

// ── recorded lines ─────────────────────────────────────────────────────────
/** archive directories whose lines are about one aircraft each */
export const AIRCRAFT_STREAMS: ReadonlySet<string> = new Set(["aircraft", "aircraft_tracks", "aircraft_tracked", "flight_events", "flight_plan_versions", "airport_arrivals"]);

/** Does this file hold one-aircraft lines? By the directories it is in: a day file kept
 *  from R2 is under its stream's name too. */
export function isAircraftFile(fp: string): boolean {
  return path.dirname(fp).split(/[\\/]/).some((d) => AIRCRAFT_STREAMS.has(d)) || /(?:^|[\\/_-])aircraft[\\/_-]/.test(fp);
}

const HEX = /"(?:i|hex|icao24)":"(~?[0-9a-fA-F]{6})"/;
const REG = /"(?:rg|reg|registration)":"([^"\\]{2,12})"/;
const CALL = /"(?:c|cs|callsign)":"([^"\\]{2,12})"/;
const TIME = /"t":(\d{9,13})/;

/** For one file: true = this line may be read. Null = there is nothing to hide.
 *  Once a line of an address is hidden the rest of that address in the file is too: later
 *  lines may only hold what changed since the ones left out. */
export function lineFilter(): ((line: string) => boolean) | null {
  if (nothingHidden()) return null;
  const gone = new Set<string>();
  return (line) => {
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
/** When another list comes into force: drop what was built under the old one. Every cache
 *  or store that holds aircraft for longer than a request registers here. */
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
