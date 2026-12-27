// US FLIGHTS FROM THE SWIM FEED (2026-12-27): the position reports inside the
// flight messages the site already receives for filed routes, drawn on the
// map as one more US source.
//
// WHY. Most live US aircraft come from adsb.fi, whose data may not be used on
// a site that charges. This feed's agreement has no such ban
// (providers/aircraft/usreports.ts), and its track messages, about 600 a
// second for about 5,000 flights (read live 2026-12-27), were parsed for
// their names only and their positions thrown away.
//
// THE PRIVACY RULE COMES FIRST, and every doubt hides the aircraft:
//   - no monthly private-aircraft list in place and in date: nothing at all
//     is read, held or shown (industryLadd.ts);
//   - a flight is shown only when its registration is known (from the message,
//     from its Mode S address, or from the same call sign in another source),
//     because a call sign alone cannot be checked against a listed
//     registration. The others are counted, not drawn;
//   - a listed call sign, registration or address is never shown, nor one the
//     community registry knows (laddRegistry.ts).
//
// NOT ARCHIVED, ON PURPOSE. Rows go straight into the live snapshot, not
// through the fix bus, so no archive, tracked-aircraft log or sold history
// ever holds them: an aircraft that joins the list later leaves no trail here.
//
// ONE PLANE, ONE MARK. A flight is keyed by its Mode S address like every
// other row. While another source heard it in the last OTHER_SOURCE_FRESH_MS
// that row stands; this source takes over when it goes quiet. A position the
// feed marks as coasted (the radar lost the aircraft and the computer carried
// it on) is a computed place, not a heard one, and is dropped.
//
// Heading and speed come from the feed's track velocity. Its axes are those
// of the reporting center's own flat grid, so the heading can be a few degrees
// off true north far from the middle of the center.

import { cleanIdent, industryLadd, type IndustryLadd, type IndustryLaddState } from "./industryLadd";
import type { AircraftPoint } from "./datacoreArchive";
import type { GlobalSnapshot } from "./globalSnapshot";
import { laddRegistry, type LaddRegistry } from "./laddRegistry";
import { US_REPORTS } from "./providers/aircraft/usreports";
import { detachString, setSfdpsFlightTap } from "./swimSfdps";
import { registerHeapGauge } from "./heapDiag";
import { nNumberToIcao, normalizeNNumber } from "../shared/nNumber";

/** how often held positions are put on the map */
export const PUBLISH_MS = 5_000;
/** another source's row this much older than ours or less keeps its place */
export const OTHER_SOURCE_FRESH_MS = 30_000;
/** a position older than this when it reaches us is not used */
export const MAX_REPORT_AGE_MS = 5 * 60_000;
/** ... nor one dated this far ahead of our clock */
export const MAX_REPORT_AHEAD_MS = 60_000;
export const POSITION_TTL_MS = 10 * 60_000;
export const IDENTITY_TTL_MS = 12 * 3600_000;
export const MAX_POSITIONS = 15_000;
export const MAX_IDENTITIES = 40_000;
/** no position for this long while switched on = the feed is silent */
export const SILENT_AFTER_MS = 5 * 60_000;

export interface ReportPosition {
  lat: number; lon: number;
  altFt: number | null; gsKt: number | null; trk: number | null;
  /** the feed's own time for the position, ms */
  at: number;
}
export interface ReportIdentity { hex: string | null; registration: string | null; type: string | null }

const P = "(?:[\\w.\\-]+:)?";
const RX = {
  open: new RegExp(`<${P}position\\s[^>]*\\bpositionTime\\s*=[^>]*>`),
  time: /\spositionTime\s*=\s*["']([^"']+)["']/,
  coast: /\scoastIndicator\s*=\s*["']([^"']*)["']/,
  // the track position only: <position><location><pos>, never <targetPosition><pos>
  pos: new RegExp(`<${P}position(?:\\s[^>]*)?>\\s*<${P}location(?:\\s[^>]*)?>\\s*<${P}pos(?:\\s[^>]*)?>\\s*(-?[\\d.]+)[\\s,]+(-?[\\d.]+)\\s*<`),
  altitude: new RegExp(`<${P}altitude\\s[^>]*uom\\s*=\\s*["']FEET["'][^>]*>\\s*(-?[\\d.]+)`),
  speed: new RegExp(`<${P}surveillance\\s[^>]*uom\\s*=\\s*["']KNOTS["'][^>]*>\\s*([\\d.]+)`),
  velocity: new RegExp(`<${P}trackVelocity(?:\\s[^>]*)?>\\s*<${P}x(?:\\s[^>]*)?>\\s*(-?[\\d.]+)\\s*</${P}x>\\s*<${P}y(?:\\s[^>]*)?>\\s*(-?[\\d.]+)`),
  callsign: /\saircraftIdentification\s*=\s*["']([^"']+)["']/,
  gufi: new RegExp(`<${P}gufi(?:\\s[^>]*)?>([^<]+)<`),
  description: new RegExp(`<${P}aircraftDescription\\s[^>]*>`),
  address: /\saircraftAddress\s*=\s*["']([0-9A-Fa-f]{6})["']/,
  registration: /\sregistration\s*=\s*["']([^"']+)["']/,
  type: new RegExp(`<${P}icaoModelIdentifier(?:\\s[^>]*)?>\\s*([A-Z0-9]{2,4})\\s*<`),
};
const numOr = (s: string | undefined): number | null => {
  const v = s == null ? NaN : parseFloat(s);
  return Number.isFinite(v) ? v : null;
};

/** The track position a flight message carries, or why there is none. Pure. */
export function readPosition(chunk: string): ReportPosition | "none" | "coasted" | "unreadable" {
  const open = RX.open.exec(chunk);
  if (!open) return "none";
  const coast = RX.coast.exec(open[0]);
  if (coast && !/^(false|0|)$/i.test(coast[1].trim())) return "coasted";
  const at = Date.parse(RX.time.exec(open[0])?.[1] ?? "");
  const block = chunk.slice(open.index + open[0].length);
  const pos = RX.pos.exec(block);
  const lat = numOr(pos?.[1]);
  const lon = numOr(pos?.[2]);
  if (!Number.isFinite(at) || lat == null || lon == null || Math.abs(lat) > 90 || Math.abs(lon) > 180 || (lat === 0 && lon === 0)) return "unreadable";
  const v = RX.velocity.exec(block);
  const x = numOr(v?.[1]);
  const y = numOr(v?.[2]);
  const moving = x != null && y != null && (x !== 0 || y !== 0);
  return {
    lat, lon, at,
    altFt: numOr(RX.altitude.exec(block)?.[1]),
    gsKt: numOr(RX.speed.exec(block)?.[1]) ?? (moving ? Math.hypot(x, y) : null),
    trk: moving ? (Math.atan2(x, y) * 180 / Math.PI + 360) % 360 : null,
  };
}

/** Registration, Mode S address and type, when the message describes the
 *  aircraft (flight plan and amendment messages do). Pure. */
export function readIdentity(chunk: string): ReportIdentity | null {
  const tag = RX.description.exec(chunk)?.[0];
  if (!tag) return null;
  const registration = cleanIdent(RX.registration.exec(tag)?.[1]);
  const id: ReportIdentity = {
    hex: RX.address.exec(tag)?.[1]?.toLowerCase() ?? null,
    registration: /^[A-Z0-9]{2,8}$/.test(registration) ? registration : null,
    type: RX.type.exec(chunk)?.[1] ?? null,
  };
  return id.hex || id.registration || id.type ? id : null;
}

/** lowercase hex -> N-number, for the block the US assigns; null outside it */
export function usHex(hex: string | null): boolean {
  const n = hex ? parseInt(hex, 16) : NaN;
  return n >= 0xa00001 && n <= 0xadf7c7;
}

interface Held extends ReportPosition { key: string; callsign: string | null; publishedAt: number }

export type UsReportsState = "off" | "waiting" | "on" | "silent";

export interface UsFlightReports {
  /** every flight message of the feed */
  tap(chunk: string, source: string | null, now: number): void;
  /** put the held positions on the map; returns how many rows changed */
  publish(): number;
  status(): Record<string, unknown> & { state: UsReportsState };
  stop(): void;
}

export function createUsFlightReports(o: {
  snapshot: GlobalSnapshot;
  now?: () => number;
  env?: NodeJS.ProcessEnv;
  industry?: IndustryLadd;
  ladd?: LaddRegistry;
}): UsFlightReports {
  const now = o.now ?? Date.now;
  const off = String((o.env ?? process.env).US_FLIGHT_REPORTS ?? "").trim() === "0";
  const industry = o.industry ?? industryLadd();
  const community = () => o.ladd ?? laddRegistry();
  const held = new Map<string, Held>();
  const identities = new Map<string, ReportIdentity & { at: number }>();
  const counts = {
    positions_read: 0, positions_unreadable: 0, positions_coasted: 0, positions_too_old: 0, positions_clock_ahead: 0,
  };
  let lastPositionAt: number | null = null;
  let list: IndustryLaddState = { ready: false, reason: null, published: null, entries: 0 };
  let last = { flights: 0, shown: 0, another_source_is_fresher: 0, hidden_no_registration: 0, hidden_private: 0 };

  const active = (): boolean => {
    list = industry.state();
    const on = !off && list.ready;
    if (!on && (held.size || identities.size)) { held.clear(); identities.clear(); }
    return on;
  };

  const tap = (chunk: string, _source: string | null, t: number): void => {
    if (!active()) return;
    const callsign = cleanIdent(RX.callsign.exec(chunk)?.[1]);
    const key = RX.gufi.exec(chunk)?.[1]?.trim() || callsign;
    if (!key) return;
    const id = readIdentity(chunk);
    if (id) {
      const prev = identities.get(key);
      const k = detachString(key);
      identities.delete(key);
      identities.set(k, {
        hex: id.hex ?? prev?.hex ?? null, registration: id.registration ?? prev?.registration ?? null, type: id.type ?? prev?.type ?? null, at: t,
      });
      if (identities.size > MAX_IDENTITIES) identities.delete(identities.keys().next().value as string);
    }
    const p = readPosition(chunk);
    if (p === "none") return;
    if (p === "coasted") { counts.positions_coasted++; return; }
    if (p === "unreadable") { counts.positions_unreadable++; return; }
    if (t - p.at > MAX_REPORT_AGE_MS) { counts.positions_too_old++; return; }
    if (p.at - t > MAX_REPORT_AHEAD_MS) { counts.positions_clock_ahead++; return; }
    counts.positions_read++;
    lastPositionAt = t;
    const prev = held.get(key);
    if (prev && prev.at >= p.at) return; // two centers can report one flight; the newest stands
    held.delete(key);
    held.set(prev?.key ?? detachString(key), {
      ...p, key: prev?.key ?? detachString(key), callsign: callsign || prev?.callsign || null, publishedAt: prev?.publishedAt ?? 0,
    });
    if (held.size > MAX_POSITIONS) held.delete(held.keys().next().value as string);
  };

  /** address and registration of a flight: from its own messages first, then
   *  from another source's row with the same call sign */
  const identify = (h: Held, byCallsign: Map<string, { hex: string; reg: string | null }>): ReportIdentity => {
    const own = identities.get(h.key);
    let registration = own?.registration ?? (h.callsign && normalizeNNumber(h.callsign) === h.callsign ? h.callsign : null);
    // a US registration fixes the address; the one typed in the plan can be wrong
    let hex = (registration && normalizeNNumber(registration) === registration ? nNumberToIcao(registration) : null) ?? own?.hex ?? null;
    if (!hex && h.callsign) {
      const other = byCallsign.get(h.callsign);
      if (other) { hex = other.hex; registration = registration ?? (cleanIdent(other.reg) || null); }
    }
    return { hex, registration, type: own?.type ?? null };
  };

  const publish = (): number => {
    if (!active()) { last = { flights: 0, shown: 0, another_source_is_fresher: 0, hidden_no_registration: 0, hidden_private: 0 }; return 0; }
    const t = now();
    for (const [k, h] of held) if (t - h.at > POSITION_TTL_MS) held.delete(k);
    for (const [k, i] of identities) { if (t - i.at <= IDENTITY_TTL_MS) break; identities.delete(k); }
    const byCallsign = new Map<string, { hex: string; reg: string | null }>();
    for (const r of o.snapshot.rows()) {
      if (r.src !== US_REPORTS.key && r.callsign) byCallsign.set(r.callsign.toUpperCase(), { hex: r.hex, reg: r.reg });
    }
    const n = { flights: held.size, shown: 0, another_source_is_fresher: 0, hidden_no_registration: 0, hidden_private: 0 };
    const rows: Array<AircraftPoint & { seen_at_ms: number }> = [];
    for (const h of held.values()) {
      const id = identify(h, byCallsign);
      if (industry.lists({ hex: id.hex, callsign: h.callsign, registration: id.registration }) || community().isLadd(id.hex, h.callsign)) { n.hidden_private++; continue; }
      // checkable against the list: a registration, or a US address (the list's own registrations are held as addresses too)
      if (!id.hex || !(id.registration || usHex(id.hex))) { n.hidden_no_registration++; continue; }
      const row = o.snapshot.get(id.hex);
      if (row && row.src !== US_REPORTS.key && h.at - row.seenAt <= OTHER_SOURCE_FRESH_MS) { n.another_source_is_fresher++; continue; }
      n.shown++;
      if (h.publishedAt === h.at) continue;
      h.publishedAt = h.at;
      rows.push({
        icao24: id.hex, callsign: h.callsign ?? undefined, lat: h.lat, lon: h.lon, on_ground: false,
        altitude_m: h.altFt == null ? null : h.altFt * 0.3048, velocity_ms: h.gsKt == null ? null : h.gsKt * 0.5144, heading: h.trk,
        type: id.type, registration: id.registration, seen_at_ms: Math.min(h.at, t),
      });
    }
    last = n;
    return rows.length ? o.snapshot.ingest({ provider: US_REPORTS.key, origin: "us-reports", aircraft: rows, fetchedAt: t }, t) : 0;
  };

  const guard = (where: string, f: () => void) => {
    try { f(); } catch (e: unknown) { console.error(`[us-flight-reports] ${where}:`, e instanceof Error ? e.message : String(e)); }
  };
  setSfdpsFlightTap(tap);
  registerHeapGauge("usFlightReports.held", () => ({ entries: held.size, cap: MAX_POSITIONS }));
  registerHeapGauge("usFlightReports.identities", () => ({ entries: identities.size, cap: MAX_IDENTITIES }));
  const timer = setInterval(() => guard("publish", publish), PUBLISH_MS);
  timer.unref?.();

  return {
    tap, publish,
    status: () => {
      const on = active();
      const t = now();
      const state: UsReportsState = !on ? "off" : lastPositionAt == null ? "waiting" : t - lastPositionAt > SILENT_AFTER_MS ? "silent" : "on";
      return {
        state,
        // the plain sentence a page may print: the agreement asks that users are told when the feed is out
        note: state === "off" ? `US en-route reports are off: ${off ? "switched off on the server" : list.reason ?? "no reason given"}.`
          : state === "waiting" ? "US en-route reports are on and waiting for the first position."
          : state === "silent" ? "US en-route reports are interrupted: no position has arrived for more than 5 minutes."
          : "US en-route reports are arriving. Flights on an instrument flight plan only. Not for navigation or flight safety.",
        last_position_at: lastPositionAt,
        private_list: { published: list.published, entries: list.entries },
        ...last, ...counts, identities_held: identities.size,
      };
    },
    stop: () => { clearInterval(timer); setSfdpsFlightTap(null); },
  };
}
