// The map's fleet tool: what the list says and which planes the map keeps. Pure, no page, no map.
// Reading the recordings, the filed flights and the airports' names is planeapp/myFleet.ts, which the
// plane page already uses, so both pages say the same about one plane.
import { ago } from "@/planeapp/parts";
import { list, record } from "@/planeapp/api";
import { legWords, myFleet, openTrip, portLabel, type Filed, type Leg, type MyPlane } from "@/planeapp/myFleet";
import { typeInfo } from "@/lib/air/planeIdentity";

export interface FleetAnswer { planes: unknown[]; cap: number; trackedAllDay: boolean }
export function readFleet(answer: unknown): FleetAnswer {
  const a = record(answer);
  return { planes: list(a.planes), cap: typeof a.cap === "number" ? a.cap : 20, trackedAllDay: a.tracked_all_day === true };
}

/** the account's saved list with where each plane is, and its past flights once they are in */
export function fleetPlanes(answer: FleetAnswer, history: unknown): MyPlane[] {
  const past = new Map(list(record(history).aircraft).map((x) => [String(record(x).tail ?? ""), record(x)]));
  const aircraft = answer.planes.map((x) => {
    const p = record(x), h = past.get(String(p.reg ?? "")) ?? {};
    return { tail: p.reg, hex: p.hex ?? h.hex, type: p.type ?? h.type, live: p.live, flights: h.flights };
  });
  return myFleet({ planes: answer.planes }, { aircraft }, () => "") ?? [];
}

const AT: Intl.DateTimeFormatOptions = { hour: "numeric", minute: "2-digit" };
export function whenWords(ms: number, now: number): string {
  const t = new Date(ms), n = new Date(now), time = new Intl.DateTimeFormat("en-US", AT).format(ms);
  return t.toDateString() === n.toDateString() ? time : `${new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric" }).format(ms)}, ${time}`;
}

export interface RowWords { model: string; where: string; status: string }
/** one plane's two lines. Only what was recorded, filed or heard; nothing guessed */
export function rowWords(p: MyPlane, leg: Leg | null, filed: Filed | null, now: number): RowWords {
  const t = p.type ? typeInfo(p.type) : null, model = t ? t.model ?? t.label : "";
  const last = p.flights[0], at = last?.to_airport ? portLabel(last.to_airport) : "";
  if (p.state === "air") {
    const from = openTrip(p)?.from_airport;
    return { model, where: leg ? legWords(leg) : from ? `From ${portLabel(from)}` : "Route not known yet", status: leg?.landsMs ? `In flight, lands ${whenWords(leg.landsMs, now)}` : "In flight" };
  }
  if (filed) return { model, where: `${filed.from} to ${filed.to}`, status: `Leaves ${whenWords(filed.leavesMs, now)}` };
  if (!p.hex) return { model, where: "Not found yet", status: "Check the tail number" };
  const heard = p.seenMs ? `Last heard ${ago(now - p.seenMs)}` : "Not heard yet";
  return { model, where: at ? `At ${at}` : p.state === "ground" ? "On the ground" : p.lat != null ? "At its last known place" : "No position yet", status: p.state === "ground" ? "On the ground" : heard };
}

/** "2 flying, 3 on the ground": a plane nobody hears is in neither count */
export function headWords(planes: readonly MyPlane[]): string {
  const n = (s: MyPlane["state"]) => planes.filter((p) => p.state === s).length;
  const parts = [n("air") && `${n("air")} flying`, n("ground") && `${n("ground")} on the ground`, n("quiet") && `${n("quiet")} not heard now`].filter(Boolean);
  return parts.join(", ");
}

/** the box round every plane with a place, the short way round the world. null: none has one */
export function fleetBounds(planes: readonly Pick<MyPlane, "lat" | "lon">[]): [[number, number], [number, number]] | null {
  const at = planes.filter((p): p is { lat: number; lon: number } => p.lat != null && p.lon != null);
  if (!at.length) return null;
  const lats = at.map((p) => p.lat), lons = at.map((p) => p.lon).sort((a, b) => a - b);
  // the widest empty stretch is left outside
  let gap = lons[0] + 360 - lons[lons.length - 1], west = lons[0], east = lons[lons.length - 1];
  for (let i = 1; i < lons.length; i++) if (lons[i] - lons[i - 1] > gap) { gap = lons[i] - lons[i - 1]; west = lons[i]; east = lons[i - 1] + 360; }
  return [[west, Math.min(...lats)], [east, Math.max(...lats)]];
}

/** the feed's answer with the fleet's planes alone in it. The same object when nothing is hidden */
export function onlyFleet<T>(data: T, hexes: ReadonlySet<string> | null): T {
  const rows = (data as { aircraft?: { icao24?: unknown }[] } | null)?.aircraft;
  return !hexes || !Array.isArray(rows) ? data : { ...data, aircraft: rows.filter((r) => hexes.has(String(r.icao24 ?? "").toLowerCase())) };
}
