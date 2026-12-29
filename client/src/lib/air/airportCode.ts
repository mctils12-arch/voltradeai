// One airport, two codes. The FAA's traffic feed and our landing record say
// "CLT"; weather stations and pilots say "KCLT". In the lower 48 the second is
// K and the first; everywhere else it has to be written down.
//
// Also: which airport is under a tap. An airport is only drawn while a layer
// has something to say about it, so a tap on its runways used to open nothing.
//
// Hermetic: `npx tsx --test client/src/lib/air/airportCode.test.ts`.

import type { AirportCoord } from "../faaAirports";
import type { Candidate, Pt } from "../tapPick";

type Table = Readonly<Record<string, AirportCoord>>;

/** station codes in the table's airports that are not K + the airport's code */
const STATION: Readonly<Record<string, string>> = {
  HNL: "PHNL", OGG: "PHOG", KOA: "PHKO", LIH: "PHLI", ITO: "PHTO", GUM: "PGUM",
  ANC: "PANC", FAI: "PAFA", JNU: "PAJN", KTN: "PAKT", BET: "PABE", OME: "PAOM", BRW: "PABR",
  FCA: "KGPI", YUM: "KNYL",
};
const CODE = new Map(Object.entries(STATION).map(([code, station]) => [station, code]));

/** "KCLT" -> "CLT", "PHOG" -> "OGG", "CLT" -> "CLT"; null for an airport the table does not have */
export function airportCode(typed: string, table: Table): string | null {
  const q = typed.trim().toUpperCase();
  const code = CODE.get(q) ?? (/^K[A-Z0-9]{3}$/.test(q) && !STATION[q.slice(1)] ? q.slice(1) : q);
  return Object.hasOwn(table, code) ? code : null;
}

/** the airport an open card is about, from its key ("faaairport:CLT:<time>", "airportwx:KCLT:<time>"). The FAA card
 *  keeps a code the table lacks: its own feed named it. */
export function airportOfCard(key: string | null | undefined, table: Table): string | null {
  const m = /^(faaairport|airportwx):([A-Z0-9]{3,5}):/.exec(String(key ?? ""));
  if (!m) return null;
  return airportCode(m[2], table) ?? (m[1] === "faaairport" && m[2].length <= 4 ? m[2] : null);
}

/** an airport's field, from its reference point: runways and ramps lie inside this at the large ones */
export const FIELD_M = 2_500;
/** further out than this the field is a few pixels, and a tap there means the city */
export const FIELD_MIN_ZOOM = 9;
interface FieldMap { getZoom(): number; getCenter(): { lng: number; lat: number }; project(ll: [number, number]): Pt }

/** The airport whose field is under `p`, as an area: everything drawn there goes first (lib/tapPick.ts). */
export function airportUnder(map: FieldMap, p: Pt, table: Table, open: (code: string) => void): Candidate | null {
  if (map.getZoom() < FIELD_MIN_ZOOM) return null;
  const c = map.getCenter();
  let best: { code: string; far: number } | null = null;
  for (const [code, a] of Object.entries(table)) {
    // only what can be on screen: the rest is not worth a projection
    if (Math.abs(a.lat - c.lat) > 2 || Math.abs(a.lon - c.lng) > 3) continue;
    const at = map.project([a.lon, a.lat]);
    // the field as the camera sees it: how long 2.5 km to the north and to the east are here
    const dLat = FIELD_M / 111_320, n = map.project([a.lon, a.lat + dLat]), e = map.project([a.lon + dLat / Math.cos((a.lat * Math.PI) / 180), a.lat]);
    const nx = n.x - at.x, ny = n.y - at.y, ex = e.x - at.x, ey = e.y - at.y, det = nx * ey - ny * ex;
    if (Math.abs(det) < 1) continue; // seen edge-on
    const dx = p.x - at.x, dy = p.y - at.y;
    const far = Math.hypot((dx * ey - dy * ex) / det, (nx * dy - ny * dx) / det);
    if (far <= 1 && (!best || far < best.far)) best = { code, far };
  }
  if (!best) return null;
  const { code } = best, a = table[code];
  return {
    kind: "area", layerId: "airport-field", key: `airport-field|${code}`, label: a.name, layer: "Airport",
    dist: 0, moving: false, on: true, at: [a.lon, a.lat], handler: () => open(code),
  };
}
