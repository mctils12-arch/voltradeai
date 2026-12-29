// FLIGHT PROGRAM (2026-09-28) — FAA SWIM SFDPS adapter (FILED_FAA flight plans).
//
// SFDPS (SWIM Flight Data Publication Service) publishes, on ONE durable
// Solace queue "<user>.FDPS.<uuid>.OUT" (VPN "FDPS", tcps SMF), FOUR services
// mixed together: Flight FIXM, En Route General Message Publication, Airspace
// AIXM (special-activity airspace), and Status. Only Flight FIXM becomes flight
// plans here; the other three are classified by a cheap root-element sniff,
// COUNTED (per-type counters on /api/data/aircraft/plan-status) and acked —
// never parsed, never logged per message. Airspace AIXM is a future layer.
//
// Transport lives in server/swimConnector.ts (shared with the future TFMS /
// STDDS / NOTAM adapters); this module is only SFDPS semantics. Env (all five
// required; inert — no import, no socket — until they exist):
//   SWIM_SFDPS_URL  SWIM_SFDPS_VPN  SWIM_SFDPS_USER  SWIM_SFDPS_PASSWORD
//   SWIM_SFDPS_QUEUE
//
// VOLUME: nationwide Flight FIXM runs hundreds of messages/sec at peak, most
// of them track/handoff updates. Each flight element is sniffed by string ops
// first; only messages that can change a PLAN (FH plan, AH amendment, DH
// departure, or anything carrying route/altitude elements) get the full
// XML-lite parse. Everything else takes a regex light path (identity +
// aerodromes + status) that refreshes TTL and, for a flight first seen
// mid-air, records its FILED departure/arrival. The plan store is compact
// (Float32-packed route) and bounded: 20k entries, 6h since last message,
// removed on cancel/complete.
//
// MESSAGE MEANINGS, from the FAA's SFDPS Data Consumer Reference Manual v2.1.4
// section 2.1 and the FIXM US extension's NasFlightStatusType (read 2026-12-27):
//   HX  converted route: the fixes of the route ERAM just converted, sent again
//       with EVERY FH and AH. NOT a cancellation. Until 2026-12-27 it was read
//       as one, so a plan was thrown away moments after it was stored and came
//       back from later messages without its times, tail number or requested
//       altitude (seen live: DAL338 lost its ETA between two reads).
//   DH  departure: the actual departure time and the ETA it gives.
//   DROPPED  "data updates terminated before the flight landed"; whether it is
//       still airborne is not known. The usual end of a flight leaving US
//       radar over an ocean, so its plan is KEPT until droppedPlanOver().
//   CANCELLED / COMPLETED  never flew / landed: removed.
//
// HONESTY: a FILED plan is exactly what the message carried. When only route
// TEXT is present (no expanded point positions), the consumer draws the great
// circle between the filed departure and arrival and labels it estimated —
// named fixes are never geocoded by guess.
//
// SCHEMA NOTE: the SFDPS FIXM 3.0 + NAS-extension element names below could
// not be verified against live traffic offline; the extractor is tolerant
// (namespace-prefix agnostic, attribute or element forms, FIXM 4.x shapes)
// and every field degrades to null rather than guessing.

import { lookupFix } from "./navFixes";
import { expandRouteText, placeDirectFixes, placeDirectFixesWithRadials, placeFixesInCorridor, parseFiledRoute, classifyUnplacedRoute, unresolvedRouteTokens, fewFixesProfile, type UnplacedReason } from "./navAirways";
import { airportByIdent, haversineKm } from "./airportsIndex";
import { startSwimProduct, swimProductStatus, type SwimConnectorHandle, type SwimProductOptions } from "./swimConnector";
import { trackMap } from "./heapDiag";
import { isHidden } from "./hiddenAircraft";

// ── 1a. XML-lite ────────────────────────────────────────────────────────────
export interface XNode {
  /** local name (namespace prefix stripped) */
  name: string;
  /** attributes by their FULL name (prefix kept); use attr() for local lookup */
  attrs: Record<string, string>;
  children: XNode[];
  text: string;
}

const XML_MAX_BYTES = 4 * 1024 * 1024;

function decodeEntities(s: string): string {
  if (s.indexOf("&") < 0) return s;
  return s.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (m, e: string) => {
    const k = e.toLowerCase();
    if (k === "amp") return "&";
    if (k === "lt") return "<";
    if (k === "gt") return ">";
    if (k === "quot") return '"';
    if (k === "apos") return "'";
    const code = k.startsWith("#x") ? parseInt(k.slice(2), 16) : parseInt(k.slice(1), 10);
    return Number.isFinite(code) && code > 0 && code < 0x110000 ? String.fromCodePoint(code) : m;
  });
}
const localName = (n: string) => { const i = n.lastIndexOf(":"); return i >= 0 ? n.slice(i + 1) : n; };

/** Minimal well-formed-XML reader: elements, attributes, text, CDATA;
 *  comments / PIs / DOCTYPE skipped. Returns a synthetic "#document" root, or
 *  null for oversized input. Malformed input degrades (unclosed tags are
 *  closed at EOF) rather than throwing. */
export function parseXmlLite(xml: string): XNode | null {
  if (typeof xml !== "string" || xml.length > XML_MAX_BYTES) return null;
  const root: XNode = { name: "#document", attrs: {}, children: [], text: "" };
  const stack: XNode[] = [root];
  const re = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!\[CDATA\[([\s\S]*?)\]\]>|<!DOCTYPE[^>]*>|<\/\s*([^\s>]+)\s*>|<([^\s/>!?]+)((?:\s+[^\s=/>]+\s*=\s*(?:"[^"]*"|'[^']*'))*)\s*(\/?)>/g;
  const attrRe = /([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let last = 0;
  let m: RegExpExecArray | null;
  const top = () => stack[stack.length - 1];
  while ((m = re.exec(xml))) {
    if (m.index > last) {
      const t = xml.slice(last, m.index);
      if (t.trim()) top().text += decodeEntities(t);
    }
    last = re.lastIndex;
    if (m[1] !== undefined) { top().text += m[1]; continue; } // CDATA
    if (m[2] !== undefined) { // close tag: pop to the matching open element
      const nm = localName(m[2]);
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].name === nm) { stack.length = i; break; }
      }
      continue;
    }
    if (m[3] !== undefined) {
      const node: XNode = { name: localName(m[3]), attrs: {}, children: [], text: "" };
      let a: RegExpExecArray | null;
      attrRe.lastIndex = 0;
      while ((a = attrRe.exec(m[4] || ""))) node.attrs[a[1]] = decodeEntities(a[2] ?? a[3] ?? "");
      top().children.push(node);
      if (m[5] !== "/") stack.push(node);
    }
  }
  return root;
}

/** attribute by LOCAL name (prefix-agnostic) */
export function attr(n: XNode | null | undefined, local: string): string | null {
  if (!n) return null;
  if (local in n.attrs) return n.attrs[local];
  for (const k of Object.keys(n.attrs)) if (localName(k) === local) return n.attrs[k];
  return null;
}
/** depth-first descendants with a given local name (excluding n itself) */
export function findAll(n: XNode | null | undefined, name: string, out: XNode[] = []): XNode[] {
  if (!n) return out;
  for (const c of n.children) {
    if (c.name === name) out.push(c);
    findAll(c, name, out);
  }
  return out;
}
export function findFirst(n: XNode | null | undefined, name: string): XNode | null {
  if (!n) return null;
  for (const c of n.children) {
    if (c.name === name) return c;
    const d = findFirst(c, name);
    if (d) return d;
  }
  return null;
}
const textOf = (n: XNode | null | undefined): string | null => {
  const t = n?.text?.trim();
  return t ? t : null;
};
/** first non-empty attribute (by local name) among `names` on n or any descendant */
function deepAttr(n: XNode | null | undefined, names: string[]): string | null {
  if (!n) return null;
  for (const k of names) { const v = attr(n, k); if (v && v.trim()) return v.trim(); }
  for (const c of n.children) { const v = deepAttr(c, names); if (v) return v; }
  return null;
}

// ── 1b. FIXM / SFDPS extraction ─────────────────────────────────────────────
const SWIM_ROUTE_KINDS = ["expanded", "airway", "direct", "radial", "corridor"] as const;
export type SwimRouteKind = (typeof SWIM_ROUTE_KINDS)[number];

export interface SwimRoutePoint {
  lat: number; lon: number;
  name?: string;
  /** a per-point altitude when the message carried one (feet) */
  altFt?: number | null;
}

export interface SwimFlightMessage {
  gufi: string | null;
  callsign: string | null;
  /** departure / arrival aerodrome identifiers as carried (ICAO normally) */
  departure: string | null;
  arrival: string | null;
  /** filed (requested) cruise altitude in feet; falls back to ATC-assigned */
  cruiseAltFt: number | null;
  routeText: string | null;
  /** expanded route point positions, in route order (may be empty) */
  routePoints: SwimRoutePoint[];
  /** how routePoints were obtained: "expanded" (SFDPS expandedRoute fix names via
   *  the gazetteer / explicit coords), "airway" (text FIX AIRWAY FIX expansion),
   *  "direct" (text direct-fix legs), "radial" (direct legs incl. fix-radial-distance tokens),
   *  "corridor" (1–2 filed fixes placed with the filed airports as context); absent when nothing was placed */
  routeKind?: SwimRouteKind;
  /** SFDPS message source code as carried (e.g. FH flight plan, AH amendment,
   *  HZ track, HX converted route — SFDPS 'source' attribute) */
  messageType: string | null;
  isAmendment: boolean;
  /** cancelled (fdpsFlightStatus CANCELLED). DROPPED is not: see droppedPlanOver */
  isCancellation: boolean;
  /** fdpsFlightStatus COMPLETED — the flight is over; its plan leaves the store */
  isCompleted: boolean;
  /** message timestamp (ms epoch) */
  timestamp: number | null;
  /** best departure time known (actual > estimated), ms epoch */
  departureTime: number | null;
  /** additive (2026-12-28): true when departureTime is the ACTUAL departure */
  departureTimeActual?: boolean;
  /** additive (2026-12-04): best arrival time known (actual > estimated:
   *  the ETA), ms epoch; absent/null when the message carries none */
  arrivalTime?: number | null;
  /** true when arrivalTime is the ACTUAL arrival, false = an estimate */
  arrivalTimeActual?: boolean;
  /** en-route position report when carried */
  position: { lat: number; lon: number; altFt: number | null } | null;
  flightStatus: string | null;
  /** additive (2026-12-27): the aircraft's tail number when the message names it
   *  (<aircraftDescription registration="…">); absent when it does not. A flight
   *  filed under an operator's flight number can then be found by its tail. */
  registration?: string | null;
}

const ALT_M_TO_FT = 3.28084;
/** altitude in FEET from a FIXM altitude-ish element (<simple uom="FEET">,
 *  <altitude uom="FL">, bare text). null when absent / VFR / unparseable. */
export function altitudeFeet(n: XNode | null | undefined): number | null {
  if (!n) return null;
  // NAS: <requestedAltitude><simple uom="FEET">; 4.x: <cruisingLevel>
  // <flightLevel uom="FL">350</...>; bare: <altitude uom="FEET">35000</...>
  const withText = (x: XNode): XNode | null => {
    if (textOf(x) != null) return x;
    for (const c of x.children) { const d = withText(c); if (d) return d; }
    return null;
  };
  const leaf = findFirst(n, "simple") || findFirst(n, "altitude") || withText(n) || n;
  const raw = textOf(leaf) ?? attr(leaf, "value");
  if (raw == null) return null;
  const v = parseFloat(raw);
  if (!Number.isFinite(v)) return null;
  const uom = (attr(leaf, "uom") || attr(n, "uom") || "FEET").toUpperCase();
  let ft = v;
  if (uom === "FL") ft = v * 100;
  else if (uom === "M" || uom === "METERS" || uom === "METRES") ft = v * ALT_M_TO_FT;
  else if (uom === "SM" || uom === "S") ft = v * 10 * ALT_M_TO_FT; // ICAO metric level (tens of meters)
  if (ft < -2000 || ft > 80000) return null;
  return Math.round(ft);
}

/** parse "lat lon" (GML pos, EPSG:4326 axis order) or "lat,lon" */
function parsePos(s: string | null): { lat: number; lon: number } | null {
  if (!s) return null;
  const parts = s.trim().split(/[\s,]+/).map(Number);
  if (parts.length < 2 || !parts.every(Number.isFinite)) return null;
  const [lat, lon] = parts;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon };
}
/** a position under node n: <pos>, or lat/lon (latitude/longitude) attributes */
function positionIn(n: XNode): { lat: number; lon: number } | null {
  const pos = parsePos(textOf(findFirst(n, "pos")));
  if (pos) return pos;
  const stack: XNode[] = [n];
  while (stack.length) {
    const c = stack.pop()!;
    const la = attr(c, "latitude") ?? attr(c, "lat");
    const lo = attr(c, "longitude") ?? attr(c, "lon") ?? attr(c, "lng");
    if (la != null && lo != null) {
      const p = parsePos(`${la} ${lo}`);
      if (p) return p;
    }
    stack.push(...c.children);
  }
  return null;
}
const isoMs = (s: string | null | undefined): number | null => {
  if (!s) return null;
  const t = Date.parse(s);
  return Number.isFinite(t) ? t : null;
};
const cleanId = (s: string | null): string | null => {
  const v = (s || "").trim().toUpperCase();
  return /^[A-Z0-9]{2,8}$/.test(v) ? v : null;
};
/** a tail number without its dash ("G-EZTL" -> "GEZTL"), null when it is not one */
export const cleanRegistration = (s: string | null | undefined): string | null =>
  cleanId((s || "").replace(/-/g, ""));

function aerodrome(n: XNode | null, pointAttr: string): string | null {
  if (!n) return null;
  // FIXM 3.0 NAS extension: <departure departurePoint="KBOS"> / <arrival arrivalPoint="KATL">
  const direct = cleanId(attr(n, pointAttr));
  if (direct) return direct;
  // FIXM 3.0 core / 4.x: <departureAerodrome><locationIndicator>KBOS</...> or code="KBOS"
  for (const nm of ["locationIndicator", "code", "icaoCode", "name"]) {
    const t = cleanId(textOf(findFirst(n, nm)));
    if (t) return t;
  }
  return cleanId(deepAttr(n, ["locationIndicator", "code", "aerodromeIdentifier"]));
}

// ── 1c. route-shape sampler (gate-1 instrument, content-shape only) ─────────
// Live 2026-09-29: 59/59 FILED plans arrived with route TEXT but zero placed
// route points, so the parser's `expandedRoute > routePoint > pos|lat/lon`
// walk does not match the real FIXM shape. This records the STRUCTURE of the
// route subtree (element names, attribute names, value SHAPES with digits->9
// and letters->A) for the first few distinct shapes seen — no real values, no
// identifiers — so the parser can be fixed against evidence, not a guess.
export const ROUTE_SHAPE_MAX_SAMPLES = 6;
const ROUTE_SHAPE_MAX_CHARS = 2400;
const ROUTE_SHAPE_MAX_DEPTH = 8;
const shapeOfValue = (v: string): string =>
  v.trim().slice(0, 24).replace(/[0-9]/g, "9").replace(/[A-Za-z]/g, "A").replace(/(.)\1{2,}/g, "$1$1+");

export function xmlShape(n: XNode, depth = 0): string {
  const attrs = Object.entries(n.attrs).slice(0, 12).map(([k, v]) => `${k}=${shapeOfValue(v)}`);
  const txt = n.text.trim();
  const out = n.name + (attrs.length ? `[${attrs.join(",")}]` : "") + (txt ? `{${shapeOfValue(txt)}}` : "");
  if (depth >= ROUTE_SHAPE_MAX_DEPTH || !n.children.length) return out;
  const kids: string[] = [];
  for (let i = 0; i < n.children.length;) {
    let j = i + 1;
    while (j < n.children.length && n.children[j].name === n.children[i].name) j++;
    kids.push(xmlShape(n.children[i], depth + 1) + (j - i > 1 ? `×${j - i}` : ""));
    i = j;
  }
  return `${out}(${kids.join(" ")})`;
}

export interface RouteShapeSample { where: string; shape: string; count: number; firstSeenAt: number }
const routeShapes = new Map<string, RouteShapeSample>();
trackMap("swimSfdps.routeShapes", routeShapes); // memory audit 2026-11-03 A0
export const routeShapeCounters = { placed: 0, expandedNoPoints: 0, noExpanded: 0, airwayExpanded: 0, directFixPlaced: 0, radialPlaced: 0, corridorPlaced: 0 };

/** REPORT-ONLY shadow of the full route parser (navAirways.parseFiledRoute,
 *  2026-10-14) on every route-TEXT plan, without CIFP: served plans are parsed
 *  at request time (flightPlans), this live counter shows how the parser
 *  compares with the ingest chain above — `gained` = plans the chain left
 *  unplaced that the parser places, `lost` = the reverse (must stay ~0). */
export const parserShadowCounters = { routes: 0, placed: 0, chainPlaced: 0, gained: 0, lost: 0, withUnresolved: 0, procedureTokens: 0, amended: 0 };

/** Why route TEXT (the fallback path) left a plan unplaced — report-only. */
export const unplacedReasonCounters: Record<UnplacedReason, number> = { noText: 0, noFixResolved: 0, fewFixes: 0, airwayUnbounded: 0, legTooLong: 0, other: 0 };

/** Report-only token census for fewFixes/noFixResolved plans: which route tokens fail the NASR
 *  fix lookup, plus a few raw route texts. Capped so it can never grow (Law IV). */
export const UNRESOLVED_TOKEN_MAX = 300;
export const UNRESOLVED_TEXT_MAX = 12;
/** Report-only split of fewFixes plans (counters only, fixed keys — cannot grow). */
export const fewFixesProfileCounters = { total: 0, resolved0: 0, resolved1: 0, resolved2: 0, withLatLon: 0, withRadial: 0, latlonReaches3: 0, latlonRadialReaches3: 0, radialShadowPlaced: 0, radialShadowTokens: 0 };
const unresolvedTokenCounts = new Map<string, number>();
trackMap("swimSfdps.unresolvedTokenCounts", unresolvedTokenCounts); // memory audit 2026-11-03 A0
const unresolvedTexts: { reason: UnplacedReason; text: string }[] = [];
function recordUnresolved(reason: UnplacedReason, routeText: string | null): void {
  if ((reason !== "fewFixes" && reason !== "noFixResolved") || !routeText) return;
  if (reason === "fewFixes") {
    const f = fewFixesProfile(routeText), c = fewFixesProfileCounters;
    c.total++;
    if (f.resolved === 1) c.resolved1++; else if (f.resolved === 2) c.resolved2++; else c.resolved0++;
    if (f.latlon > 0) c.withLatLon++;
    if (f.radial > 0) c.withRadial++;
    if (f.resolved + f.latlon >= 3) c.latlonReaches3++;
    if (f.resolved + f.latlon + f.radial >= 3) c.latlonRadialReaches3++;
    // shadow: would the real radial resolver (filed magVar, plausible legs) clear the placement bar?
    const sh = placeDirectFixesWithRadials(routeText);
    if (sh.points.length) { c.radialShadowPlaced++; c.radialShadowTokens += sh.radial; }
  }
  for (const t of unresolvedRouteTokens(routeText)) {
    const n = unresolvedTokenCounts.get(t);
    if (n !== undefined) unresolvedTokenCounts.set(t, n + 1);
    else if (unresolvedTokenCounts.size < UNRESOLVED_TOKEN_MAX) unresolvedTokenCounts.set(t, 1);
  }
  if (unresolvedTexts.length < UNRESOLVED_TEXT_MAX) unresolvedTexts.push({ reason, text: routeText.slice(0, 200) });
}

function recordParserShadow(routeText: string, departure: string | null, arrival: string | null, chainPlaced: boolean): void {
  const o = departure ? airportByIdent(departure) : null;
  const d = arrival ? airportByIdent(arrival) : null;
  const pr = parseFiledRoute(routeText, {
    departure, arrival,
    origin: o ? { lat: o.la, lon: o.lo } : null, destination: d ? { lat: d.la, lon: d.lo } : null,
  });
  const c = parserShadowCounters;
  const placed = pr.points.length > 0 && pr.kind != null;
  c.routes++;
  if (placed) c.placed++;
  if (chainPlaced) c.chainPlaced++;
  if (placed && !chainPlaced) c.gained++;
  if (!placed && chainPlaced) c.lost++;
  if (pr.unresolved.length) c.withUnresolved++;
  if (pr.sid || pr.star) c.procedureTokens++;
  if (pr.amendedFromPresentPosition) c.amended++;
}

function recordRouteShape(flight: XNode, agreed: XNode | null, expanded: XNode | null, placed: number, routeText: string | null): void {
  if (placed > 0) { routeShapeCounters.placed++; return; }
  const reason = classifyUnplacedRoute(routeText);
  unplacedReasonCounters[reason]++;
  recordUnresolved(reason, routeText);
  if (expanded) routeShapeCounters.expandedNoPoints++; else routeShapeCounters.noExpanded++;
  const target = expanded ?? findFirst(agreed, "route") ?? findFirst(flight, "route");
  const where = expanded ? "expandedRoute" : target ? "route(no expandedRoute)" : "flight(no route)";
  let shape = target ? xmlShape(target) : `flight(${flight.children.map((c) => c.name).join(" ")})`;
  if (shape.length > ROUTE_SHAPE_MAX_CHARS) shape = shape.slice(0, ROUTE_SHAPE_MAX_CHARS) + "…";
  const key = where + "|" + shape;
  const hit = routeShapes.get(key);
  if (hit) { hit.count++; return; }
  if (routeShapes.size < ROUTE_SHAPE_MAX_SAMPLES) routeShapes.set(key, { where, shape, count: 1, firstSeenAt: Date.now() });
}
export function routeShapeSamples(): { counters: typeof routeShapeCounters; unplacedReasons: typeof unplacedReasonCounters; samples: RouteShapeSample[]; unresolvedTokens: { token: string; count: number }[]; unresolvedTexts: { reason: UnplacedReason; text: string }[]; fewFixesProfile: typeof fewFixesProfileCounters; parserShadow: typeof parserShadowCounters } {
  const unresolvedTokens = [...unresolvedTokenCounts].map(([token, count]) => ({ token, count })).sort((a, b) => b.count - a.count).slice(0, 50);
  return { counters: { ...routeShapeCounters }, unplacedReasons: { ...unplacedReasonCounters }, samples: [...routeShapes.values()], unresolvedTokens, unresolvedTexts: [...unresolvedTexts], fewFixesProfile: { ...fewFixesProfileCounters }, parserShadow: { ...parserShadowCounters } };
}

function extractFlight(flight: XNode, message: XNode | null): SwimFlightMessage {
  const fid = findFirst(flight, "flightIdentification");
  const callsign = cleanId(attr(fid, "aircraftIdentification"))
    ?? cleanId(textOf(findFirst(flight, "aircraftIdentification")));
  const gufi = textOf(findFirst(flight, "gufi")) ?? attr(flight, "gufi");

  const dep = findFirst(flight, "departure");
  const arr = findFirst(flight, "arrival");
  const departure = aerodrome(dep, "departurePoint") ?? aerodrome(findFirst(flight, "departureAerodrome"), "departurePoint");
  const arrival = aerodrome(arr, "arrivalPoint") ?? aerodrome(findFirst(flight, "destinationAerodrome"), "arrivalPoint");

  // FILED cruise: requestedAltitude (NAS) / cruisingLevel (4.x); ATC-assigned
  // altitude is only the fallback (it is a clearance, not the plan)
  const cruiseAltFt = altitudeFeet(findFirst(flight, "requestedAltitude"))
    ?? altitudeFeet(findFirst(flight, "cruisingLevel"))
    ?? altitudeFeet(findFirst(flight, "assignedAltitude"));

  // route text: NAS extension carries nasRouteText as an attribute of <route>;
  // 4.x carries <routeText>; accept either
  let routeText: string | null = null;
  for (const r of findAll(flight, "route")) {
    routeText = attr(r, "nasRouteText") ?? attr(r, "routeText") ?? textOf(findFirst(r, "routeText"));
    if (routeText) break;
  }
  routeText = routeText ?? textOf(findFirst(flight, "routeText")) ?? textOf(findFirst(flight, "nasRouteText"));

  // expanded route: prefer the one under <agreed> (current cleared route),
  // else the first found anywhere
  const agreed = findFirst(flight, "agreed");
  const expanded = findFirst(agreed, "expandedRoute") ?? findFirst(flight, "expandedRoute");
  const routePoints: SwimRoutePoint[] = [];
  let routeKind: SwimRouteKind | undefined;
  if (expanded) {
    for (const rp of findAll(expanded, "routePoint")) {
      const name = deepAttr(rp, ["fix", "nasFixName", "designator", "fixName", "name", "point"]) ?? undefined;
      // explicit coordinates win; else resolve the fix NAME against the FAA NASR
      // gazetteer (live SFDPS carries names only). A place-bearing-distance point
      // (distance/radial children) is an OFFSET from the fix, not the fix — not
      // placed. An unknown name stays unplaced, never guessed.
      const offset = findFirst(rp, "distance") || findFirst(rp, "radial");
      const p = positionIn(rp) ?? (offset ? null : lookupFix(name));
      if (!p) continue;
      const altFt = altitudeFeet(findFirst(rp, "altitude") ?? findFirst(rp, "level"));
      routePoints.push({ ...p, ...(name ? { name } : {}), ...(altFt != null ? { altFt } : {}) });
    }
  }

  // no placed points from expandedRoute: fall back to the filed route TEXT, with
  // airways expanded between bounding fixes from NASR (navAirways.ts). Unplaceable
  // pieces stay unplaced; the flightPlans honesty guard still demands a placed
  // point off the airport endpoints before calling the path "filed".
  if (routePoints.length > 0) routeKind = "expanded";
  else if (routeText) {
    const fromText = expandRouteText(routeText);
    if (fromText.length) { routePoints.push(...fromText); routeKind = "airway"; routeShapeCounters.airwayExpanded++; }
    else {
      const direct = placeDirectFixes(routeText);
      if (direct.length) { routePoints.push(...direct); routeKind = "direct"; routeShapeCounters.directFixPlaced++; }
      else {
        // 2026-10-09: radial-token placement (FIX+RRR+DDD via filed navaid variation) — gate-1 PASS
        // (research/flightplan_gate1_runs, unique n=127, p90 3.3 nm). Labelled routeKind "radial".
        const rad = placeDirectFixesWithRadials(routeText);
        if (rad.points.length && rad.radial > 0) { routePoints.push(...rad.points); routeKind = "radial"; routeShapeCounters.radialPlaced++; }
        else {
          // 2026-10-14: 1–2 filed fixes placed with the filed airports as context
          // (navAirways.placeFixesInCorridor) — gate-1 vs each aircraft's own ADS-B
          // position, research/experiments.md 2026-10-14. Labelled routeKind "corridor".
          const o = departure ? airportByIdent(departure) : null;
          const d = arrival ? airportByIdent(arrival) : null;
          const cor = o && d ? placeFixesInCorridor(routeText, { lat: o.la, lon: o.lo }, { lat: d.la, lon: d.lo }) : [];
          if (cor.length) { routePoints.push(...cor); routeKind = "corridor"; routeShapeCounters.corridorPlaced++; }
        }
      }
    }
  }

  // a departure message carries times, not a route: not a route that failed to place
  if (routeText || expanded || (attr(flight, "source") ?? attr(message, "source"))?.trim().toUpperCase() !== "DH") {
    recordRouteShape(flight, agreed, expanded, routePoints.length, routeText);
  }
  if (routeText && routeKind !== "expanded") recordParserShadow(routeText, departure, arrival, routePoints.length > 0);

  const source = attr(flight, "source") ?? attr(message, "source");
  const messageType = source ? source.trim().toUpperCase() : null;
  const statusNode = findFirst(flight, "flightStatus");
  const flightStatus = attr(statusNode, "fdpsFlightStatus") ?? attr(statusNode, "flightStatus") ?? textOf(statusNode);
  const isCancellation = /CANCEL/i.test(flightStatus || "");
  const isCompleted = /COMPLETED/i.test(flightStatus || "");
  const isAmendment = messageType === "AH" || !!findFirst(flight, "amendment");

  const timestamp = isoMs(attr(flight, "timestamp")) ?? isoMs(attr(message, "timestamp"));
  let departureTime: number | null = null;
  let departureTimeActual = false;
  if (dep) {
    for (const k of ["actual", "estimated", "controlled", "target"]) {
      const node = findFirst(dep, k);
      const t = isoMs(attr(node, "time") ?? textOf(node));
      if (t != null) { departureTime = t; departureTimeActual = k === "actual"; break; }
    }
    departureTime = departureTime ?? isoMs(deepAttr(dep, ["time", "timeValue"]));
  }
  // the same reading for the arrival: <arrival><runwayPositionAndTime><runwayTime>
  // <estimated time=…/> is the FAA's ETA; <actual> once it has landed
  let arrivalTime: number | null = null;
  let arrivalTimeActual = false;
  if (arr) {
    for (const k of ["actual", "estimated", "controlled", "target"]) {
      const t = isoMs(attr(findFirst(arr, k), "time") ?? textOf(findFirst(arr, k)));
      if (t != null) { arrivalTime = t; arrivalTimeActual = k === "actual"; break; }
    }
  }

  let position: SwimFlightMessage["position"] = null;
  const enRoute = findFirst(flight, "enRoute");
  const posNode = enRoute ? findFirst(enRoute, "position") : null;
  if (posNode) {
    const p = positionIn(posNode);
    if (p) position = { ...p, altFt: altitudeFeet(findFirst(posNode, "altitude")) };
  }

  const acDesc = findFirst(flight, "aircraftDescription");
  const registration = cleanRegistration(attr(acDesc, "registration") ?? textOf(findFirst(acDesc, "registration")));

  return {
    ...(registration ? { registration } : {}),
    gufi: gufi ? gufi.trim() : null, callsign, departure, arrival, cruiseAltFt,
    routeText: routeText ? routeText.trim() : null, routePoints, ...(routeKind ? { routeKind } : {}), messageType,
    isAmendment, isCancellation, isCompleted, timestamp, departureTime, position,
    ...(departureTimeActual ? { departureTimeActual } : {}),
    ...(arrivalTime != null ? { arrivalTime, arrivalTimeActual } : {}),
    flightStatus: flightStatus || null,
  };
}

/** Parse one SFDPS payload (a MessageCollection, a single message, or a bare
 *  flight) into flight messages. Never throws; unparseable input -> []. */
export function parseSfdpsMessages(xml: string): SwimFlightMessage[] {
  let root: XNode | null;
  try { root = parseXmlLite(xml); } catch { return []; }
  if (!root) return [];
  const out: SwimFlightMessage[] = [];
  const walk = (n: XNode, message: XNode | null) => {
    for (const c of n.children) {
      if (c.name === "flight") { out.push(extractFlight(c, message)); continue; }
      walk(c, c.name === "message" ? c : message);
    }
  };
  walk(root, null);
  return out.filter((f) => f.callsign || f.gufi);
}


// ── 2. cheap classification (no DOM for ignored services) ───────────────────
export type SfdpsService = "FLIGHT" | "AIRSPACE_AIXM" | "GENERAL_MESSAGE" | "STATUS" | "UNKNOWN";

/** local name of the document's root element, skipping BOM / XML
 *  declaration / comments / DOCTYPE — string ops only */
export function rootElementName(payload: string): string | null {
  let i = 0;
  const n = payload.length;
  while (i < n) {
    const c = payload.charCodeAt(i);
    if (c === 0xfeff || c === 32 || c === 9 || c === 10 || c === 13) { i++; continue; }
    if (payload.startsWith("<?", i)) { const e = payload.indexOf("?>", i); if (e < 0) return null; i = e + 2; continue; }
    if (payload.startsWith("<!--", i)) { const e = payload.indexOf("-->", i); if (e < 0) return null; i = e + 3; continue; }
    if (payload.startsWith("<!", i)) { const e = payload.indexOf(">", i); if (e < 0) return null; i = e + 1; continue; }
    if (payload[i] !== "<") return null;
    const m = /^<([A-Za-z_][\w.\-]*:)?([A-Za-z_][\w.\-]*)/.exec(payload.slice(i, i + 256));
    return m ? m[2] : null;
  }
  return null;
}

const FLIGHT_OPEN_RE = /<((?:[\w.\-]+:)?)flight(?=[\s>\/])/g;

/** Which of the four services a payload belongs to: root name first, then a
 *  bounded look at the head for the message type. */
export function classifySfdpsPayload(payload: string): SfdpsService {
  const root = rootElementName(payload);
  if (!root) return "UNKNOWN";
  if (/aixm|^saa|airspace/i.test(root)) return "AIRSPACE_AIXM";
  if (/status/i.test(root)) return "STATUS";
  if (/general/i.test(root)) return "GENERAL_MESSAGE";
  const head = payload.slice(0, 4096);
  if (/GeneralMessage/i.test(head)) return "GENERAL_MESSAGE";
  FLIGHT_OPEN_RE.lastIndex = 0;
  if (root === "flight" || root === "Flight" || FLIGHT_OPEN_RE.test(payload)) return "FLIGHT";
  if (/aixm/i.test(head)) return "AIRSPACE_AIXM";
  if (/status/i.test(head)) return "STATUS";
  return "UNKNOWN";
}

/** raw <flight> elements (open tag through matching close) plus the open tag
 *  of the enclosing <message>, without building a DOM */
export function flightChunks(payload: string): Array<{ chunk: string; messageTag: string | null }> {
  const out: Array<{ chunk: string; messageTag: string | null }> = [];
  const re = new RegExp(FLIGHT_OPEN_RE.source, "g");
  let m: RegExpExecArray | null;
  while ((m = re.exec(payload))) {
    const start = m.index;
    const openEnd = payload.indexOf(">", start);
    if (openEnd < 0) break;
    let end: number;
    if (payload[openEnd - 1] === "/") end = openEnd + 1; // self-closing
    else {
      const close = `</${m[1]}flight>`;
      const c = payload.indexOf(close, openEnd);
      end = c < 0 ? payload.length : c + close.length;
    }
    // nearest preceding <message ...> open tag (message-level attributes)
    let messageTag: string | null = null;
    const mm = /<(?:[\w.\-]+:)?message(?=[\s>])[^>]*>/g;
    mm.lastIndex = Math.max(0, start - 4096);
    let x: RegExpExecArray | null;
    while ((x = mm.exec(payload)) && x.index < start) messageTag = x[0];
    out.push({ chunk: payload.slice(start, end), messageTag });
    re.lastIndex = end;
  }
  return out;
}

const attrRx = (name: string) => new RegExp(`\\s(?:[\\w.\\-]+:)?${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`);
const RX = {
  source: attrRx("source"),
  timestamp: attrRx("timestamp"),
  aircraftIdentification: attrRx("aircraftIdentification"),
  departurePoint: attrRx("departurePoint"),
  arrivalPoint: attrRx("arrivalPoint"),
  fdpsFlightStatus: attrRx("fdpsFlightStatus"),
  gufi: /<(?:[\w.\-]+:)?gufi(?:\s[^>]*)?>([^<]+)</,
  registration: /<(?:[\w.\-]+:)?aircraftDescription\s(?:[^>]*\s)?registration\s*=\s*(?:"([^"]*)"|'([^']*)')/,
  planBearing: /expandedRoute|[Rr]outeText|requestedAltitude|cruisingLevel|<(?:[\w.\-]+:)?amendment[\s>]/,
};
const rx1 = (re: RegExp, s: string | null | undefined): string | null => {
  if (!s) return null;
  const m = re.exec(s);
  return m ? ((m[1] ?? m[2] ?? "").trim() || null) : null;
};
const openTagOf = (chunk: string) => chunk.slice(0, Math.max(0, chunk.indexOf(">") + 1));
const sourceOf = (chunk: string, messageTag: string | null) =>
  (rx1(RX.source, openTagOf(chunk)) ?? rx1(RX.source, messageTag))?.toUpperCase() ?? null;

/** Plan-bearing flight messages get the full parse; the rest the light path.
 *  HX repeats the FH/AH it follows as ERAM's converted fixes: the plan keeps
 *  the route of the FH/AH, so HX only refreshes it (light path). */
export function needsFullParse(chunk: string, source: string | null): boolean {
  if (source === "HX") return false;
  if (source === "FH" || source === "AH" || source === "DH") return true;
  return RX.planBearing.test(chunk);
}

/** Light path: identity + aerodromes + status by regex (no DOM). */
export function lightFlight(chunk: string, messageTag: string | null): SwimFlightMessage | null {
  const open = openTagOf(chunk);
  const source = sourceOf(chunk, messageTag);
  const callsign = cleanId(rx1(RX.aircraftIdentification, chunk));
  const gufi = rx1(RX.gufi, chunk);
  if (!callsign && !gufi) return null;
  const status = rx1(RX.fdpsFlightStatus, chunk);
  const registration = cleanRegistration(rx1(RX.registration, chunk));
  return {
    ...(registration ? { registration } : {}),
    gufi, callsign,
    departure: cleanId(rx1(RX.departurePoint, chunk)),
    arrival: cleanId(rx1(RX.arrivalPoint, chunk)),
    cruiseAltFt: null, routeText: null, routePoints: [],
    messageType: source,
    isAmendment: false,
    isCancellation: /CANCEL/i.test(status || ""),
    isCompleted: /COMPLETED/i.test(status || ""),
    timestamp: isoMs(rx1(RX.timestamp, open) ?? rx1(RX.timestamp, messageTag)),
    departureTime: null, position: null, flightStatus: status,
  };
}

// ── 3. compact, bounded store ───────────────────────────────────────────────

/**
 * Copy a string into its own flat allocation, detached from whatever larger
 * string it was cut from.
 *
 * MEMORY-LEAK REPAIR (2026-09-30, live heap climbing ~450 MB in 16 min):
 * every field the parsers hand the store (gufi, routeText, …) is a regex
 * capture / slice of the SFDPS payload, and V8 represents a substring of
 * ≥13 chars as a SlicedString that KEEPS THE WHOLE PARENT ALIVE. The store
 * held one plan per flight for up to 6 h (20k cap), so each plan pinned its
 * latest ~7-flight SFDPS payload — at ~90 payloads/s the retained set grew
 * with the store (probe: 200 plans from 200 KB payloads retained 38 MB;
 * after this copy, ~0). A Buffer round-trip is the one copy V8 cannot turn
 * back into a slice; its cost (a few dozen bytes per field, only on fields
 * that changed) is noise next to the parse.
 */
export function detachString<T extends string | null>(s: T): T {
  if (typeof s !== "string" || s.length === 0) return s;
  return Buffer.from(s, "utf8").toString("utf8") as T;
}

export const SWIM_PLAN_TTL_MS = 6 * 3600_000;
export const SWIM_STORE_MAX = 20_000;
export const SWIM_ROUTE_MAX_POINTS = 250;
export const SWIM_ROUTE_TEXT_MAX = 1000;

export interface StoredSwimPlan {
  key: string;
  gufi: string | null;
  callsign: string | null;
  departure: string | null;
  arrival: string | null;
  cruiseAltFt: number | null;
  routeText: string | null;
  /** packed [lat, lon, altFt|NaN] triplets (Float32: ~1m precision) */
  route: Float32Array;
  /** route point names joined by "|" ("" = unnamed) */
  routeNames: string;
  /** how `route` was obtained (see SwimFlightMessage.routeKind); kept with the route */
  routeKind?: SwimRouteKind;
  messageType: string | null;
  flightStatus: string | null;
  timestamp: number | null;
  departureTime: number | null;
  /** additive (2026-12-28): true when departureTime is the ACTUAL departure */
  departureTimeActual?: boolean;
  /** additive (2026-12-04): ETA (or actual arrival), ms epoch */
  arrivalTime?: number | null;
  arrivalTimeActual?: boolean;
  /** additive (2026-12-27): the tail number, dash removed, when a message named it */
  registration?: string;
  firstSeen: number;
  updatedAt: number;
  amendments: number;
}

export function packRoute(points: SwimRoutePoint[]): { route: Float32Array; routeNames: string } {
  const pts = points.slice(0, SWIM_ROUTE_MAX_POINTS);
  const route = new Float32Array(pts.length * 3);
  pts.forEach((p, i) => { route[i * 3] = p.lat; route[i * 3 + 1] = p.lon; route[i * 3 + 2] = p.altFt ?? NaN; });
  return { route, routeNames: pts.map((p) => (p.name || "").replace(/\|/g, "/")).join("|") };
}

/** unpack a stored route (lat/lon rounded to 5 dp to shed Float32 noise) */
export function routePointsOf(p: StoredSwimPlan): SwimRoutePoint[] {
  const names = p.routeNames ? p.routeNames.split("|") : [];
  const out: SwimRoutePoint[] = [];
  for (let i = 0; i < p.route.length / 3; i++) {
    const alt = p.route[i * 3 + 2];
    const name = names[i];
    out.push({
      lat: Math.round(p.route[i * 3] * 1e5) / 1e5,
      lon: Math.round(p.route[i * 3 + 1] * 1e5) / 1e5,
      ...(name ? { name } : {}),
      ...(Number.isFinite(alt) ? { altFt: Math.round(alt) } : {}),
    });
  }
  return out;
}

const routeSig = (r: Float32Array) => {
  let s = "";
  for (let i = 0; i < r.length; i += 3) s += `${r[i].toFixed(3)},${r[i + 1].toFixed(3)};`;
  return s;
};

/** the fields planDiff reads (a stored plan, or one recorded version of it) */
export type PlanDiffFields = Pick<StoredSwimPlan, "arrival" | "routeText" | "route" | "cruiseAltFt">;

/** What changed between two versions of a plan, or null when nothing the
 *  plan-drawer cares about did. */
export function planDiff(prev: PlanDiffFields, next: PlanDiffFields): string | null {
  const parts: string[] = [];
  if (next.arrival && prev.arrival && next.arrival !== prev.arrival) parts.push(`destination ${prev.arrival}→${next.arrival}`);
  if (next.routeText && prev.routeText && next.routeText !== prev.routeText) parts.push("route text changed");
  if (next.route.length && prev.route.length && routeSig(next.route) !== routeSig(prev.route)) {
    parts.push(`expanded route changed (${prev.route.length / 3}→${next.route.length / 3} points)`);
  }
  if (next.cruiseAltFt != null && prev.cruiseAltFt != null && next.cruiseAltFt !== prev.cruiseAltFt) {
    parts.push(`cruise ${prev.cruiseAltFt}→${next.cruiseAltFt} ft`);
  }
  return parts.length ? parts.join("; ") : null;
}

const utcDay = (ms: number) => new Date(ms).toISOString().slice(0, 10);
const EMPTY_ROUTE = new Float32Array(0);

/** new value (detached) unless it equals the stored one; else the stored one */
const keep = (next: string | null | undefined, prev: string | null | undefined): string | null => {
  if (next == null) return prev ?? null;
  return next === prev ? prev : detachString(next);
};

/** a DROPPED flight this long past its ETA is over */
export const SWIM_DROPPED_AFTER_ETA_MS = 90 * 60_000;
/** a DROPPED flight with no ETA is given up this long after its last message */
export const SWIM_DROPPED_NO_ETA_MS = 2 * 3600_000;

/** Is a plan whose updates stopped before landing over by its own times? (A
 *  DROPPED plan stays on file until then; any other status is never "over" here.) */
export function droppedPlanOver(p: Pick<StoredSwimPlan, "flightStatus" | "arrivalTime" | "updatedAt">, now: number): boolean {
  if (!/DROPPED/i.test(p.flightStatus || "")) return false;
  return p.arrivalTime != null ? now - p.arrivalTime > SWIM_DROPPED_AFTER_ETA_MS : now - p.updatedAt > SWIM_DROPPED_NO_ETA_MS;
}

/** no airliner covers the ground faster than this, tailwind included */
export const SWIM_MAX_GROUND_KT = 700;

/** Could a flight between these airports that leaves at `dep` land at `arr`?
 *  With an airport we cannot place, only the order of the two is checked. */
export function etaPossible(from: string | null, to: string | null, dep: number, arr: number): boolean {
  if (arr <= dep) return false;
  const a = from ? airportByIdent(from) : null, b = to ? airportByIdent(to) : null;
  if (!a || !b) return true;
  return (arr - dep) / 3600_000 >= haversineKm(a.la, a.lo, b.la, b.lo) / 1.852 / SWIM_MAX_GROUND_KT;
}

type PlanTimes = Pick<StoredSwimPlan, "departureTime" | "departureTimeActual" | "arrivalTime" | "arrivalTimeActual">;

/** One flight's times after a message (seen live 2026-12-28: AAL2486, CLT to STL,
 *  held an ETA 18 minutes after its departure):
 *   - a reported departure is final: a later estimate does not replace it;
 *   - a new departure time that comes without a new ETA moves the old estimate by
 *     as much, so a flight that leaves an hour late does not keep its first ETA;
 *   - an estimate the flight could not make is dropped: no ETA is said instead. */
function mergeTimes(m: SwimFlightMessage, prev: StoredSwimPlan | undefined): PlanTimes {
  const news = m.departureTime != null && (!!m.departureTimeActual || !prev?.departureTimeActual);
  const dep = news ? m.departureTime : prev?.departureTime ?? null;
  const depActual = news ? !!m.departureTimeActual : !!prev?.departureTimeActual;
  let arr = m.arrivalTime ?? prev?.arrivalTime ?? null;
  const actual = m.arrivalTime != null ? !!m.arrivalTimeActual : !!prev?.arrivalTimeActual;
  if (m.arrivalTime == null && arr != null && !actual && news && prev?.departureTime != null && dep !== prev.departureTime) {
    arr += (dep as number) - prev.departureTime;
    etaCounters.movedWithDeparture++;
  }
  if (arr != null && !actual && dep != null && !etaPossible(m.departure ?? prev?.departure ?? null, m.arrival ?? prev?.arrival ?? null, dep, arr)) {
    arr = null;
    etaCounters.impossibleDropped++;
  }
  return {
    departureTime: dep, ...(depActual ? { departureTimeActual: true } : {}),
    ...(arr != null ? { arrivalTime: arr, arrivalTimeActual: actual } : {}),
  };
}
/** how often each happens, on plan-status (messages, not flights) */
export const etaCounters = { movedWithDeparture: 0, impossibleDropped: 0 };

/** a plan as written to disk: the route's numbers as base64, left out when there are none */
export type SavedSwimPlan = Omit<StoredSwimPlan, "route"> & { route?: string };

/** One saved row back into a plan, or null when it does not hold together. */
function savedPlan(r: unknown): StoredSwimPlan | null {
  if (!r || typeof r !== "object") return null;
  const o = r as Record<string, unknown>;
  const text = (v: unknown) => (typeof v === "string" && v ? v : null);
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  const key = text(o.key), firstSeen = num(o.firstSeen), updatedAt = num(o.updatedAt), amendments = num(o.amendments);
  if (!key || firstSeen == null || updatedAt == null || amendments == null || firstSeen > updatedAt || amendments < 0) return null;
  const bytes = typeof o.route === "string" ? Buffer.from(o.route, "base64") : null;
  const fits = !!bytes && bytes.length > 0 && bytes.length % 12 === 0 && bytes.length <= SWIM_ROUTE_MAX_POINTS * 12;
  const route = fits ? new Float32Array(new Uint8Array(bytes as Buffer).buffer) : EMPTY_ROUTE;
  const arrivalTime = num(o.arrivalTime), registration = text(o.registration);
  const kind = SWIM_ROUTE_KINDS.find((k) => k === o.routeKind);
  return {
    key, gufi: text(o.gufi), callsign: text(o.callsign), departure: text(o.departure), arrival: text(o.arrival),
    cruiseAltFt: num(o.cruiseAltFt), routeText: text(o.routeText), route,
    routeNames: fits && typeof o.routeNames === "string" ? o.routeNames : "",
    ...(fits && kind ? { routeKind: kind } : {}),
    messageType: text(o.messageType), flightStatus: text(o.flightStatus),
    timestamp: num(o.timestamp), departureTime: num(o.departureTime),
    ...(o.departureTimeActual === true ? { departureTimeActual: true } : {}),
    ...(arrivalTime != null ? { arrivalTime, arrivalTimeActual: o.arrivalTimeActual === true } : {}),
    ...(registration ? { registration } : {}),
    firstSeen, updatedAt, amendments: Math.floor(amendments),
  };
}

/** Messages about a listed aircraft's plan, which no store here keeps: for the owner's own view (ownerPlaneView.ts). */
export type WithheldPlanSubscriber = (m: SwimFlightMessage, now: number) => void;
const withheldPlans = new Set<WithheldPlanSubscriber>();
export function subscribeWithheldPlans(fn: WithheldPlanSubscriber): () => void { withheldPlans.add(fn); return () => { withheldPlans.delete(fn); }; }
const withhold = (m: SwimFlightMessage, now: number): void => withheldPlans.forEach((fn) => { try { fn(m, now); } catch { console.error("[swim] withheld-plan hook failed"); } });

const mayNotHold = (p: Pick<StoredSwimPlan, "callsign" | "registration">): boolean => isHidden({ callsign: p.callsign, registration: p.registration });

export class SwimPlanStore {
  private byKey = new Map<string, StoredSwimPlan>(); // insertion order = last-message (LRU) order
  private keysByCallsign = new Map<string, Set<string>>();
  /** tail number (no dash) -> plan keys, for flights filed under a flight number */
  private keysByReg = new Map<string, Set<string>>();
  /** first-seen/amendment history restored from a previous container's snapshot (see seedHistory);
   *  consumed by the first upsert of a key, so plan age is no longer censored at uptime */
  private seed = new Map<string, { firstSeen: number; amendments: number; updatedAt: number }>();

  constructor(
    private opts: {
      ttlMs?: number; max?: number;
      /** the owner's own store: listed aircraft's plans are what it is for, and nothing goes on from it */
      own?: boolean;
      onAmended?: (plan: StoredSwimPlan, detail: string) => void;
      /** version recorder (server/flightPlanVersionStore.ts): called after a message that carried
       *  plan content (route, cruise altitude) or changed the plan. NOT called for track/handoff
       *  messages, which are ~95% of the feed. `msg` is the payload's own parse: read numbers from
       *  it, never keep its strings (see detachString). */
      onPlanContent?: (plan: StoredSwimPlan, msg: SwimFlightMessage, now: number) => void;
      /** the plan left the store: "ended" = cancelled/completed, "expired" = TTL or the size cap */
      onRemoved?: (key: string, reason: "ended" | "expired") => void;
    } = {},
  ) {}

  get size(): number { return this.byKey.size; }
  get seedSize(): number { return this.seed.size; }

  /** compact [key, firstSeen, amendments, updatedAt] rows for the durable snapshot (no routes: ~100 B/plan) */
  exportHistory(): Array<[string, number, number, number]> {
    const out: Array<[string, number, number, number]> = [];
    for (const [k, p] of this.byKey) out.push([k, p.firstSeen, p.amendments, p.updatedAt]);
    return out;
  }

  /** Restore first-seen/amendment counts after a restart. Rows older than the plan TTL or malformed
   *  are dropped; a restored firstSeen stays a LOWER BOUND on true plan age (honest, never invented). */
  seedHistory(rows: unknown, now = Date.now()): number {
    if (!Array.isArray(rows)) return 0;
    const ttl = this.opts.ttlMs ?? SWIM_PLAN_TTL_MS;
    const max = this.opts.max ?? SWIM_STORE_MAX;
    let n = 0;
    for (const r of rows) {
      if (n >= max) break;
      if (!Array.isArray(r) || typeof r[0] !== "string") continue;
      const [k, fs, am, up] = r as [string, unknown, unknown, unknown];
      if (typeof fs !== "number" || typeof am !== "number" || typeof up !== "number") continue;
      if (!Number.isFinite(fs) || !Number.isFinite(am) || !Number.isFinite(up)) continue;
      if (now - up > ttl || up > now + 60_000 || fs > up || am < 0) continue;
      this.seed.set(detachString(k), { firstSeen: fs, amendments: Math.floor(am), updatedAt: up });
      n++;
    }
    return n;
  }

  /** The held plans themselves, oldest message first, for the copy kept across a restart.
   *  `skip` leaves a plan out (a listed private aircraft's plan is never written). */
  exportPlans(skip?: (p: StoredSwimPlan) => boolean): SavedSwimPlan[] {
    const out: SavedSwimPlan[] = [];
    for (const p of this.byKey.values()) {
      if (skip?.(p)) continue;
      const { route, ...rest } = p;
      out.push(route.length ? { ...rest, route: Buffer.from(route.buffer, route.byteOffset, route.byteLength).toString("base64") } : rest);
    }
    return out;
  }

  /** Put saved plans back after a restart. Each keeps its own updatedAt, so it ages and expires
   *  as if nothing had happened, and its age is shown truthfully. A plan already heard again wins
   *  over its saved copy. Malformed, expired and impossible rows are dropped. */
  restorePlans(rows: unknown, now = Date.now()): number {
    if (!Array.isArray(rows)) return 0;
    const ttl = this.opts.ttlMs ?? SWIM_PLAN_TTL_MS;
    const plans = rows.map((r) => savedPlan(r))
      .filter((p): p is StoredSwimPlan => !!p && now - p.updatedAt <= ttl && p.updatedAt <= now + 60_000 && !this.byKey.has(p.key) && !mayNotHold(p))
      .sort((a, b) => a.updatedAt - b.updatedAt)
      .slice(-(this.opts.max ?? SWIM_STORE_MAX));
    // eviction reads the map from its oldest end, so restored plans go in front of any heard since
    const heard = Array.from(this.byKey);
    if (heard.length) this.byKey.clear();
    for (const p of plans) { this.byKey.set(p.key, p); this.index(p); this.seed.delete(p.key); }
    for (const [k, p] of heard) this.byKey.set(k, p);
    this.evict(now);
    return plans.length;
  }

  private index(p: StoredSwimPlan): void {
    const add = (m: Map<string, Set<string>>, id: string) => {
      const set = m.get(id) || new Set<string>();
      set.add(p.key);
      m.set(id, set);
    };
    if (p.callsign) add(this.keysByCallsign, p.callsign);
    if (p.registration) add(this.keysByReg, p.registration);
  }

  private keyFor(m: SwimFlightMessage, now: number): string | null {
    if (m.gufi) return `gufi:${m.gufi}`;
    if (!m.callsign) return null;
    // no GUFI: an existing live entry for the callsign is the same flight
    const existing = this.lookup(m.callsign, now, true);
    if (existing) return existing.key;
    return `cs:${m.callsign}|${utcDay(m.departureTime ?? m.timestamp ?? now)}`;
  }

  /** merge one message; returns the amendment detail when the plan changed */
  upsert(m: SwimFlightMessage, now = Date.now()): { key: string | null; amended: string | null } {
    const rawKey = this.keyFor(m, now);
    if (!rawKey) return { key: null, amended: null };
    const prev = this.byKey.get(rawKey);
    // the key is built from the payload too: reuse the stored (already
    // detached) key, detach a new one (see detachString)
    const key = prev ? prev.key : detachString(rawKey);
    const restored = !prev && this.seed.size ? this.seed.get(rawKey) : undefined;
    if (restored) this.seed.delete(rawKey);
    if (m.isCancellation || m.isCompleted) {
      if (prev) this.remove(key, "ended"); else if (!this.opts.own) withhold(m, now); // the end of a plan not held here
      return { key, amended: null };
    }
    // fields absent from this message keep their previous values (track /
    // handoff messages carry no route and must not erase the filed one)
    const packed = m.routePoints.length ? packRoute(m.routePoints) : null;
    const merged: StoredSwimPlan = {
      key,
      // every string taken from the message is detached from its payload;
      // an unchanged value keeps the stored copy (no per-message churn)
      gufi: keep(m.gufi, prev?.gufi),
      callsign: keep(m.callsign, prev?.callsign),
      departure: keep(m.departure, prev?.departure),
      arrival: keep(m.arrival, prev?.arrival),
      cruiseAltFt: m.cruiseAltFt ?? prev?.cruiseAltFt ?? null,
      routeText: m.routeText ? keep(m.routeText.slice(0, SWIM_ROUTE_TEXT_MAX), prev?.routeText) : (prev?.routeText ?? null),
      route: packed ? packed.route : (prev?.route ?? EMPTY_ROUTE),
      routeNames: packed ? detachString(packed.routeNames) : (prev?.routeNames ?? ""),
      ...((packed ? m.routeKind : prev?.routeKind) ? { routeKind: (packed ? m.routeKind : prev?.routeKind) as SwimRouteKind } : {}),
      messageType: keep(m.messageType, prev?.messageType),
      flightStatus: keep(m.flightStatus, prev?.flightStatus),
      timestamp: m.timestamp ?? prev?.timestamp ?? null,
      ...mergeTimes(m, prev),
      ...((m.registration ?? prev?.registration) ? { registration: keep(m.registration ?? null, prev?.registration) as string } : {}),
      firstSeen: prev?.firstSeen ?? restored?.firstSeen ?? now,
      updatedAt: now,
      amendments: prev?.amendments ?? restored?.amendments ?? 0,
    };
    // on the FAA's private list, by its call sign or the tail this or an earlier message named: not kept
    if (!this.opts.own && mayNotHold(merged)) { if (prev) this.remove(key); withhold(m, now); return { key: null, amended: null }; }
    let amended: string | null = null;
    if (prev) {
      // a geometry/destination/cruise change is an amendment whatever the
      // message type; an AH message that changed none of those is still
      // recorded (honestly described) so the event log mirrors the feed
      amended = planDiff(prev, merged)
        ?? (m.isAmendment ? "amendment message (no route, destination or cruise change detected)" : null);
      if (amended) merged.amendments++;
    }
    this.byKey.delete(key);
    this.byKey.set(key, merged);
    if (prev?.registration && prev.registration !== merged.registration) this.unindexReg(prev.registration, key);
    this.index(merged);
    this.evict(now);
    if (amended) {
      try { this.opts.onAmended?.(merged, amended); } catch (e) {
        console.error("[swim] amendment hook:", e instanceof Error ? e.message : String(e));
      }
    }
    if (this.opts.onPlanContent && (amended || packed || m.routeText || m.cruiseAltFt != null)) {
      try { this.opts.onPlanContent(merged, m, now); } catch (e) {
        console.error("[swim] plan-content hook:", e instanceof Error ? e.message : String(e));
      }
    }
    return { key, amended };
  }

  /** a new private list: the plans of what it names go now */
  dropHidden(): void { for (const [k, p] of Array.from(this.byKey)) if (mayNotHold(p)) this.remove(k); }

  private remove(key: string, reason: "ended" | "expired" = "expired") {
    const p = this.byKey.get(key);
    this.byKey.delete(key);
    if (p && this.opts.onRemoved) {
      try { this.opts.onRemoved(key, reason); } catch (e) {
        console.error("[swim] removal hook:", e instanceof Error ? e.message : String(e));
      }
    }
    if (p?.callsign) {
      const set = this.keysByCallsign.get(p.callsign);
      set?.delete(key);
      if (set && !set.size) this.keysByCallsign.delete(p.callsign);
    }
    if (p?.registration) this.unindexReg(p.registration, key);
  }

  private unindexReg(reg: string, key: string) {
    const set = this.keysByReg.get(reg);
    set?.delete(key);
    if (set && !set.size) this.keysByReg.delete(reg);
  }

  /** how many tail numbers the held plans name (plan-status) */
  get registrationCount(): number { return this.keysByReg.size; }

  /** Every live plan filed under this callsign OR naming this tail number,
   *  bare entries (no departure and no arrival) left out. Unordered. */
  plansFor(ident: string, now = Date.now()): StoredSwimPlan[] {
    const id = ident.trim().toUpperCase();
    const reg = cleanRegistration(id);
    const keys = new Set<string>([...(this.keysByCallsign.get(id) ?? []), ...((reg && this.keysByReg.get(reg)) || [])]);
    const ttl = this.opts.ttlMs ?? SWIM_PLAN_TTL_MS;
    const out: StoredSwimPlan[] = [];
    for (const k of keys) {
      const p = this.byKey.get(k);
      if (p && now - p.updatedAt <= ttl && (p.departure || p.arrival) && !droppedPlanOver(p, now)) out.push(p);
    }
    return out;
  }

  /** most recently updated live plan for a callsign. Entries with neither a
   *  departure nor an arrival are not plans (includeBare is for keying). */
  lookup(callsign: string, now = Date.now(), includeBare = false): StoredSwimPlan | null {
    const set = this.keysByCallsign.get(callsign);
    if (!set) return null;
    let best: StoredSwimPlan | null = null;
    for (const k of Array.from(set)) {
      const p = this.byKey.get(k);
      if (!p) { set.delete(k); continue; }
      if (now - p.updatedAt > (this.opts.ttlMs ?? SWIM_PLAN_TTL_MS)) { this.remove(k); continue; }
      if (!includeBare && ((!p.departure && !p.arrival) || droppedPlanOver(p, now))) continue;
      if (!best || p.updatedAt > best.updatedAt) best = p;
    }
    return best;
  }

  evict(now = Date.now()): void {
    const ttl = this.opts.ttlMs ?? SWIM_PLAN_TTL_MS;
    const max = this.opts.max ?? SWIM_STORE_MAX;
    // iterate the Map itself (deleting the visited entry is safe): the
    // previous Array.from(entries()) copied the WHOLE store (up to 20k
    // entries) on every upsert — ~90 SFDPS payloads/s × ~7 flights each made
    // that the server's largest steady allocation stream (GC churn)
    for (const [k, p] of this.byKey) {
      if (now - p.updatedAt > ttl) this.remove(k);
      else break; // LRU order: the rest are newer
    }
    while (this.byKey.size > max) {
      const oldest = this.byKey.keys().next().value;
      if (oldest === undefined) break;
      this.remove(oldest);
    }
  }
}

// ── 4. SFDPS payload handling + counters ────────────────────────────────────
export const SFDPS_ENV_PREFIX = "SWIM_SFDPS";

export interface SfdpsCounters {
  byService: Record<SfdpsService, number>;
  /** flight messages by SFDPS source code (FH, AH, HZ, OH, ...; bounded) */
  flightByType: Record<string, number>;
  fullParses: number;
  lightParses: number;
  parseErrors: number;
}

const counters: SfdpsCounters = {
  byService: { FLIGHT: 0, AIRSPACE_AIXM: 0, GENERAL_MESSAGE: 0, STATUS: 0, UNKNOWN: 0 },
  flightByType: {}, fullParses: 0, lightParses: 0, parseErrors: 0,
};

function countFlightType(code: string | null) {
  let k = code && /^[A-Z]{2,3}$/.test(code) ? code : "OTHER";
  if (!(k in counters.flightByType) && Object.keys(counters.flightByType).length >= 32) k = "OTHER";
  counters.flightByType[k] = (counters.flightByType[k] || 0) + 1;
}

/** Route one SFDPS payload: flights into the store, every other service
 *  counted and ignored. Returns flight messages applied. Never throws. */
export function handleSfdpsPayload(payload: string, store: SwimPlanStore, now = Date.now()): number {
  let service: SfdpsService;
  try { service = classifySfdpsPayload(payload); } catch { service = "UNKNOWN"; }
  counters.byService[service]++;
  if (service !== "FLIGHT") return 0;
  let applied = 0;
  let chunks: Array<{ chunk: string; messageTag: string | null }>;
  try { chunks = flightChunks(payload); } catch { counters.parseErrors++; return 0; }
  for (const { chunk, messageTag } of chunks) {
    try {
      const source = sourceOf(chunk, messageTag);
      countFlightType(source);
      let msgs: SwimFlightMessage[];
      if (needsFullParse(chunk, source)) {
        counters.fullParses++;
        // re-wrap in the message tag so message-level attributes still apply
        msgs = parseSfdpsMessages(messageTag ? `${messageTag}${chunk}</message>` : chunk);
      } else {
        counters.lightParses++;
        const f = lightFlight(chunk, messageTag);
        msgs = f ? [f] : [];
      }
      for (const f of msgs) { store.upsert(f, now); applied++; }
    } catch {
      counters.parseErrors++;
    }
  }
  return applied;
}

export function sfdpsCounters(): SfdpsCounters {
  return { ...counters, byService: { ...counters.byService }, flightByType: { ...counters.flightByType } };
}

/** SFDPS streams ~85 msg/s around the clock (163k messages in a 32-min-old
 *  process, live 2026-10-14): 10 silent minutes is a dead flow, never a
 *  quiet one — the connector's stall watchdog restarts the session (ops
 *  auto-fix). */
export const SFDPS_STALL_MS = 10 * 60_000;

/** Start the SFDPS consumer (no-op unless all SWIM_SFDPS_* env vars exist). */
export function startSfdps(
  store: SwimPlanStore,
  opts: Omit<Partial<SwimProductOptions>, "onPayload" | "product" | "envPrefix"> = {},
): Promise<SwimConnectorHandle> {
  return startSwimProduct({
    stallMs: SFDPS_STALL_MS,
    ...opts,
    product: "SFDPS",
    envPrefix: SFDPS_ENV_PREFIX,
    onPayload: (payload, now) => { handleSfdpsPayload(payload, store, now); },
  });
}

export function sfdpsStatus(store?: SwimPlanStore) {
  return { ...swimProductStatus("SFDPS", SFDPS_ENV_PREFIX), counters: sfdpsCounters(), storeSize: store?.size ?? 0, routeShape: routeShapeSamples() };
}

/** test seam */
export function _resetSfdpsCountersForTests(): void {
  counters.byService = { FLIGHT: 0, AIRSPACE_AIXM: 0, GENERAL_MESSAGE: 0, STATUS: 0, UNKNOWN: 0 };
  counters.flightByType = {}; counters.fullParses = 0; counters.lightParses = 0; counters.parseErrors = 0;
  routeShapes.clear(); routeShapeCounters.placed = 0; routeShapeCounters.expandedNoPoints = 0; routeShapeCounters.noExpanded = 0; routeShapeCounters.airwayExpanded = 0; routeShapeCounters.directFixPlaced = 0; routeShapeCounters.radialPlaced = 0; routeShapeCounters.corridorPlaced = 0;
  for (const k of Object.keys(unplacedReasonCounters) as UnplacedReason[]) unplacedReasonCounters[k] = 0;
  unresolvedTokenCounts.clear(); unresolvedTexts.length = 0;
  for (const k of Object.keys(fewFixesProfileCounters) as (keyof typeof fewFixesProfileCounters)[]) fewFixesProfileCounters[k] = 0;
  for (const k of Object.keys(parserShadowCounters) as (keyof typeof parserShadowCounters)[]) parserShadowCounters[k] = 0;
}
