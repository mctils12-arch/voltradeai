// mapSearch.ts — the one search field on the map (GridVision overhaul,
// Workstream C item 3, first slice, 2026-12-10). Pure: the typed text plus
// what the page ALREADY holds, in, ranked result groups out. Every kind is
// answered by an existing finder or table, never a second implementation:
//
//   airline    AIRLINE_PRESETS (lib/air/airFilter.ts): names and ICAO codes.
//              Selecting applies the callsign filter and "take me there"
//              (GET /api/data/aircraft/group + fleetClusters).
//   plane      the rows the map has loaded in view (the same rows the Legend's
//              plane finder, datamap findPlaneCb, searches first), labelled
//              "in view"; plus one "find anywhere" entry that hands the text
//              to that same finder, whose server lookup is
//              GET /api/data/aircraft/find (lib/air/planeFind.ts).
//   satellite  searchSats (lib/orbital/satFind.ts) over the GP catalog the
//              page loaded for the Satellites layer; while it is not
//              loaded, one entry turns the layer on and then opens the match.
//   airport    AIRPORT_COORDS (lib/faaAirports.ts): the curated table of
//              major US airports the FAA status layer places events with.
//
//   ship       GET /api/data/vessels/find (server/vesselFind.ts, second slice
//              2026-12-11): the vessel positions the server already holds, by
//              name or MMSI; the request rule is in shipFind.ts.
//
// NOT HERE, and why: facilities and places (no lookup exists on the page or the server, and a
// geocoder is an outside service the owner decides on).
//
// ICONS come from the map's own registry (lib/mapIcons.ts names, drawn with
// iconDataURL by the sheet). Satellites have no registry symbol (the orbital
// layer draws GPU points), so their group carries none rather than a made-up
// one.

import { airportCode } from "../air/airportCode";
import { AIRLINE_PRESETS, type AirlinePreset } from "../air/airFilter";
import { AIRCRAFT_ICON, VESSEL_ICON } from "../mapIcons";
import { shipIcon, shipSubtitle, type ShipHit } from "./shipFind";
import type { ReplayTarget } from "./searchReplay";
import { tokenColor } from "../designTokens";
import { searchSats } from "../orbital/satFind";
import type { GpRecord } from "../orbital/tle";
import type { AirportCoord } from "../faaAirports";

export type SearchKind = "airline" | "plane" | "ship" | "airport" | "satellite";

export type SearchAction =
  | { type: "airline"; prefix: string; label: string }
  | { type: "plane"; q: string }
  | { type: "satellite"; index: number }
  | { type: "satLayer"; q: string }
  | { type: "ship"; hit: ShipHit }
  | { type: "airport"; code: string; lat: number; lon: number };

export type AirportPick = Pick<Extract<SearchAction, { type: "airport" }>, "code" | "lat" | "lon">;

export interface SearchResult {
  key: string;
  kind: SearchKind;
  title: string;
  subtitle: string;
  /** "in view" = only what the map has loaded in the current view */
  scope: "presets" | "in view" | "anywhere" | "catalog" | "table" | "server" | "layer off";
  score: number;
  action: SearchAction;
  /** a per-result registry icon (ships: by class), else the group's */
  icon?: string;
  /** this result's Replay target (one plane in view, one ship): searchReplay.ts */
  replay?: ReplayTarget | null;
}

export interface SearchGroup {
  kind: SearchKind;
  label: string;
  /** registry icon name (lib/mapIcons.ts), null when the kind has none */
  icon: string | null;
  iconColor: string;
  /** results in this group (all of them; the sheet may show fewer) */
  count: number;
  results: SearchResult[];
  note: string | null;
}

export interface PlaneRowLike {
  icao24?: string | null;
  callsign?: string | null;
  registration?: string | null;
  type?: string | null;
}

export interface SearchSources {
  airlines?: readonly AirlinePreset[];
  /** the aircraft rows the map has loaded (in view) */
  planesInView: readonly PlaneRowLike[];
  /** the Satellites layer's GP catalog; null while not loaded */
  satCatalog: readonly GpRecord[] | null;
  airports: Readonly<Record<string, AirportCoord>>;
  /** the ship lookup's hits for this query (GET /api/data/vessels/find), null when not asked */
  ships?: readonly ShipHit[] | null;
  /** the ship lookup's own note (what the server can see) */
  shipNote?: string | null;
  /** the ship lookup for this query has been asked and has not answered */
  shipsPending?: boolean;
}

export interface SearchAnswer {
  query: string;
  groups: SearchGroup[];
  /** kinds that could not be searched right now, in words */
  unavailable: string[];
}

export const MIN_QUERY = 2;
export const PER_KIND = 5;
const KIND_ORDER: SearchKind[] = ["airline", "plane", "ship", "airport", "satellite"];
// a tail, callsign or hex: 3-8 letters, digits or dashes with at least one digit, or a 6-character hex;
// a plain word ("AMERICAN", "CHICAGO") is not sent to the plane finder
const PLANE_TEXT = /^(?=[A-Z0-9-]{3,8}$)(?:.*[0-9].*|[0-9A-F]{6})$/;

/** 3 exact · 2 starts with · 1 a word starts with · 0.5 contains · 0 no match */
export function matchScore(text: string | null | undefined, q: string): number {
  const t = String(text ?? "").toUpperCase().trim();
  if (!t || !q) return 0;
  if (t === q) return 3;
  if (t.startsWith(q)) return 2;
  if (t.split(/[\s/().,-]+/).some((w) => w.startsWith(q))) return 1;
  if (q.length >= 3 && t.includes(q)) return 0.5;
  return 0;
}

const best = (...s: number[]) => Math.max(0, ...s);

function airlineResults(q: string, presets: readonly AirlinePreset[]): SearchResult[] {
  const out: SearchResult[] = [];
  for (const p of presets) {
    const s = best(matchScore(p.prefix, q), matchScore(p.label, q));
    if (!s) continue;
    out.push({
      key: `airline:${p.prefix}`, kind: "airline", title: p.label, subtitle: `callsigns ${p.prefix}* · where they are worldwide`,
      scope: "presets", score: s, action: { type: "airline", prefix: p.prefix, label: p.label },
    });
  }
  return out;
}

function planeResults(q: string, rows: readonly PlaneRowLike[]): SearchResult[] {
  const out: SearchResult[] = [];
  const seen = new Set<string>();
  let exact = false;
  for (const r of rows) {
    const hex = String(r.icao24 || "").toUpperCase();
    const s = best(matchScore(r.registration, q), matchScore(r.callsign, q), matchScore(hex, q) >= 2 ? matchScore(hex, q) : 0);
    if (s < 2) continue; // tail, callsign or hex: exact or starts-with only
    const id = hex || String(r.callsign || r.registration);
    if (seen.has(id)) continue;
    seen.add(id);
    if (s === 3) exact = true;
    const name = String(r.callsign || r.registration || hex).trim();
    // the finder takes the most specific text it will match first
    const findText = String(r.registration || r.callsign || hex).trim().toUpperCase();
    out.push({
      key: `plane:${id}`, kind: "plane", title: name,
      subtitle: [r.registration && r.registration !== name ? r.registration : null, r.type, hex ? `hex ${hex.toLowerCase()}` : null, "in view"].filter(Boolean).join(" · "),
      scope: "in view", score: s, action: { type: "plane", q: findText },
      // a replay needs a real icao24 (the Time Machine refuses anything else): no entry otherwise
      replay: /^[0-9A-F]{6}$/.test(hex) ? { kind: "plane", hex: hex.toLowerCase(), label: name } : null,
    });
  }
  out.sort((a, b) => b.score - a.score || a.title.localeCompare(b.title));
  // not (exactly) in view: the Legend finder's server lookup, anywhere
  if (!exact && PLANE_TEXT.test(q)) {
    out.push({
      key: `plane-anywhere:${q}`, kind: "plane", title: `Find ${q} anywhere`,
      subtitle: "tail number, callsign or hex: the worldwide feed, the tracked list and one provider lookup",
      scope: "anywhere", score: 1, action: { type: "plane", q },
    });
  }
  return out;
}

function shipResult(h: ShipHit, q: string): SearchResult {
  // the server ranked them (exact, starts with, word, contains; freshest first): keep its order
  const s = h.mmsi === q || h.name.toUpperCase() === q ? 3 : h.name.toUpperCase().startsWith(q) || h.mmsi.startsWith(q) ? 2 : 1;
  return {
    key: `ship:${h.mmsi}`, kind: "ship", title: h.name, subtitle: shipSubtitle(h),
    scope: "server", score: s, action: { type: "ship", hit: h }, icon: shipIcon(h),
    replay: { kind: "ship", mmsi: h.mmsi, label: h.name },
  };
}

function airportResults(q: string, table: Readonly<Record<string, AirportCoord>>): SearchResult[] {
  const out: SearchResult[] = [];
  const exact = airportCode(q, table); // "KCLT" as well as "CLT"
  for (const [code, a] of Object.entries(table)) {
    const s = best(code === exact ? 3 : 0, matchScore(code, q), matchScore(a.name, q), matchScore(a.city, q) ? Math.min(1, matchScore(a.city, q)) : 0);
    if (!s) continue;
    out.push({
      key: `airport:${code}`, kind: "airport", title: `${code} · ${a.name}`, subtitle: `${a.city}, ${a.state}`,
      scope: "table", score: s, action: { type: "airport", code, lat: a.lat, lon: a.lon },
    });
  }
  return out.sort((a, b) => b.score - a.score || a.title.localeCompare(b.title));
}

/** names people use that the catalogue does not */
const SAT_ALIAS: Readonly<Record<string, string>> = { HUBBLE: "HST", "SPACE STATION": "ISS", "INTERNATIONAL SPACE STATION": "ISS", TIANGONG: "CSS (" };
const SAT_WORD = /^(ISS|HST|HUBBLE|TIANGONG|(INTERNATIONAL )?SPACE STATION|STARLINK|ONEWEB|IRIDIUM|GLOBALSTAR|INTELSAT|INMARSAT|ORBCOMM|NAVSTAR|GPS|GALILEO|BEIDOU|GLONASS|NOAA|GOES|LANDSAT|SENTINEL|COSMOS|SKYSAT|SATELLITE)\b/;

/** The Satellites layer is off, so its catalogue is not here: one entry that turns it on. First for a name that is a
 *  satellite's; otherwise only when nothing else matched, and never while the ship lookup may still answer. */
function satLayerOffer(q: string, src: SearchSources, others: number): SearchResult[] {
  const sure = SAT_WORD.test(q);
  if (src.satCatalog || (!sure && (others > 0 || src.shipsPending || q.length < 3))) return [];
  return [{
    key: "sat-layer", kind: "satellite", title: `Turn on Satellites to find ${q}`, subtitle: "loads the satellite list, then opens the match",
    scope: "layer off", score: sure ? 2.5 : 0.4, action: { type: "satLayer", q },
  }];
}

/** The best satellite for a typed name, once the catalogue is here. */
export function bestSat(gp: readonly GpRecord[], text: string): number | null {
  const a = satelliteResults(text.trim().toUpperCase(), gp)[0]?.action;
  return a?.type === "satellite" ? a.index : null;
}

function satelliteResults(typed: string, gp: readonly GpRecord[]): SearchResult[] {
  const q = SAT_ALIAS[typed] ?? typed;
  return searchSats(gp as GpRecord[], q).map((h) => {
    const s = best(matchScore(h.name, q), String(h.noradId) === q ? 3 : 0, 0.5);
    return {
      key: `sat:${h.noradId}`, kind: "satellite" as const, title: h.name, subtitle: `NORAD ${h.noradId}`,
      scope: "catalog" as const, score: s, action: { type: "satellite" as const, index: h.index },
    };
  }).sort((a, b) => b.score - a.score || a.title.localeCompare(b.title));
}

const GROUP_META: Record<SearchKind, { label: string; icon: string | null; color: string }> = {
  airline: { label: "Airlines", icon: AIRCRAFT_ICON.jet, color: tokenColor("--accent") },
  plane: { label: "Planes", icon: AIRCRAFT_ICON.unknown, color: tokenColor("--accent") },
  airport: { label: "Airports", icon: "vt-airport", color: tokenColor("--text-secondary") },
  satellite: { label: "Satellites", icon: null, color: tokenColor("--accent-purple") },
  ship: { label: "Ships", icon: VESSEL_ICON.other, color: tokenColor("--accent-bright") },
};

/** The ranked groups for the typed text. */
export function searchMap(query: string, src: SearchSources, perKind = PER_KIND): SearchAnswer {
  const q = query.trim().toUpperCase();
  const unavailable: string[] = [];
  if (src.ships == null) unavailable.push("ships (type 4 or more letters of a ship's name, or 5 to 9 digits of its MMSI)");
  const satsOff = "satellites (turn on the Satellites layer to search its catalogue)";
  if (q.length < MIN_QUERY) return { query: q, groups: [], unavailable: src.satCatalog ? unavailable : [satsOff, ...unavailable] };
  const byKind: Record<SearchKind, SearchResult[]> = {
    airline: airlineResults(q, src.airlines ?? AIRLINE_PRESETS),
    plane: planeResults(q, src.planesInView),
    airport: airportResults(q, src.airports),
    satellite: src.satCatalog ? satelliteResults(q, src.satCatalog) : [],
    ship: (src.ships ?? []).map((h) => shipResult(h, q)),
  };
  byKind.satellite.push(...satLayerOffer(q, src, Object.values(byKind).reduce((n, r) => n + r.length, 0)));
  if (!src.satCatalog && !byKind.satellite.length) unavailable.unshift(satsOff); // the entry says it otherwise
  const groups: SearchGroup[] = [];
  for (const kind of KIND_ORDER) {
    const all = byKind[kind];
    if (!all.length) continue;
    const meta = GROUP_META[kind];
    const inView = all.filter((r) => r.scope === "in view").length;
    groups.push({
      kind, label: meta.label, icon: meta.icon, iconColor: meta.color, count: all.length,
      results: all.slice(0, perKind),
      note: kind === "plane" && inView ? `${inView} in view (the planes the map has loaded here, not the world)`
        : kind === "airport" ? "major US airports (the FAA status table)"
          : kind === "ship" ? (src.shipNote ?? null)
          : kind === "satellite" && all.length >= 8 ? "first 8 catalogue matches" : null,
    });
  }
  // the group with the best match first; ties keep the kind order
  const top = (g: SearchGroup) => Math.max(...g.results.map((r) => r.score));
  groups.sort((a, b) => top(b) - top(a) || KIND_ORDER.indexOf(a.kind) - KIND_ORDER.indexOf(b.kind));
  return { query: q, groups, unavailable };
}

/** The flat option list the keyboard walks (group order, result order). */
export function flatResults(a: SearchAnswer): SearchResult[] {
  return a.groups.flatMap((g) => g.results);
}

/** What Enter opens. The list follows the typing a moment later: when it is still the last text's, the typed text is
 *  searched now, so a quick Enter never opens a result for something the person has typed over. */
export function enterPick(
  s: { typed: string; listed: string; list: readonly SearchResult[]; active: number }, searchNow: (q: string) => readonly SearchResult[],
): SearchResult | null {
  if (s.typed.trim() === s.listed.trim()) return s.list[s.active] ?? s.list[0] ?? null;
  return searchNow(s.typed)[0] ?? null;
}

/** "/" or Ctrl/Cmd-K focuses the field, unless another field has focus. */
export function isSearchHotkey(e: { key: string; ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean }, focusedTag: string | null, focusedEditable: boolean): boolean {
  const typing = focusedEditable || focusedTag === "INPUT" || focusedTag === "TEXTAREA" || focusedTag === "SELECT";
  if (typing) return false;
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey) return true;
  return (e.key === "k" || e.key === "K") && (!!e.ctrlKey || !!e.metaKey) && !e.altKey;
}

/** Arrow-key movement over n options, wrapping; -1 = none active. */
export function moveActive(active: number, n: number, dir: 1 | -1): number {
  if (n <= 0) return -1;
  if (active < 0) return dir === 1 ? 0 : n - 1;
  return (active + dir + n) % n;
}
