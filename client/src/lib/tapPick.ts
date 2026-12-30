// WHAT A TAP PICKS (owner 2026-12-27: "hard to tell what ur click on and then
// it click on the wrong thing").
//
// Before this every layer listened for clicks by itself and all of them
// answered, so the last one to open a card won; a dot counted only when its
// painted pixels were hit, while a line up to 18 px away took the tap.
//
// Now one decision is made per tap, before any layer hears of it: everything
// drawn near the finger is measured in screen pixels, and
//   1. the nearest point wins (a moving one is given 3 px),
//   2. a line wins over a point only when it is clearly nearer,
//   3. a name written on the map (a town, a bay) wins only when no point and no line is near,
//   4. an area only when there is no name either.
// Several about as near as each other: where they are at different heights the
// one in front is meant, the one nearest the eye on the way down. From space
// that is a satellite, from above the clouds a plane, close in what stands on
// the ground; what flies above the eye comes last. Several at one height: the
// reader is asked, never guessed for. A second tap on the picked thing lists
// what else is there.
// The decision travels on the browser's own event (`__vtPick`); each layer's
// handler answers only when it is the one chosen.
//
// Pure: the map and the custom layers come in as small interfaces.

import { clickTargetFor } from "./mapInteractions";
import { clickTargetCandidates, humanizeLayerId, isNotAPick, type LinePickFeature } from "./linePick";
import { pickLabel } from "./pickLabels";
import { LEAD_ICON, standingLift } from "./standingSymbols";

export interface Pt { x: number; y: number }
export type PickKind = "own" | "point" | "line" | "name" | "area";
export interface Candidate {
  kind: PickKind;
  /** a map layer's id, or the custom layer's name for "own" */
  layerId: string;
  /** screen pixels from the finger */
  dist: number;
  moving: boolean;
  /** what the reader could not tell apart in a list has one key: a thing drawn twice, two unnamed roads side by side */
  key: string;
  label: string;
  /** the layer's name for people */
  layer: string;
  features?: LinePickFeature[];
  handler?: (e: unknown) => void;
  /** "own": the custom layer's index */
  index?: number;
  at?: [number, number];
  /** the tap is on its picture, not just near it */
  on?: boolean;
  /** metres above the ground or the sea; below it is negative, unknown is the ground */
  height?: number;
  /** the height is its own, not only its layer's */
  measured?: boolean;
}
/** the decision on the event: one thing, or a list the reader chooses from */
export type TapPick = Candidate | { kind: "list"; items: Candidate[] };
export type PickedEvent = { __vtPick?: TapPick; __vtAirClaim?: boolean; __vtFeatClaim?: boolean };

/** a click another handler has answered, or that was decided for another thing */
export const taken = (oe: PickedEvent | undefined | null): boolean => !!(oe?.__vtAirClaim || oe?.__vtFeatClaim || oe?.__vtPick);
/** the custom layer `id`'s part in this tap: its index, null when the tap is something else's, undefined when undecided */
export function ownPick(oe: PickedEvent | undefined | null, id: string): number | null | undefined {
  const p = oe?.__vtPick;
  return !p ? undefined : p.kind === "own" && p.layerId === id ? p.index ?? null : null;
}

// ── custom layers (planes in 3D, satellites, space junk) ──
export interface OwnHit { index: number; dist: number; label: string; height?: number }
type OwnPicker = { name: string; near: (p: Pt, r: number, max: number) => OwnHit[] };
const own = new WeakMap<object, Map<string, OwnPicker>>();
export function registerOwnPicker(map: object, id: string, picker: OwnPicker): () => void {
  let m = own.get(map);
  if (!m) own.set(map, (m = new Map()));
  m.set(id, picker);
  return () => { if (m!.get(id) === picker) m!.delete(id); };
}

// ── what is near ──
export interface PickMap {
  /** a spot as [x, y] or a box: MapLibre takes a plain { x, y } for options and answers for the whole screen */
  queryRenderedFeatures(at: [number, number] | [[number, number], [number, number]], options?: { layers: string[] }): LinePickFeature[];
  getLayersOrder?(): string[];
  getLayer?(id: string): unknown;
  getZoom?(): number;
  getPaintProperty(id: string, name: string): unknown;
  getLayoutProperty(id: string, name: string): unknown;
  project(ll: [number, number]): Pt;
  unproject(p: [number, number]): { lng: number; lat: number };
}
export const reach = (coarse: boolean) => coarse
  ? { point: 22, line: 18, lineOverArea: 9, close: 5, lead: 6, sure: 12 }
  : { point: 11, line: 10, lineOverArea: 5, close: 3, lead: 4, sure: 7 };

const NOT_THINGS = /^(vt-trace|vt-picked|trail-)|-veclines$/; // a trail, and the line from a plane or ship to where it is heading
/** lines that cross everything: the line picker still names them where nothing else is near */
const BACKDROP = /^(ne-|tz-|daynight)/;
const MOVING = /^(aircraft|vessels|trains)-sym/;
const OPACITY: Record<string, string> = { symbol: "icon-opacity", circle: "circle-opacity", line: "line-opacity", fill: "fill-opacity", "fill-extrusion": "fill-extrusion-opacity" };

const str = (v: unknown): string => (typeof v === "string" || typeof v === "number" ? String(v).trim() : "");
const NAME_KEYS = ["callsign", "name", "Name", "NAME", "title", "label", "headline", "event", "vessel_name", "ship_name", "facility", "station", "city", "place", "reg", "icao24", "ident", "icao", "iata", "code", "mmsi", "route", "train"];
/** the feature's own name; "" when its source gives none */
export function featureLabel(p: Record<string, unknown> | null | undefined): string {
  for (const k of NAME_KEYS) { const s = str(p?.[k]); if (s) return s.length > 60 ? `${s.slice(0, 57)}…` : s; }
  const id = str(p?.id);
  const cable = /^t:([a-z][\w-]*):/.exec(id)?.[1]; // a sea cable's id holds its name: "t:marea:197:0:0"
  if (cable) return cable[0].toUpperCase() + cable.slice(1).replace(/-/g, " ");
  return /[a-z]/i.test(id) && !id.includes(":") ? id : ""; // a bare number names nothing
}

/** Distance from the tap to a line, in pixels, on the map's own slope there. */
export function lineDistance(map: PickMap, p: Pt, geometry: LinePickFeature["geometry"]): number {
  const o = map.unproject([p.x, p.y]), e = 1e-3;
  const p0 = map.project([o.lng, o.lat]), px = map.project([o.lng + e, o.lat]), py = map.project([o.lng, o.lat + e]);
  const ax = (px.x - p0.x) / e, ay = (px.y - p0.y) / e, bx = (py.x - p0.x) / e, by = (py.y - p0.y) / e;
  let best = Infinity;
  const run = (c: number[][]) => {
    let lx = NaN, ly = NaN;
    for (const [lng, lat] of c) {
      const dl = lng - o.lng, dp = lat - o.lat, x = ax * dl + bx * dp, y = ay * dl + by * dp;
      if (Number.isFinite(lx)) {
        const vx = x - lx, vy = y - ly, n = vx * vx + vy * vy;
        const t = n > 0 ? Math.max(0, Math.min(1, -(lx * vx + ly * vy) / n)) : 0;
        best = Math.min(best, Math.hypot(lx + t * vx, ly + t * vy));
      }
      lx = x; ly = y;
    }
  };
  const walk = (c: unknown): void => {
    if (!Array.isArray(c) || !c.length) return;
    if (Array.isArray(c[0]) && typeof c[0][0] === "number") run(c as number[][]); else c.forEach(walk);
  };
  walk(geometry?.coordinates);
  return best;
}

/** the middle of a drawn outline: where the ring of a picked solid goes */
function middleOf(c: unknown): [number, number] | undefined {
  let w = Infinity, e = -Infinity, s = Infinity, n = -Infinity;
  const walk = (v: unknown): void => {
    if (!Array.isArray(v)) return;
    if (typeof v[0] !== "number") { v.forEach(walk); return; }
    w = Math.min(w, v[0]); e = Math.max(e, v[0]); s = Math.min(s, v[1]); n = Math.max(n, v[1]);
  };
  walk(c);
  return w <= e ? [(w + e) / 2, (s + n) / 2] : undefined;
}

const ids = new WeakMap<object, number>();
let nextId = 1;
const handlerId = (h: object | undefined): number => { if (!h) return 0; let n = ids.get(h); if (!n) ids.set(h, (n = nextId++)); return n; };

/** a plane's own broadcast height (lib/air: `alt` in metres, `ground`); undefined for everything else */
function ownHeight(id: string, p: Record<string, unknown> | null | undefined): number | undefined {
  if (!id.startsWith("aircraft")) return undefined;
  return p?.ground === true ? 0 : typeof p?.alt === "number" ? p.alt : undefined;
}

interface DrawnLayer { type?: string; isHidden?: (zoom: number) => boolean }
/** The layers a pick can come from: drawn at this zoom, and of a kind that opens something. MapLibre works
 *  out every property of every feature near the spot for each layer it is asked about, so ask no others.
 *  null where the map doesn't say. */
export function askable(map: PickMap): string[] | null {
  if (!map.getLayersOrder || !map.getLayer || !map.getZoom) return null;
  const zoom = map.getZoom(), ids: string[] = [];
  for (const id of map.getLayersOrder()) {
    const l = map.getLayer(id) as DrawnLayer | undefined;
    if (!l || typeof l.isHidden !== "function") { if (l?.type === "custom") continue; return null; }
    if (l.type === "custom" || l.type === "raster" || l.type === "hillshade" || l.type === "background" || l.type === "color-relief" || l.isHidden(zoom) || NOT_THINGS.test(id) || BACKDROP.test(id)) continue;
    if (l.type === "line" || clickTargetFor(map, id)) ids.push(id);
  }
  return ids;
}

/** Everything that can be picked near `p`, nearest first within its kind. */
export function candidatesAt(map: PickMap, p: Pt, coarse: boolean, layerName: (layerId: string) => string, layerHeight?: (layerId: string) => number | undefined): Candidate[] {
  const R = reach(coarse), r = Math.max(R.point, R.line);
  const layers = askable(map);
  const box: [[number, number], [number, number]] = [[p.x - r, p.y - r], [p.x + r, p.y + r]];
  const near = (!layers ? map.queryRenderedFeatures(box) : layers.length ? map.queryRenderedFeatures(box, { layers }) : null) ?? [];
  // painted at the very spot, the top one first
  const under = new Map<string, number>();
  const found = layers && Array.from(new Set(near.map((f) => f.layer?.id ?? "").filter(Boolean)));
  if (near.length) for (const f of (found ? map.queryRenderedFeatures([p.x, p.y], { layers: found }) : map.queryRenderedFeatures([p.x, p.y])) ?? []) if (!under.has(sameThing(f))) under.set(sameThing(f), under.size);
  const seen = new Map<string, boolean>();
  const drawn = (id: string, type: string) => {
    let v = seen.get(id);
    if (v === undefined) seen.set(id, (v = map.getPaintProperty(id, OPACITY[type] ?? "") !== 0));
    return v;
  };
  const named = (id: string) => !!map.getLayoutProperty(id, "text-field");
  // on the tilted map a city's name hangs on a thin line: still only a name
  const onlyName = (id: string) => { const image = map.getLayoutProperty(id, "icon-image"); return named(id) && (!image || image === LEAD_ICON); };
  const by = new Map<string, Candidate>();
  const add = (c: Candidate) => {
    const was = by.get(c.key);
    if (!was || RANK[c.kind] < RANK[was.kind] || (c.kind === was.kind && c.dist < was.dist)) by.set(c.key, c);
  };
  for (const f of near) {
    const id = f.layer?.id ?? "", type = f.layer?.type ?? "";
    if (!id || NOT_THINGS.test(id) || isNotAPick(id) || BACKDROP.test(id) || !drawn(id, type)) continue;
    // a solid stands on the ground like a mark does: a tank beside an airport is meant, not the airfield round it
    const solid = type === "fill-extrusion";
    const kind: PickKind = solid ? "point" : type === "line" ? "line" : type.startsWith("fill") ? "area" : type === "symbol" && onlyName(id) ? "name" : "point";
    const handler = kind === "line" ? clickTargetCandidates(id).map((c) => clickTargetFor(map, c)).find(Boolean) : clickTargetFor(map, id);
    if (!handler && kind !== "line") continue; // a label, or a picture: nothing opens
    const top = under.get(sameThing(f)), hit = top !== undefined;
    const g = f.geometry?.type === "Point" ? (f.geometry.coordinates as [number, number]) : solid ? middleOf(f.geometry?.coordinates) : undefined;
    let dist: number;
    if (kind === "area" || solid) { if (!hit) continue; dist = top * 1e-3; }
    else if (kind === "line") dist = hit ? top * 1e-3 : lineDistance(map, p, f.geometry); // on several: the top one first
    else {
      // a standing symbol (lib/standingSymbols.ts) is the line from its spot up to the middle of its sign
      const q = g && map.project(g), lift = q ? standingLift(f.layer) : 0;
      dist = q ? Math.hypot(q.x - p.x, Math.max(0, p.y - q.y, q.y - lift - p.y)) : Infinity;
      if (hit && lift) dist = Math.min(dist, R.close);
      if (hit && kind === "name") dist = top * 1e-3; else if (hit && dist > R.point && named(id)) dist = R.point; // on its name, away from its mark
    }
    if (dist > (kind === "line" ? R.line : R.point)) continue;
    const label = pickLabel(id, f.properties) || featureLabel(f.properties), layer = layerName(id), own = ownHeight(id, f.properties);
    add({ kind, layerId: id, dist, moving: MOVING.test(id), key: `${handlerId(handler) || id}|${label}`, label: label || layer, layer, features: [f], handler, at: g, on: hit, height: own ?? layerHeight?.(id), measured: own !== undefined });
  }
  own.get(map)?.forEach((picker, id) => {
    for (const h of picker.near(p, R.point, 6)) add({ kind: "own", layerId: id, dist: h.dist, moving: true, key: `${id}#${h.index}`, label: h.label, layer: picker.name, index: h.index, height: h.height ?? layerHeight?.(id), measured: h.height !== undefined });
  });
  return Array.from(by.values()).sort((a, b) => RANK[a.kind] - RANK[b.kind] || score(a) - score(b));
}

/** The picked thing stands where its ring is, `q`: an icon is not found again until the map has placed it after a move. */
export function withPicked(all: Candidate[], picked: Candidate | null | undefined, q: Pt | null, p: Pt, coarse: boolean): Candidate[] {
  const dist = q ? Math.hypot(q.x - p.x, q.y - p.y) : Infinity;
  if (!picked || dist > reach(coarse).sure || all.some((c) => c.key === picked.key)) return all;
  return [...all, { ...picked, dist }].sort((a, b) => RANK[a.kind] - RANK[b.kind] || score(a) - score(b));
}

const RANK: Record<PickKind, number> = { own: 0, point: 0, line: 1, name: 2, area: 3 };
const score = (c: Candidate): number => c.dist - (c.moving ? 3 : 0);
const propsKey = (f: LinePickFeature): string => JSON.stringify(f.properties ?? {}).slice(0, 300);
const sameThing = (f: LinePickFeature): string => `${f.layer?.id}|${propsKey(f)}`;
export const MAX_LIST = 8;

/** The look under a moving mouse: every 70 ms, or, where the last one took long, once the mouse rests.
 *  With every layer on one took 0.25 to 0.31 s, and a mouse on its way got 7 to 9 frames a second (2026-12-28). */
export const HOVER_MS = 70, REST_MS = 110, LONG_LOOK_MS = 16;
export const lookPace = (lastTookMs: number): { after: number; atRest: boolean } => (lastTookMs > LONG_LOOK_MS ? { after: REST_MS, atRest: true } : { after: HOVER_MS, atRest: false });

/** How far in front a thing is for an eye `eyeM` above the ground: in space 3, in the air 2, on the ground 1, under it 0; above the eye -1. */
export function inFront(c: Pick<Candidate, "height">, eyeM: number): number {
  const h = c.height ?? 0;
  if (h > 100 && h > eyeM) return -1;
  return h >= 100_000 ? 3 : h > 100 ? 2 : h >= 0 ? 1 : 0;
}

/** One thing, a list to choose from, or null: nothing that can be picked is near. */
export function decide(all: readonly Candidate[], coarse: boolean, eyeM = Infinity): TapPick | null {
  const R = reach(coarse);
  const points = all.filter((c) => RANK[c.kind] === 0), names = all.filter((c) => c.kind === "name"), areas = all.filter((c) => c.kind === "area");
  const lines = all.filter((c) => c.kind === "line" && (!(areas.length || names.length) || c.dist <= R.lineOverArea));
  const p = points[0], l = lines[0];
  // a line wins only where it is clearly nearer; what flies over it holds out further: space junk over a sea cable
  const over = !!l && points.some((c) => c.dist <= R.sure * 1.5 && inFront(c, eyeM) > Math.max(1, inFront(l, eyeM)));
  const first = p && (over || !(l && p.dist > R.sure && l.dist + 8 < p.dist)) ? points : l ? lines : names.length ? names : areas;
  if (!first.length) return null;
  // as near as the best one, as far as a finger can tell; under areas all are
  const close = first === lines ? R.close / 2 : R.close;
  const everything = [...points, ...lines, ...names, ...areas], front = (c: Candidate) => inFront(c, eyeM);
  // areas cover each other whole, so all of them are offered, the one in front first
  if (first === areas) return areas.length === 1 ? areas[0] : listOf([...areas].sort((a, b) => front(b) - front(a)), everything);
  // what is in front may be a little further from the finger than what it flies over: the two pictures overlap
  const near = first.filter((c) => c === first[0] || (c.dist <= R.sure && c.dist - first[0].dist < (first === lines ? close : R.lead)));
  const top = Math.max(...near.map(front)), leader = near.find((c) => front(c) === top)!;
  const tied = first.filter((c) => front(c) >= top && Math.abs(score(c) - score(leader)) < close);
  return tied.length === 1 ? tied[0] : listOf(tied, everything);
}

/** What may answer where something else has the view: at least this far in front, and only right under the tap. */
export interface Held { front: number; coarse: boolean; /** the held thing itself */ not?: (c: Candidate) => boolean }
/** While a satellite has the camera, and on the large picture of a picked plane or ship, what lies behind is not what
 *  was meant: a tap there picks what is in front and right under it, or nothing. */
export function decideHeld(all: readonly Candidate[], h: Held): TapPick {
  const near = h.coarse ? 9 : 6;
  const free = all.filter((c) => RANK[c.kind] === 0 && c.dist <= near && inFront(c, Infinity) >= h.front && !h.not?.(c));
  return decide(free, h.coarse) ?? { kind: "list", items: [] };
}

function listOf(first: Candidate[], all: readonly Candidate[]): TapPick {
  return { kind: "list", items: [...first, ...all.filter((c) => !first.includes(c))].slice(0, MAX_LIST) };
}
/** A second tap on what is already picked: all that is there, or the same thing when it stands alone. */
export function decideAgain(pick: TapPick | null, all: readonly Candidate[], picked: Candidate | null | undefined): TapPick | null {
  if (!pick || pick.kind === "list" || !picked || pick.key !== picked.key || all.length < 2) return pick;
  return listOf([pick], all);
}

/** map layers whose ids don't start with their registry layer's id */
const NAMED_FOR: Record<string, string> = {
  pp: "powerplants", camd_plants: "plant_operations", nrc_reactor: "nrc_reactor_status", nuke: "nucleartests", nukefac: "nukefacilities",
  nukeacc: "nukeaccidents", coalmine: "coal_mine_features", coalterm: "coal_terminals", oremine: "iron_ore_mines", ironsteel: "iron_steel_plants",
  lngshipyard: "lng_shipyards", steelraw: "steel_raw_materials", mil_inst: "military_installations", qh: "quakehistory", wv: "waterviolators",
  storm_outlook: "storm_reports", cushing: "tank_fill",
};

interface RegistryLayer { id: string; name: string; band?: { floorM?: number | null; ceilM?: number | null } }
/** The registry layer a map layer belongs to: the longest id it starts with. */
function layerFinder(registry: ReadonlyArray<RegistryLayer>): (layerId: string) => RegistryLayer | undefined {
  return (layerId) => {
    const flat = layerId.replace(/-/g, "_");
    const starts = (id: string) => flat.startsWith(id) && (flat.length === id.length || flat[id.length] === "_");
    const alias = NAMED_FOR[Object.keys(NAMED_FOR).find(starts) ?? ""];
    let best: RegistryLayer | undefined;
    for (const l of registry) if (l.id === alias || (!alias && starts(l.id) && l.id.length > (best?.id.length ?? 0))) best = l;
    return best;
  };
}
/** The height the registry gives a layer's things: its ceiling, or its floor for what lies under the ground or the sea. */
export function layerHeights(registry: ReadonlyArray<RegistryLayer>): (layerId: string) => number | undefined {
  const find = layerFinder(registry);
  return (layerId) => { const b = find(layerId)?.band; return b?.ceilM === 0 && (b.floorM ?? 0) < 0 ? b.floorM! : b?.ceilM ?? undefined; };
}
export function layerNamer(registry: ReadonlyArray<RegistryLayer>): (layerId: string) => string {
  const find = layerFinder(registry);
  return (layerId) => {
    return find(layerId)?.name.replace(/\s*\(.*$/, "") ?? humanizeLayerId(layerId.replace(/-(sym|sym-lo|pt|pts|fill|line|outline|circle|dots?|icons?|clusters?)$/, ""));
  };
}
