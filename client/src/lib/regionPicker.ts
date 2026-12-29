// REGION PICKER — one control for every layer family that the registry splits
// by region (Mike, 2026-12-15, by voice: the power grid "comes as ~160
// separate toggles … that's a little ridiculous … you could just tap North
// Carolina, South Carolina — click, click, click — and click it off. And have
// off, on, all-on. And for the global ones, by continent, by state, by
// country … something that pops up in the UI like that").
//
// STATE RULE (same as lib/gridMaster.ts): the picker is a VIEW over the
// panel's existing `enabled` map — never parallel state. Every region is still
// its own registry layer (`powergrid_nc`, `powergrid_eu_de`, …); the picker
// only sets those ids. So the map view memory (lib/mapViewMemory.ts), saved
// layer lists, the analyst's toggle_layer and any link that names a
// per-region id keep working unchanged, and only the regions that are on
// fetch tiles (zero-cost-when-off).
//
// DATA-DRIVEN: a family is found from the registry's `group` values, not from
// a list of ids. Every group named `<stem>` or `<stem>_<suffix>` for a stem in
// REGION_FAMILY_STEMS joins that family, so a new continent's group
// (`grid_af`, `grid_oc`, …) appears in the picker the moment the registry
// carries it. Region identity comes from the layer id:
//   powergrid_nc        group grid      → United States / North Carolina
//   powergrid_ca_ab     group grid_ca   → Canada / Alberta
//   powergrid_eu_de     group grid_eu   → Europe / Germany
//   powergrid_oc_au_nsw group grid_oc   → Oceania / AU / NSW (a future shape)
//
// Pure and DOM-free: unit-tested with `npx tsx --test`.

import { gridGroupState, setGridGroup, toggleGridGroup, type GridGroupState } from "./gridMaster";

export interface FamilyLayer {
  id: string;
  name: string;
  group?: string;
  status?: string;
}

/** A layer family split by region. `stem` is the registry group stem. */
export interface RegionFamilySpec {
  stem: string;
  /** family id (also the layer-id prefix every member carries) */
  id: string;
  label: string;
  /** the country a bare `<stem>` group's members belong to */
  bareCountry: string;
  /** layers that draw a whole country or continent as one light picture */
  wholes?: readonly WholeSpec[];
  /** other maps of the same thing, switched beside the regions */
  options?: readonly OptionSpec[];
}

export interface WholeSpec { id: string; name: string; continent: string; country?: string }
/** `short` is how the panel's row says it is on; `also` is what else a person may type to find it */
export interface OptionSpec { id: string; name: string; short: string; sub: string; continent: string; country?: string; also: string }

export const REGION_FAMILY_STEMS: readonly RegionFamilySpec[] = [
  {
    stem: "grid", id: "powergrid", label: "Power grid", bareCountry: "us",
    // ONE SPOT (2026-12-29; owner: "multiple areas for power grids ... should just be like one spot for those"): these
    // seven stood in rows of their own, five under Facilities and an "All power grids" switch above this family
    wholes: [
      { id: "powergrid", name: "United States", continent: "na", country: "us" },
      { id: "powergrid_canada", name: "Canada", continent: "na", country: "ca" },
      { id: "powergrid_southamerica", name: "South America", continent: "sa" },
      { id: "powergrid_europe", name: "Europe", continent: "eu" },
      { id: "powergrid_asia", name: "Asia", continent: "as" },
    ],
    options: [
      { id: "powergrid_hifld", name: "US transmission lines", short: "official US lines", sub: "the government's own map (HIFLD), 69 kV and up", continent: "na", country: "us", also: "official hifld high voltage" },
      { id: "powergrid_hifld_sub", name: "US substations", short: "official US substations", sub: "the government's own map (HIFLD), 69 kV and up", continent: "na", country: "us", also: "official hifld transmission" },
    ],
  },
];

export const CONTINENT_LABELS: Record<string, string> = {
  na: "North America",
  sa: "South America",
  eu: "Europe",
  as: "Asia",
  af: "Africa",
  oc: "Oceania",
};

/** Group suffixes that are a COUNTRY split by subdivision, not a continent. */
const COUNTRY_GROUPS: Record<string, { country: string; continent: string }> = {
  ca: { country: "ca", continent: "na" },
};

export const COUNTRY_LABELS: Record<string, string> = {
  us: "United States",
  ca: "Canada",
};

/** Regions that are several countries (or a part of one) on the map. Keys
 *  are shape keys in regionShapes.json (`c` polygons, else `pt` points). */
export const COMPOSITE_SHAPES: Record<string, readonly string[]> = {
  gcc: ["sa", "ae", "qa", "kw", "om", "bh"],
  my: ["my", "sg", "bn"],
  il: ["il", "ps"],
  ie: ["ie", "xni"],
  gg: ["gg", "je"],
};

export interface Region {
  /** the registry layer id this region toggles */
  id: string;
  name: string;
  /** country code (ISO alpha-2, lower case, or a composite code like `gcc`) */
  country: string;
  continent: string;
  /** "subdivision" regions sit under a country node; "country" regions are leaves */
  level: "country" | "subdivision";
  /** keys into regionShapes.json — `s` for subdivisions, `c`/`pt` otherwise */
  shapeKeys: readonly string[];
  /** the registry group it came from */
  group: string;
}

export interface RegionFamily {
  spec: RegionFamilySpec;
  /** registry groups in this family, first-seen order */
  groups: string[];
  regions: Region[];
  /** the ones of the spec's that the registry carries live */
  wholes: WholeSpec[];
  options: OptionSpec[];
}

/** The family spec a registry group belongs to, if any. */
export function familySpecOfGroup(group: string | undefined): RegionFamilySpec | null {
  if (!group) return null;
  for (const s of REGION_FAMILY_STEMS) {
    // the suffix is a continent or country code (2–3 letters): `grid_eu`,
    // `grid_ca`, `grid_oc` — never a word like a hypothetical `grid_generation`
    if (group === s.stem || (group.startsWith(s.stem + "_") && /^[a-z]{2,3}$/.test(group.slice(s.stem.length + 1)))) return s;
  }
  return null;
}

const stripName = (name: string) => name.replace(/^[^—]*—\s*/, "").trim() || name;

/** Parse one registry layer into a Region (null when it does not fit the
 *  family's id shape — such a layer stays an ordinary panel row). */
export function parseRegion(spec: RegionFamilySpec, l: FamilyLayer): Region | null {
  const group = l.group || "";
  if (!l.id.startsWith(spec.id + "_")) return null;
  const segs = l.id.slice(spec.id.length + 1).split("_").filter(Boolean);
  if (segs.length === 0) return null;
  const name = stripName(l.name);
  const sfx = group === spec.stem ? "" : group.slice(spec.stem.length + 1);
  if (!sfx) {
    if (segs.length !== 1) return null;
    const c = spec.bareCountry;
    return { id: l.id, name, country: c, continent: "na", level: "subdivision", shapeKeys: [`${c}-${segs[0]}`], group };
  }
  const cg = COUNTRY_GROUPS[sfx];
  if (cg) {
    const code = segs[segs.length - 1];
    if (segs.length !== 2 || segs[0] !== sfx) return null;
    return { id: l.id, name, country: cg.country, continent: cg.continent, level: "subdivision", shapeKeys: [`${cg.country}-${code}`], group };
  }
  // continent group: ids carry the suffix first (`powergrid_eu_de`)
  const rest = segs[0] === sfx ? segs.slice(1) : segs;
  if (rest.length === 1) {
    const c = rest[0];
    return { id: l.id, name, country: c, continent: sfx, level: "country", shapeKeys: COMPOSITE_SHAPES[c] ?? [c], group };
  }
  if (rest.length === 2) {
    return { id: l.id, name, country: rest[0], continent: sfx, level: "subdivision", shapeKeys: [`${rest[0]}-${rest[1]}`], group };
  }
  return null;
}

/** Every region-split family in a registry, in registry order. Only layers
 *  the panel can switch (status live) are regions; a family with no live
 *  region is not returned. */
export function regionFamilies(layers: readonly FamilyLayer[]): RegionFamily[] {
  const live = new Set(layers.filter((l) => l.status === "live").map((l) => l.id));
  const byId = new Map<string, RegionFamily>();
  for (const l of layers) {
    const spec = familySpecOfGroup(l.group);
    if (!spec || l.status !== "live") continue;
    const r = parseRegion(spec, l);
    if (!r) continue;
    let f = byId.get(spec.id);
    if (!f) { f = { spec, groups: [], regions: [], wholes: (spec.wholes ?? []).filter((w) => live.has(w.id)), options: (spec.options ?? []).filter((o) => live.has(o.id)) }; byId.set(spec.id, f); }
    if (!f.groups.includes(r.group)) f.groups.push(r.group);
    f.regions.push(r);
  }
  return [...byId.values()];
}

/** Every layer the family's one row stands for: its regions, its whole-continent pictures and its other maps. */
export const memberIds = (f: RegionFamily): string[] => [...f.regions, ...f.wholes, ...f.options].map((m) => m.id);

/** The members that are on. */
export const membersOn = (enabled: Record<string, boolean>, f: RegionFamily): string[] => memberIds(f).filter((id) => enabled[id]);

/** What of `list` belongs to the level the picker shows: everything, a continent, or a country. */
export function inScope<T extends { continent: string; country?: string }>(list: readonly T[], continent?: string, country?: string): T[] {
  return list.filter((x) => (!continent || x.continent === continent) && (!country || x.country === country));
}

/** The picture that already covers a place while it is on: a continent's, or its country's. */
export function wholeOver(enabled: Record<string, boolean>, f: RegionFamily, continent: string, country?: string): boolean {
  const over = f.wholes.filter((w) => w.continent === continent && (!w.country || !country || w.country === country));
  return over.length > 0 && over.every((w) => enabled[w.id]);
}

/** id → family id, for every layer the family's row stands for. */
export function familyIndex(families: readonly RegionFamily[]): Map<string, string> {
  const m = new Map<string, string>();
  for (const f of families) for (const id of memberIds(f)) m.set(id, f.spec.id);
  return m;
}

// ── the tree the picker browses: continent → country → subdivision ─────────

export interface CountryNode {
  code: string;
  name: string;
  /** subdivision regions; empty when the country is itself a region */
  regions: Region[];
  /** the country's own region when it is a leaf */
  leaf: Region | null;
}

export interface ContinentNode {
  id: string;
  label: string;
  countries: CountryNode[];
}

export function regionIds(nodes: { regions?: Region[]; leaf?: Region | null; countries?: CountryNode[] }): string[] {
  if (nodes.countries) return nodes.countries.flatMap((c) => regionIds(c));
  const out = (nodes.regions ?? []).map((r) => r.id);
  if (nodes.leaf) out.push(nodes.leaf.id);
  return out;
}

const CONTINENT_ORDER = ["na", "sa", "eu", "as", "af", "oc"];

export function familyTree(f: RegionFamily, countryName?: (code: string) => string | undefined): ContinentNode[] {
  const conts = new Map<string, ContinentNode>();
  for (const r of f.regions) {
    let c = conts.get(r.continent);
    if (!c) { c = { id: r.continent, label: CONTINENT_LABELS[r.continent] ?? r.continent.toUpperCase(), countries: [] }; conts.set(r.continent, c); }
    let k = c.countries.find((x) => x.code === r.country);
    if (!k) {
      const nm = r.level === "country" ? r.name : (COUNTRY_LABELS[r.country] ?? countryName?.(r.country) ?? r.country.toUpperCase());
      k = { code: r.country, name: nm, regions: [], leaf: null };
      c.countries.push(k);
    }
    if (r.level === "country") k.leaf = r; else k.regions.push(r);
  }
  const rank = (id: string) => { const i = CONTINENT_ORDER.indexOf(id); return i < 0 ? 99 : i; };
  const out = [...conts.values()].sort((a, b) => rank(a.id) - rank(b.id) || a.label.localeCompare(b.label));
  for (const c of out) {
    c.countries.sort((a, b) => a.name.localeCompare(b.name));
    for (const k of c.countries) k.regions.sort((a, b) => a.name.localeCompare(b.name));
  }
  return out;
}

// ── selection operations (all return a NEW enabled map; input untouched) ──

export const nodeState = (enabled: Record<string, boolean>, ids: readonly string[]): GridGroupState =>
  gridGroupState(enabled, ids);

/** One tap on a node: all on → all off; otherwise all on (tri-state complete). */
export const toggleNode = (enabled: Record<string, boolean>, ids: readonly string[]) => toggleGridGroup(enabled, ids);

export const setNodes = (enabled: Record<string, boolean>, ids: readonly string[], on: boolean) => setGridGroup(enabled, ids, on);

/** Flip every id. */
export function invertNodes(enabled: Record<string, boolean>, ids: readonly string[]): Record<string, boolean> {
  const next = { ...enabled };
  for (const id of ids) next[id] = !enabled[id];
  return next;
}

/** Exactly `want` on among `ids`; the rest of `ids` off; others untouched. */
export function selectExactly(enabled: Record<string, boolean>, ids: readonly string[], want: readonly string[]): Record<string, boolean> {
  const w = new Set(want);
  const next = { ...enabled };
  for (const id of ids) next[id] = w.has(id);
  return next;
}

export function onIds(enabled: Record<string, boolean>, f: RegionFamily): string[] {
  return f.regions.filter((r) => enabled[r.id]).map((r) => r.id);
}

/** "7 of 163 regions on" / "off". */
export function familyStatusLine(on: number, total: number): string {
  return on === 0 ? "off" : on === total ? `all ${total} regions on` : `${on} of ${total} regions on`;
}

/** The whole family in words: "7 of 163 regions on · Europe as one light picture · official US lines". */
export function familyStatus(enabled: Record<string, boolean>, f: RegionFamily): string {
  const n = onIds(enabled, f).length, whole = f.wholes.filter((w) => enabled[w.id]);
  const said = [
    n > 0 ? familyStatusLine(n, f.regions.length) : "",
    whole.length === 0 ? "" : whole.length === f.wholes.length ? "everything, one light picture" : `${whole.map((w) => w.name).join(", ")}, one light picture`,
    ...f.options.filter((o) => enabled[o.id]).map((o) => o.short),
  ].filter(Boolean);
  return said.length ? said.join(" · ") : familyStatusLine(0, f.regions.length);
}

/** Past this many regions on, the picker says it is the heavy option (each
 *  region is its own tile set; the continental masters are the light way). */
export const HEAVY_REGION_COUNT = 20;

// ── the family master switch ───────────────────────────────────────────────
// ON = anything of the family on. Turning it OFF remembers what was on; ON
// restores it. With nothing remembered it turns on everything as one light
// picture per continent, what the separate "All power grids" switch did, and
// never the 163 regions; a family with no such picture opens the picker.

export function familyMasterNext(
  enabled: Record<string, boolean>, f: RegionFamily, remembered: readonly string[] | undefined,
): { enabled: Record<string, boolean>; remember?: string[]; openPicker?: boolean } {
  const ids = memberIds(f);
  const on = membersOn(enabled, f);
  if (on.length > 0) return { enabled: setNodes(enabled, ids, false), remember: on };
  const valid = (remembered ?? []).filter((id) => ids.includes(id));
  if (valid.length === 0) {
    if (f.wholes.length === 0) return { enabled, openPicker: true };
    return { enabled: setNodes(enabled, f.wholes.map((w) => w.id), true) };
  }
  return { enabled: selectExactly(enabled, ids, valid) };
}

// ── search ─────────────────────────────────────────────────────────────────

/** Regions whose name (or country name, or code) matches, best first: a
 *  name that starts with the query, then a word in the name that does, then
 *  anything containing it. "North Car" finds North Carolina. */
export function searchRegions(f: RegionFamily, q: string, countryName?: (code: string) => string | undefined): Region[] {
  const s = q.trim().toLowerCase();
  if (!s) return [];
  const scored: Array<[number, Region]> = [];
  for (const r of f.regions) {
    const nm = r.name.toLowerCase();
    const cn = (COUNTRY_LABELS[r.country] ?? countryName?.(r.country) ?? "").toLowerCase();
    const code = r.id.slice(r.id.lastIndexOf("_") + 1);
    let score = -1;
    if (nm.startsWith(s)) score = 0;
    else if (nm.split(/[\s&·,()-]+/).some((w) => w.startsWith(s))) score = 1;
    else if (code === s) score = 2;
    else if (nm.includes(s)) score = 3;
    else if (cn && (cn.startsWith(s) || cn.includes(" " + s))) score = 4;
    if (score >= 0) scored.push([score, r]);
  }
  scored.sort((a, b) => a[0] - b[0] || a[1].name.localeCompare(b[1].name));
  return scored.map((x) => x[1]);
}

/** The whole pictures and other maps a search means: every typed word starts a word of what they are called. */
export function searchMembers(f: RegionFamily, q: string): { wholes: WholeSpec[]; options: OptionSpec[] } {
  const typed = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const fits = (text: string) => typed.length > 0 && typed.every((t) => text.toLowerCase().split(/[^a-z0-9]+/).some((w) => w.startsWith(t)));
  return { wholes: f.wholes.filter((w) => fits(`all of ${w.name}`)), options: f.options.filter((o) => fits(`${o.name} ${o.also}`)) };
}

// ── shapes: decode + bounding boxes + "regions in my current view" ─────────

export interface ShapeAsset {
  qc: number;
  qs: number;
  c: Record<string, { n: string; p: number[][] }>;
  s: Record<string, { n: string; p: number[][] }>;
  pt: Record<string, [number, number]>;
}

/** Decoded rings in degrees ([lon, lat] pairs) or a point. */
export interface DecodedShape {
  rings: Array<Array<[number, number]>>;
  point: [number, number] | null;
}

export function decodeShape(asset: ShapeAsset, key: string): DecodedShape | null {
  const sub = asset.s[key];
  const ctry = asset.c[key];
  const src = sub ?? ctry;
  if (src) {
    const q = sub ? asset.qs : asset.qc;
    return {
      rings: src.p.map((flat) => {
        const ring: Array<[number, number]> = [];
        for (let i = 0; i + 1 < flat.length; i += 2) ring.push([flat[i] / q, flat[i + 1] / q]);
        return ring;
      }),
      point: null,
    };
  }
  const pt = asset.pt[key];
  return pt ? { rings: [], point: [pt[0], pt[1]] } : null;
}

export type Box = [number, number, number, number]; // minLon, minLat, maxLon, maxLat

/** One box per ring/point — not one per region, so a region that crosses the
 *  antimeridian (Alaska's Aleutians, Russia's Chukotka) is not a box that
 *  spans the whole world and matches every view. */
export function shapeBoxes(asset: ShapeAsset, keys: readonly string[]): Box[] {
  const out: Box[] = [];
  for (const k of keys) {
    const d = decodeShape(asset, k);
    if (!d) continue;
    if (d.point) out.push([d.point[0], d.point[1], d.point[0], d.point[1]]);
    for (const ring of d.rings) {
      let a = Infinity, b = Infinity, c = -Infinity, e = -Infinity;
      for (const [x, y] of ring) { if (x < a) a = x; if (y < b) b = y; if (x > c) c = x; if (y > e) e = y; }
      if (Number.isFinite(a)) out.push([a, b, c, e]);
    }
  }
  return out;
}

export interface ViewBounds { west: number; south: number; east: number; north: number }

/** The view's longitude span as 1–2 ranges inside [-180, 180]. */
export function viewLonRanges(v: ViewBounds): Array<[number, number]> {
  const span = v.east - v.west;
  if (!Number.isFinite(span) || span >= 360) return [[-180, 180]];
  const w = ((((v.west + 180) % 360) + 360) % 360) - 180;
  const e = w + span;
  return e > 180 ? [[w, 180], [-180, e - 360]] : [[w, e]];
}

export function boxInView(b: Box, v: ViewBounds): boolean {
  if (b[3] < v.south || b[1] > v.north) return false;
  return viewLonRanges(v).some(([w, e]) => b[2] >= w && b[0] <= e);
}

/** Region ids whose shape meets the view. A region with no shape is never
 *  "in view" (we cannot say it is — no guess). */
export function regionsInView(f: RegionFamily, asset: ShapeAsset, v: ViewBounds): string[] {
  return f.regions.filter((r) => shapeBoxes(asset, r.shapeKeys).some((b) => boxInView(b, v))).map((r) => r.id);
}

// ── panel helpers: collapse a family's member layers into one entry ────────

export interface FamilyEntry { kind: "region-family"; family: RegionFamily }

export const isFamilyEntry = (x: unknown): x is FamilyEntry =>
  !!x && typeof x === "object" && (x as FamilyEntry).kind === "region-family";

/** Replace every family member with ONE family entry, at its first member's
 *  position. Non-members pass through in order. */
export function collapseFamilies<L extends { id: string }>(
  ordered: readonly L[], families: readonly RegionFamily[],
): Array<L | FamilyEntry> {
  const idx = familyIndex(families);
  const fam = new Map(families.map((f) => [f.spec.id, f]));
  const seen = new Set<string>();
  const out: Array<L | FamilyEntry> = [];
  for (const l of ordered) {
    const fid = idx.get(l.id);
    if (!fid) { out.push(l); continue; }
    if (seen.has(fid)) continue;
    seen.add(fid);
    out.push({ kind: "region-family", family: fam.get(fid)! });
  }
  return out;
}

// ── the picker's own remembered UI (per browser) ───────────────────────────

export const REGION_PICKER_KEY = "vt-region-picker-v1";

export interface PickerPrefs {
  /** last selection per family, restored by the family's master switch */
  last?: Record<string, string[]>;
  /** floating size (desktop/tablet), px */
  size?: { w: number; h: number };
}

const ID_RE = /^[a-z0-9_]{1,64}$/;

export function parsePickerPrefs(raw: string | null | undefined): PickerPrefs {
  if (!raw) return {};
  try {
    const o = JSON.parse(raw);
    if (!o || typeof o !== "object" || Array.isArray(o)) return {};
    const out: PickerPrefs = {};
    if (o.last && typeof o.last === "object" && !Array.isArray(o.last)) {
      out.last = {};
      for (const [k, v] of Object.entries(o.last as Record<string, unknown>)) {
        if (ID_RE.test(k) && Array.isArray(v)) out.last[k] = (v as unknown[]).filter((x): x is string => typeof x === "string" && ID_RE.test(x)).slice(0, 500);
      }
    }
    const s = o.size;
    if (s && Number.isFinite(s.w) && Number.isFinite(s.h) && s.w > 0 && s.h > 0) out.size = { w: s.w, h: s.h };
    return out;
  } catch {
    return {};
  }
}

/** Picker size limits and the on-screen clamp: the WHOLE picker stays inside
 *  the container (not just a grip corner), at every width. */
export const PICKER_MIN_W = 300;
export const PICKER_MIN_H = 320;
export const PICKER_DEFAULT_W = 560;
export const PICKER_DEFAULT_H = 520;

export interface Rect { left: number; top: number; w: number; h: number }

export function clampPicker(r: Rect, cw: number, ch: number, margin = 8): Rect {
  const maxW = Math.max(160, cw - margin * 2);
  const maxH = Math.max(160, ch - margin * 2);
  const w = Math.min(maxW, Math.max(Math.min(PICKER_MIN_W, maxW), r.w));
  const h = Math.min(maxH, Math.max(Math.min(PICKER_MIN_H, maxH), r.h));
  const left = Math.min(Math.max(margin, r.left), Math.max(margin, cw - w - margin));
  const top = Math.min(Math.max(margin, r.top), Math.max(margin, ch - h - margin));
  return { left, top, w, h };
}

/** Storage wrappers (no-throw: a browser without storage keeps the picker
 *  working for the session). */
export function readPickerPrefs(): PickerPrefs {
  try { return parsePickerPrefs(window.localStorage.getItem(REGION_PICKER_KEY)); } catch { return {}; }
}
/** Returns false when the browser would not store it (the selection itself
 *  still lives in the panel's layer state for the session). */
export function writePickerPrefs(patch: PickerPrefs): boolean {
  try {
    const cur = readPickerPrefs();
    window.localStorage.setItem(REGION_PICKER_KEY, JSON.stringify({ ...cur, ...patch, last: { ...(cur.last ?? {}), ...(patch.last ?? {}) } }));
    return true;
  } catch {
    return false;
  }
}
