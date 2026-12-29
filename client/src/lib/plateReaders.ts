// License plate readers layer (`plate_readers`): automated license plate
// readers (ALPR; Flock Safety and other makers) that volunteers have mapped in
// OpenStreetMap, most of them through the DeFlock project. RAW overlay:
// locations only, no predictive claim, no live view and no plate data.
//
// Data: client/public/tiles/plate_readers.pmtiles (source-layer
// "plate_readers") and plate_readers.meta.json, built by
// scripts/plate_readers_build.py from OpenStreetMap (ODbL, share-alike).
// Every reader is present from zoom 10; below it the tiles are thinned (about
// 1 in 2.2 survives each zoom step out), so a far view is a sample (Law IV).
//
// SYMBOLS NOT DOTS: a plate with an arrow, turned to the one facing OSM gives
// (the middle of a mapped view arc); a round plate with arrows all round when
// OSM gives several facings; a round plate with none when OSM gives none. Colour = maker. The Legend
// draws the same icons (mapIcons.ts).
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/plateReaders.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";

export type ReaderMaker = "flock" | "motorola" | "other" | "none";
export type ReaderFacing = "one" | "several" | "none";

/** Order = the build's MAKERS (plate_readers.meta.json maker_order). */
export const READER_MAKER_ORDER: readonly ReaderMaker[] = ["flock", "motorola", "other", "none"];
export const READER_MAKER_LABEL: Readonly<Record<ReaderMaker, string>> = {
  flock: "Flock Safety",
  motorola: "Motorola / Vigilant",
  other: "Another maker (named on the card)",
  none: "Maker not mapped",
};
export const READER_MAKER_COLOR: Readonly<Record<ReaderMaker, string>> = {
  flock: "#fb7185",    // rose
  motorola: "#a78bfa", // violet: sky is the live cameras' color
  other: "#facc15",    // yellow
  none: "#cbd5e1",     // pale slate
};

export const READER_FACING_ORDER: readonly ReaderFacing[] = ["one", "several", "none"];
export const READER_FACING_ICON: Readonly<Record<ReaderFacing, string>> = {
  one: "vt-plate-reader",
  several: "vt-plate-reader-several",
  none: "vt-plate-reader-round",
};
export const READER_FACING_LABEL: Readonly<Record<ReaderFacing, string>> = {
  one: "Plate reader; the arrow is the way it faces",
  several: "Plate reader facing several ways (listed on the card)",
  none: "Plate reader, facing not mapped",
};

/** RENDERING & MOTION LAW IV: declared cap; equals the build's MAX_FEATURES (the build refuses more). */
export const PLATE_READERS_MAX_FEATURES = 400000;
/** No GeoJSON in the heap: vector tiles only, MapLibre's tile cache is the budget. */
export const PLATE_READERS_VRAM_BUDGET_MB = 24;
export const PLATE_READERS_ALL_FROM_ZOOM = 10;
export const PLATE_READERS_SOURCE_ID = "plate-readers";
export const PLATE_READERS_LAYER_ID = "plate-readers";
export const PLATE_READERS_SOURCE_LAYER = "plate_readers";
export const PLATE_READERS_TILES = "plate_readers.pmtiles";
export const PLATE_READERS_META = "plate_readers.meta.json";
export const PLATE_READERS_ATTRIBUTION = "© OpenStreetMap contributors, DeFlock (ODbL)";
export const OSM_COPYRIGHT_URL = "https://www.openstreetmap.org/copyright";
export const DEFLOCK_URL = "https://deflock.org";
export const NOT_MAPPED = "not mapped";
export const VOLUNTEER_NOTE = "Volunteers mapped these by hand. Some readers are missing, and some shown here may be gone.";
export const LOCATION_ONLY_NOTE = "This shows a location only: no live view and no plate data.";

export type ReaderProps = Record<string, string | number | boolean | null | undefined>;

export interface ReaderMeta {
  built?: string;
  osm_base?: string;
  summary?: { count?: number; by_maker?: Partial<Record<ReaderMaker, number>>; edited_median?: string | null };
}

export function readerIconExpression(): unknown[] {
  return ["case", ["has", "d"], READER_FACING_ICON.one, ["has", "ds"], READER_FACING_ICON.several, READER_FACING_ICON.none];
}
export function readerColorExpression(): unknown[] {
  return ["match", ["get", "mk"], ...READER_MAKER_ORDER.flatMap((k) => [k, READER_MAKER_COLOR[k]]), READER_MAKER_COLOR.none];
}

/** One symbol layer. Density = the tiles' thinning plus symbol collision until every reader is in the tiles.
 *  Constant style: no map-event handler recomputes anything (Law I). */
export function readerLayerDef(): Record<string, unknown> {
  const all = PLATE_READERS_ALL_FROM_ZOOM;
  return {
    id: PLATE_READERS_LAYER_ID, type: "symbol", source: PLATE_READERS_SOURCE_ID, "source-layer": PLATE_READERS_SOURCE_LAYER,
    layout: {
      "icon-image": readerIconExpression(),
      "icon-rotate": ["to-number", ["get", "d"], 0],
      "icon-rotation-alignment": "map",
      "icon-size": ["interpolate", ["linear"], ["zoom"], 3, 0.32, 8, 0.45, 12, 0.62, 16, 0.85],
      "icon-allow-overlap": ["step", ["zoom"], false, all, true],
      "icon-ignore-placement": ["step", ["zoom"], false, all, true],
    },
    paint: { "icon-color": readerColorExpression(), "icon-halo-color": "rgba(5,10,19,0.92)", "icon-halo-width": 1.1 },
  };
}

export interface ReaderMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** `tileUrl` is the page's absolute URL for the archive (origin + tilePath()). */
export function addReaderLayer(map: ReaderMap, tileUrl: string): void {
  if (!map.getSource(PLATE_READERS_SOURCE_ID)) {
    map.addSource(PLATE_READERS_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: PLATE_READERS_ATTRIBUTION });
  }
  if (!map.getLayer(PLATE_READERS_LAYER_ID)) map.addLayer(zoomedInOnly(readerLayerDef()));
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeReaderLayer(map: ReaderMap): boolean {
  try {
    if (map.getLayer(PLATE_READERS_LAYER_ID)) map.removeLayer(PLATE_READERS_LAYER_ID);
    if (map.getSource(PLATE_READERS_SOURCE_ID)) map.removeSource(PLATE_READERS_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

const COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];
export function compassWord(deg: number): string {
  return COMPASS[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

const num = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
const str = (v: unknown): string | null => (v == null || v === "" ? null : String(v));
const degWords = (d: number): string => `${compassWord(d)} (${Math.round(d)}°)`;

/** The mapped facing in words: "west (270°)", "north (0°), south (180°)", "between east (90°) and south (180°)". */
export function facingWords(p: ReaderProps): string {
  const d = num(p.d), ds = str(p.ds);
  if (!ds) return d != null ? degWords(d) : NOT_MAPPED;
  return ds.split(";").map((part) => {
    const ends = part.split("-").map(Number);
    if (ends.some((x) => !Number.isFinite(x))) return part;
    return ends.length === 2 ? `between ${degWords(ends[0])} and ${degWords(ends[1])}` : degWords(ends[0]);
  }).join(", ");
}

export function osmNodeUrl(p: ReaderProps): string | null {
  const id = str(p.id);
  return id && /^\d+$/.test(id) ? `https://www.openstreetmap.org/node/${id}` : null;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "2026-12-25…" -> "Dec 25, 2026"; null when it is not a date. */
export function dateWords(iso: string | null | undefined): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || "");
  return m && MONTHS[Number(m[2]) - 1] ? `${MONTHS[Number(m[2]) - 1]} ${Number(m[3])}, ${m[1]}` : null;
}

export interface ReaderCard {
  title: string; subtitle: string; body: string;
  /** the folded phone card's one line */
  peek: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

/** The click card, from the tile feature's own properties. */
export function readerDetail(p: ReaderProps, meta: ReaderMeta | null = null): ReaderCard {
  const maker = str(p.mf), op = str(p.op), model = str(p.md), d = num(p.d);
  const edited = dateWords(str(p.ed)), asOf = dateWords(meta?.osm_base);
  const url = osmNodeUrl(p);
  const facts = [
    { label: "Maker", value: maker ?? NOT_MAPPED },
    ...(model ? [{ label: "Model", value: model }] : []),
    { label: "Operator", value: op ?? NOT_MAPPED },
    { label: "Faces", value: facingWords(p) },
    { label: "Last edited in OpenStreetMap", value: edited ?? NOT_MAPPED },
    { label: "Source", value: `OpenStreetMap contributors, DeFlock (ODbL)${asOf ? `, data of ${asOf}` : ""}` },
  ];
  const stats = [
    { label: "Faces", value: d != null ? compassWord(d) : str(p.ds) ? "several ways" : NOT_MAPPED },
    ...(edited ? [{ label: "Last edited", value: edited }] : []),
  ];
  return {
    title: maker ? `${maker} license plate reader` : "License plate reader",
    subtitle: `${op ? `Operator: ${op}` : "Operator not mapped"} · location only, no live view`,
    peek: d != null ? `Faces ${compassWord(d)} · location only` : "Location only, no live view",
    body: `${LOCATION_ONLY_NOTE} ${VOLUNTEER_NOTE}`,
    stats, facts,
    links: [...(url ? [{ label: "OpenStreetMap object", href: url }] : []), { label: "DeFlock", href: DEFLOCK_URL }],
    sourceTag: "OpenStreetMap, DeFlock",
    sourceUrl: OSM_COPYRIGHT_URL,
  };
}

/** Layers-panel status line: count, how fresh, and what it is not. */
export function readerStatusNote(meta: ReaderMeta | null | undefined): string {
  const s = meta?.summary || {};
  const c = (n: number | undefined) => (n || 0).toLocaleString("en-US");
  return `${c(s.count)} license plate readers in OpenStreetMap (${c(s.by_maker?.flock)} Flock Safety), data of ${dateWords(meta?.osm_base) ?? "unknown date"}. ` +
    `${VOLUNTEER_NOTE} ${LOCATION_ONLY_NOTE} Zoomed out you see a sample, from zoom ${PLATE_READERS_ALL_FROM_ZOOM} all of them.`;
}
