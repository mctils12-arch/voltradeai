// Rail network (track lines) layer: colour per network class, width per
// importance tier (lib/lineHierarchy.ts), the legend table, the click card,
// the MapLibre add/remove, and the live-train → track tie for the `rail_network`
// layer (RAW reference geography; no predictive claim).
//
// Data: client/public/tiles/rail_network.pmtiles (source-layer "rail") and
// client/public/tiles/rail_network.meta.json, built by
// scripts/rail_network_build.py from the US DOT BTS NTAD North American Rail
// Network (NARN) Lines, from the Federal Railroad Administration — a US
// government work, public domain (17 U.S.C. § 105). US, Canada and Mexico.
// Vector tiles, zoom-gated: trunk lines (STRACNET corridor or multi-track main
// line) from z0, other main lines from z4, industrial leads and passing sidings
// from z8, yards / other track / out-of-service from z10; deepest tile zoom 11,
// overzoomed beyond.
//
// Every code is decoded from the NARN data dictionary
// (https://doi.org/10.21949/1528950) — a code the dictionary does not define is
// shown as published, never guessed. Railroad reporting marks are shown as FRA
// publishes them; only the marks below that name a railroad unambiguously are
// spelled out.
//
// OSM railways outside North America are NOT in this build (the OSM extract
// services are unreachable from the build shell); the status line says the
// coverage is North America only.
//
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/railNetwork.test.ts`.
import { fmtKm, fmtMeters, getUnits, type UnitSystem } from "./units.ts";
import { dashSwatch } from "./assetStatus.ts";
import { GLOBE_RADIUS_M } from "./orbital/occlusion.ts";
import { registerLineStyle, lineWidthExpression, lineOpacityExpression, lineLabelLayerDef } from "./lineHierarchy.ts";

export type RailNet = "M" | "I" | "F" | "S" | "Y" | "O" | "X";
export const RAIL_NET_ORDER: readonly RailNet[] = ["M", "F", "I", "S", "Y", "O", "X"];
/** NARN data dictionary, NET: "Indicates which operations is part of the network, spatially". */
export const RAIL_NET_LABEL: Readonly<Record<RailNet, string>> = {
  M: "Main line (FRA main sub network)",
  F: "Rail ferry connection",
  I: "Major industrial lead",
  S: "Passing siding over 4,000 ft",
  Y: "Yard tracks",
  O: "Other track (minor industrial leads)",
  X: "Out of service line",
};
export const RAIL_NET_COLOR: Readonly<Record<RailNet, string>> = {
  M: "#fb7185", // rose: reads over imagery and is used by no other line family (power yellow/sky/slate, pipes brown/orange, cables cyan/violet)
  F: "#fb7185", // a ferry connection is part of the main network; drawn dotted
  I: "#f9a8d4", // pink
  S: "#fda4af", // light rose
  Y: "#d6d3d1", // stone: yards are context, not routes
  O: "#a8a29e", // darker stone
  X: "#a8a29e", // out of service: stone, dashed
};
export const RAIL_NET_DASH: Readonly<Record<RailNet, number[]>> = {
  M: [1, 0], F: [1, 2], I: [1, 0], S: [1, 0], Y: [1, 0], O: [1, 0], X: [3, 2],
};
/** NARN dropped classes (not track a train can run on): counted in the meta, never drawn. */
export const RAIL_NET_DROPPED_LABEL: Readonly<Record<string, string>> = {
  A: "Abandoned rail line", R: "Abandoned line, physically removed", T: "Trail on former rail right-of-way",
};
/** NARN PASSNGR. */
export const RAIL_PASSENGER_LABEL: Readonly<Record<string, string>> = {
  A: "Amtrak service",
  B: "Both Amtrak and commuter rail service",
  C: "Commuter rail service",
  D: "Alaska Railroad passenger service",
  E: "Intercity high-speed rail and commuter",
  I: "Intercity high-speed rail",
  R: "Rapid transit service",
  T: "Tourist, museum, or scenic passenger service",
  O: "Ontario Northland",
  V: "VIA Rail Canada",
};
/** NARN STRACNET. */
export const RAIL_STRACNET_LABEL: Readonly<Record<string, string>> = {
  S: "On the 2018 Strategic Rail Corridor Network (STRACNET)",
  C: "Connector to the STRACNET system",
};
/** Reporting marks that name one railroad unambiguously (the Class I railroads, Amtrak, VIA). Others are shown as published. */
export const RAIL_MARK_NAME: Readonly<Record<string, string>> = {
  BNSF: "BNSF Railway",
  UP: "Union Pacific Railroad",
  CSXT: "CSX Transportation",
  NS: "Norfolk Southern",
  CN: "Canadian National",
  CPKC: "Canadian Pacific Kansas City",
  AMTK: "Amtrak",
  VIA: "VIA Rail Canada",
};
/** Importance tier baked by the build ("tr"): 3 trunk, 2 main, 1 secondary, 0 minor (scripts/rail_network_build.py). */
export const RAIL_TIER_LABEL: Readonly<Record<string, string>> = {
  "3": "Trunk: main line on the STRACNET corridor or with 2+ main tracks",
  "2": "Main line",
  "1": "Industrial lead or passing siding",
  "0": "Yard, other track or out of service",
};

/** Declared cap (RENDERING & MOTION LAW IV): the build refuses more lines. */
export const RAIL_MAX_FEATURES = 320000;
/** Tile bytes the source may hold resident, roughly: MapLibre's own tile cache bounds it; stated for the budget table. */
export const RAIL_VRAM_BUDGET_MB = 48;
/** Zoom gates baked into the tiles (tippecanoe -j on "zg"). */
export const RAIL_ZOOMS = { trunk: 0, main: 4, secondary: 8, minor: 10, max: 11 } as const;
export const RAIL_SOURCE_ID = "rail_network";
export const RAIL_LAYER_ID = "rail-network-line";
export const RAIL_LABEL_LAYER_ID = "rail-network-label";
export const RAIL_SOURCE_LAYER = "rail";
export const RAIL_TILES = "rail_network.pmtiles";
export const RAIL_META = "rail_network.meta.json";
export const RAIL_ATTRIBUTION = "US DOT BTS NTAD · Federal Railroad Administration, North American Rail Network (public domain)";
export const RAIL_SOURCE_URL = "https://geodata.bts.gov/datasets/usdot::north-american-rail-network-lines/about";
/** NARN service extent (the FeatureServer's own count extent, 2026-12-16): a point outside it has no track in this layer. */
export const RAIL_COVERAGE_BBOX = { west: -156.69, south: 14.67, east: -59.92, north: 64.93 } as const;

/** LINE HIERARCHY registration (item 5): width by the build's tier, minor track fades out below z10. */
export const RAIL_LINE_STYLE = registerLineStyle(/^rail-network-line$/, {
  family: "rail", label: "Rail line",
  importance: { kind: "match", field: "tr", values: { "3": 1, "2": 0.55, "1": 0.2, "0": 0 }, fallback: 0 },
  width: { zooms: [3, 8, 14], minor: [0.4, 0.7, 1.4], major: [1.3, 2.2, 3.4] },
  lod: { from: 7, full: 10, minorOpacity: 0.3 },
  // the railroads' own name for the line (first owner mark + subdivision/branch); else the one FRA arc
  trace: { keys: ["ln", "id"] },
  labelField: "sd",
});

export function isRailNet(v: unknown): v is RailNet {
  return typeof v === "string" && (RAIL_NET_ORDER as readonly string[]).includes(v);
}

export function railColorExpression(): unknown[] {
  return ["match", ["get", "net"], ...RAIL_NET_ORDER.flatMap((n) => [n, RAIL_NET_COLOR[n]]), RAIL_NET_COLOR.O];
}
export function railDashExpression(): unknown[] {
  return ["match", ["get", "net"], "X", ["literal", RAIL_NET_DASH.X], "F", ["literal", RAIL_NET_DASH.F], ["literal", RAIL_NET_DASH.M]];
}

/** Legend rows from the same tables the map draws (one row per drawn class). */
export function railLegendRows(): { n: RailNet; label: string; color: string; swatch: string }[] {
  return RAIL_NET_ORDER.map((n) => ({ n, label: RAIL_NET_LABEL[n], color: RAIL_NET_COLOR[n], swatch: dashSwatch(RAIL_NET_DASH[n], RAIL_NET_COLOR[n]) }));
}

export function railLayerDef(): Record<string, unknown> {
  return {
    id: RAIL_LAYER_ID, type: "line", source: RAIL_SOURCE_ID, "source-layer": RAIL_SOURCE_LAYER,
    layout: { "line-cap": "butt", "line-join": "round" },
    paint: {
      "line-color": railColorExpression(),
      "line-width": lineWidthExpression(RAIL_LINE_STYLE),
      "line-opacity": lineOpacityExpression(RAIL_LINE_STYLE, 0.92),
      "line-dasharray": railDashExpression(),
    },
  };
}

/** Subdivision names on trunk/main lines, line-placed, collision-culled (a trunk's name wins). */
export function railLabelLayerDef(): Record<string, unknown> | null {
  return lineLabelLayerDef(RAIL_LABEL_LAYER_ID, RAIL_SOURCE_ID, RAIL_LINE_STYLE, { sourceLayer: RAIL_SOURCE_LAYER, minzoom: 10, minImportance: 0.5, color: "#fecdd3" });
}

export interface RailMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}

/** `tileUrl` is the page's own path for the file (lib/tilePath.ts). */
export function addRailLayer(map: RailMap, tileUrl: string): void {
  if (!map.getSource(RAIL_SOURCE_ID)) {
    map.addSource(RAIL_SOURCE_ID, { type: "vector", url: `pmtiles://${tileUrl}`, attribution: RAIL_ATTRIBUTION });
  }
  if (!map.getLayer(RAIL_LAYER_ID)) map.addLayer(railLayerDef());
  const label = railLabelLayerDef();
  if (label && !map.getLayer(RAIL_LABEL_LAYER_ID)) map.addLayer(label);
}

/** Teardown on toggle-off (Law IV): layers then the source, so MapLibre frees its tiles. */
export function removeRailLayer(map: RailMap): boolean {
  try {
    if (map.getLayer(RAIL_LABEL_LAYER_ID)) map.removeLayer(RAIL_LABEL_LAYER_ID);
    if (map.getLayer(RAIL_LAYER_ID)) map.removeLayer(RAIL_LAYER_ID);
    if (map.getSource(RAIL_SOURCE_ID)) map.removeSource(RAIL_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

// ── card ────────────────────────────────────────────────────────────────────

export type RailProps = Record<string, string | number | boolean | null | undefined>;
const str = (v: unknown): string | null => (v == null || v === "" || v === "null" ? null : String(v));
export const RAIL_NOT_LISTED = "none listed by FRA";
/** FRA states 1:24,000 for the US only. Checked 2026-12-16 against Esri imagery at z17: two Canadian segments sat on
 *  the visible track; a Mexican one (Veracruz) ran up to ~100 m off it, a generalised route. */
export const RAIL_NON_US_ACCURACY = "not stated by FRA outside the US; can run tens of metres off the visible track (a checked Mexican segment was ~100 m off)";

/** "BNSF (BNSF Railway), UP (Union Pacific Railroad), XYZ" — marks as published, named where unambiguous. */
export function railMarks(list: string | null): string | null {
  if (!list) return null;
  return list.split(",").map((m) => m.trim()).filter(Boolean)
    .map((m) => (RAIL_MARK_NAME[m] ? `${m} (${RAIL_MARK_NAME[m]})` : m)).join(", ");
}

export interface RailCard {
  title: string; subtitle: string; body: string; facts: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}

export function railDetail(p: RailProps, units: UnitSystem = getUnits()): RailCard {
  const n = str(p.net);
  const netWords = isRailNet(n) ? RAIL_NET_LABEL[n] : n ? `FRA network code ${n}` : "not stated";
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  // "Main line (FRA main sub network, FRA NET M)"; a code the dictionary does not define reads "FRA network code Q"
  add("Network class", !n || !isRailNet(n) ? netWords
    : netWords.endsWith(")") ? `${netWords.slice(0, -1)}, FRA NET ${n})` : `${netWords} (FRA NET ${n})`);
  const tr = str(p.tr);
  add("Importance", tr && RAIL_TIER_LABEL[tr] ? RAIL_TIER_LABEL[tr] : null);
  add("Owner / operator", railMarks(str(p.o)) ? `${railMarks(str(p.o))}: the railroads FRA lists as dispatcher, maintainer and/or owner of the line` : RAIL_NOT_LISTED);
  add("Trackage rights", railMarks(str(p.r)) ?? RAIL_NOT_LISTED);
  add("Division", str(p.dv));
  add("Subdivision", str(p.sd));
  add("Branch", str(p.br));
  add("Yard", str(p.yd));
  const tk = Number(p.tk);
  add("Main-line tracks", Number.isFinite(tk) && tk > 0 ? String(tk) : "not stated (FRA's field reads 0)");
  const ps = str(p.p);
  add("Passenger service", ps ? (RAIL_PASSENGER_LABEL[ps] ?? `FRA code ${ps}`) : RAIL_NOT_LISTED);
  const sn = str(p.sn);
  add("Strategic network", sn ? (RAIL_STRACNET_LABEL[sn] ?? `FRA code ${sn}`) : "not on STRACNET");
  const km = Number(p.km);
  if (Number.isFinite(km) && km > 0) add("Length of this segment", km < 1 ? fmtMeters(km * 1000, 0, units) : fmtKm(km, 1, units));
  const where = [str(p.st), str(p.c)].filter(Boolean).join(", ");
  add("State / province, country", where || null);
  const country = str(p.c);
  add("Positional accuracy", country === "US" ? "1:24,000 or better (FRA's stated standard within the US)"
    : country ? RAIL_NON_US_ACCURACY : null);
  add("FRA arc id", str(p.id));
  add("Source", "BTS NTAD North American Rail Network Lines (FRA), public domain");
  const title = str(p.sd) || str(p.br) || str(p.yd) || (isRailNet(n) ? RAIL_NET_LABEL[n] : "Rail line segment");
  const firstOwner = str(p.o)?.split(",")[0]?.trim();
  const subtitle = [isRailNet(n) ? RAIL_NET_LABEL[n].split(" (")[0] : "Rail line", firstOwner].filter(Boolean).join(" · ");
  const body = [
    "Source: US DOT Bureau of Transportation Statistics, National Transportation Atlas Database, North American Rail Network Lines, from the Federal Railroad Administration (a US government work, public domain).",
    "Track geometry and attributes as published; no train counts or traffic are implied. Live freight train positions are not public.",
  ].join("\n\n");
  return { title, subtitle, body, facts, sourceTag: "FRA", sourceUrl: RAIL_SOURCE_URL };
}

export interface RailMeta {
  built?: string;
  as_of?: Record<string, string | null>;
  summary?: { count?: number; total_km?: number; by_country?: Record<string, number> };
}

/** Status line from rail_network.meta.json: counts, km, coverage and data age (Law V). */
export function railStatusNote(meta: RailMeta | null, units: UnitSystem = getUnits()): string {
  const s = meta?.summary;
  const bc = s?.by_country || {};
  const parts = [["US", bc.US], ["Canada", bc.CA], ["Mexico", bc.MX]].filter(([, v]) => v)
    .map(([k, v]) => `${k} ${(v as number).toLocaleString("en-US")}`).join(", ");
  const km = s?.total_km ? `, ${fmtKm(s.total_km, 0, units)} of track` : "";
  const asOf = (meta?.as_of?.narn || meta?.built || "").slice(0, 10);
  return `Rail network, North America only (${parts || "n/a"} segments${km}); FRA/BTS NARN read ${asOf || "n/a"}. ` +
    `Width = importance (trunk at every zoom, main from z${RAIL_ZOOMS.main}, sidings from z${RAIL_ZOOMS.secondary}, yards from z${RAIL_ZOOMS.minor}); colour = FRA network class.`;
}

// ── live train → track tie ──────────────────────────────────────────────────

/** A train fix this far or less from a drawn track is named as on it; farther reads "no mapped track within". */
export const RAIL_TRAIN_MATCH_M = 60;

export function inRailCoverage(lon: number, lat: number): boolean {
  const b = RAIL_COVERAGE_BBOX;
  return Number.isFinite(lon) && Number.isFinite(lat) && lon >= b.west && lon <= b.east && lat >= b.south && lat <= b.north;
}

type Ring = ReadonlyArray<readonly [number, number] | number[]>;
export interface RailGeomFeature { properties?: RailProps | null; geometry?: { type: string; coordinates: unknown } | null }

/** metres from (lon, lat) to segment a-b on a local equirectangular plane (exact enough below a few km) */
function segDistM(lon: number, lat: number, a: readonly number[], b: readonly number[]): number {
  const k = Math.cos((lat * Math.PI) / 180);
  const ax = (a[0] - lon) * k, ay = a[1] - lat, bx = (b[0] - lon) * k, by = b[1] - lat;
  const dx = bx - ax, dy = by - ay;
  const L = dx * dx + dy * dy;
  const t = L > 0 ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / L)) : 0;
  const px = ax + t * dx, py = ay + t * dy;
  return (Math.sqrt(px * px + py * py) * Math.PI / 180) * GLOBE_RADIUS_M;
}

function lines(g: RailGeomFeature["geometry"]): Ring[] {
  if (!g) return [];
  if (g.type === "LineString") return [g.coordinates as Ring];
  if (g.type === "MultiLineString") return g.coordinates as Ring[];
  return [];
}

/** The nearest drawn track segment to a position, by real geometry distance; null when none is within maxM. */
export function nearestTrack(lon: number, lat: number, feats: readonly RailGeomFeature[], maxM = RAIL_TRAIN_MATCH_M):
  { props: RailProps; meters: number } | null {
  let best: { props: RailProps; meters: number } | null = null;
  for (const f of feats) {
    for (const ring of lines(f.geometry)) {
      for (let i = 0; i + 1 < ring.length; i++) {
        const d = segDistM(lon, lat, ring[i] as number[], ring[i + 1] as number[]);
        if (d <= maxM && (!best || d < best.meters)) best = { props: f.properties || {}, meters: d };
      }
    }
  }
  return best;
}

/** The train card's track row: the line it is on (with the measured distance), or why none is named. */
export function trainTrackFact(lon: number, lat: number, feats: readonly RailGeomFeature[] | null, units: UnitSystem = getUnits()):
  { label: string; value: string } {
  const label = "Track (rail network layer)";
  if (!inRailCoverage(lon, lat)) return { label, value: "outside our track coverage (FRA North American Rail Network only)" };
  if (!feats) return { label, value: "turn on the Rail network layer to name the track" };
  const hit = nearestTrack(lon, lat, feats);
  if (!hit) return { label, value: `no mapped track within ${fmtMeters(RAIL_TRAIN_MATCH_M, 0, units)} of this fix` };
  const p = hit.props;
  const name = str(p.ln) || str(p.sd) || str(p.br) || str(p.yd) || (isRailNet(str(p.net)) ? RAIL_NET_LABEL[str(p.net) as RailNet] : "a mapped track");
  return { label, value: `${name}, ${fmtMeters(hit.meters, 0, units)} from the reported position (FRA NARN)` };
}

/** Structural slice of maplibregl.Map the train tie reads (unit-testable fake). */
export interface RailQueryMap {
  getLayer(id: string): unknown;
  project(ll: { lng: number; lat: number } | [number, number]): { x: number; y: number };
  queryRenderedFeatures(box: [[number, number], [number, number]], opts: { layers: string[] }): RailGeomFeature[];
}
/** pixels around the train's screen point searched for drawn track (the metre test is nearestTrack's) */
export const RAIL_TRAIN_QUERY_PX = 24;

/** The rail features drawn around a position, or null when the rail layer is not on the map (card says so). */
export function railFeaturesNear(map: RailQueryMap, ll: { lng: number; lat: number } | null | undefined): RailGeomFeature[] | null {
  if (!ll || !Number.isFinite(ll.lng) || !Number.isFinite(ll.lat)) return null;
  try {
    if (!map.getLayer(RAIL_LAYER_ID)) return null;
    const pt = map.project([ll.lng, ll.lat]);
    const r = RAIL_TRAIN_QUERY_PX;
    return map.queryRenderedFeatures([[pt.x - r, pt.y - r], [pt.x + r, pt.y + r]], { layers: [RAIL_LAYER_ID] }) || [];
  } catch (err) {
    console.warn("[VT] rail track lookup skipped:", err);
    return null;
  }
}
