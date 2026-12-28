// Ocean sensors layer (Mike, 2026-12-15: "can we find these underwater sonar
// beacons ... any public data out there ... We do have buoys already on the
// map"): underwater and sea-floor instruments from lawfully published sources,
// one SYMBOL per kind (SYMBOLS NOT DOTS), colour = the kind's family, the legend
// rendered from the same icon registry the map draws.
//
// Data: client/public/ocean/ocean_sensors.json, built by
// scripts/ocean_sensors_build.py (inventory, exclusions and the LIMIT in
// research/ocean_sensors.md). RAW overlay: positions and identities as each
// operator publishes them, nothing inferred. The NDBC surface buoys stay on the
// "buoys" layer; nothing here duplicates them (DART stations are not in that
// feed; OOI moorings at an NDBC buoy's site name it as the same site).
//
// Hermetic (no React, no maplibre import): `npx tsx --test client/src/lib/oceanSensors.test.ts`.

import { cardTime, titleCaseName } from "./cardText.ts";
import { fmtMeters, getUnits, splitUnit, type UnitSystem } from "./units.ts";

export type SensorKind = "float" | "glider" | "pressure" | "hydrophone" | "observatory" | "mooring" | "sosus";

export const SENSOR_KIND_ORDER: readonly SensorKind[] = ["float", "glider", "pressure", "hydrophone", "observatory", "mooring", "sosus"];

export const SENSOR_KIND_LABEL: Readonly<Record<SensorKind, string>> = {
  float: "Argo profiling float (last surfacing)",
  glider: "Ocean glider (last report)",
  pressure: "DART tsunami bottom-pressure station",
  hydrophone: "CTBTO hydroacoustic station (nominal location)",
  observatory: "Cabled sea-floor observatory node",
  mooring: "Research mooring with sea-floor / sub-surface instruments",
  sosus: "Cold War SOSUS shore station (historical, declassified)",
};

export const SENSOR_KIND_ICON: Readonly<Record<SensorKind, string>> = {
  float: "vt-argo-float",
  glider: "vt-glider",
  pressure: "vt-seafloor-pressure",
  hydrophone: "vt-hydrophone",
  observatory: "vt-observatory-node",
  mooring: "vt-mooring",
  sosus: "vt-sosus-station",
};

export const SENSOR_KIND_COLOR: Readonly<Record<SensorKind, string>> = {
  float: "#38bdf8",       // sky: drifting instruments
  glider: "#a3e635",      // lime: steered instruments
  pressure: "#f97316",    // orange: hazard warning network
  hydrophone: "#f472b6",  // pink: acoustic monitoring
  observatory: "#facc15", // yellow: powered, cabled infrastructure
  mooring: "#2dd4bf",     // teal: anchored research instruments
  sosus: "#94a3b8",       // slate: history, not a live sensor
};

/** Declared caps (RENDERING & MOTION LAW IV); equals the build script's MAX_FEATURES. */
export const OCEAN_SENSORS_MAX_FEATURES = 8000;
export const OCEAN_SENSORS_SOURCE_ID = "ocean-sensors";
export const OCEAN_SENSORS_LAYER_ID = "ocean-sensors";
export const OCEAN_SENSORS_ATTRIBUTION = "Argo Program (CC BY 4.0) · NOAA NDBC DART · CTBTO IMS map · NSF Ocean Observatories Initiative · MBARI · U.S. IOOS Glider DAC · US Navy CUS history";
export const NOT_IN_SOURCES = "not in our sources";
export const SENSOR_LIMIT_NOTE =
  "Only officially published, declassified or openly licensed sources: no current military sensor positions (none are published), nothing from leaks, nothing inferred.";

export interface SensorRow {
  k: SensorKind; id: string; n?: string; lat: number; lon: number; t?: string | null; org?: string; src: string;
  url?: string; approx?: string; sub?: string; feed?: number; dac?: string; years?: string; loc_src?: string;
  depth_m?: number; cable?: string; ndbc?: string;
}
export interface SensorSource { name: string; url: string; licence: string; commercial_ok: boolean | null; credit: string }
export interface SensorDoc {
  built_at?: string;
  as_of?: { argo_index?: string | null; argo_window_days?: number; glider_window_days?: number; mooring_window_days?: number; ims_map?: string };
  counts?: Partial<Record<SensorKind, number>>;
  sources?: Record<string, SensorSource>;
  rows?: SensorRow[];
}

export function isSensorKind(v: unknown): v is SensorKind {
  return typeof v === "string" && (SENSOR_KIND_ORDER as readonly string[]).includes(v);
}

/** GeoJSON for the symbol layer (capped; rows with an unknown kind or bad position dropped). */
export function sensorFeatures(doc: SensorDoc | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = (doc?.rows || []).filter((r) => isSensorKind(r.k) && Number.isFinite(r.lat) && Number.isFinite(r.lon)
    && Math.abs(r.lat) <= 90 && Math.abs(r.lon) <= 180).slice(0, OCEAN_SENSORS_MAX_FEATURES);
  return { type: "FeatureCollection", features: rows.map((r, i) => ({ type: "Feature", properties: { k: r.k, i }, geometry: { type: "Point", coordinates: [r.lon, r.lat] } })) };
}

export function sensorIconExpression(): unknown[] {
  return ["match", ["get", "k"], ...SENSOR_KIND_ORDER.flatMap((k) => [k, SENSOR_KIND_ICON[k]]), SENSOR_KIND_ICON.float];
}
export function sensorColorExpression(): unknown[] {
  return ["match", ["get", "k"], ...SENSOR_KIND_ORDER.flatMap((k) => [k, SENSOR_KIND_COLOR[k]]), SENSOR_KIND_COLOR.float];
}

/** One symbol layer. Floats (~4,400) are small and let collide below z4 so
 *  the fixed stations stay readable; the fixed kinds always draw. */
export function sensorLayerDef(): Record<string, unknown> {
  return {
    id: OCEAN_SENSORS_LAYER_ID, type: "symbol", source: OCEAN_SENSORS_SOURCE_ID,
    layout: {
      "icon-image": sensorIconExpression(),
      "icon-size": ["interpolate", ["linear"], ["zoom"], 1, ["match", ["get", "k"], "float", 0.22, 0.34], 6, ["match", ["get", "k"], "float", 0.38, 0.5], 10, 0.62],
      // placement (not data-driven in the style spec): below z4 symbols may not overlap, and the sort key places
      // the fixed stations before the floats, so a float yields where they collide; from z4 everything draws
      "icon-allow-overlap": ["step", ["zoom"], false, 4, true],
      "symbol-sort-key": ["match", ["get", "k"], "float", 2, 1],
    },
    paint: { "icon-color": sensorColorExpression(), "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
  };
}

export interface SensorMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

export function addSensorLayer(map: SensorMap, doc: SensorDoc): void {
  if (!map.getSource(OCEAN_SENSORS_SOURCE_ID)) map.addSource(OCEAN_SENSORS_SOURCE_ID, { type: "geojson", data: sensorFeatures(doc), attribution: OCEAN_SENSORS_ATTRIBUTION });
  if (!map.getLayer(OCEAN_SENSORS_LAYER_ID)) map.addLayer(sensorLayerDef());
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeSensorLayer(map: SensorMap): boolean {
  try {
    if (map.getLayer(OCEAN_SENSORS_LAYER_ID)) map.removeLayer(OCEAN_SENSORS_LAYER_ID);
    if (map.getSource(OCEAN_SENSORS_SOURCE_ID)) map.removeSource(OCEAN_SENSORS_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** "3 h ago" / "4 d ago" from an ISO time (data age on every live row, Law V). */
export function ageWords(iso: string | null | undefined, now: number = Date.now()): string | null {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return null;
  const h = (now - t) / 3_600_000;
  if (h < 0) return "just now";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min ago`;
  if (h < 48) return `${Math.round(h)} h ago`;
  return `${Math.round(h / 24)} d ago`;
}

const WHAT: Readonly<Record<Exclude<SensorKind, "float">, string>> = {
  glider: "A buoyancy-driven underwater glider that dives and climbs along a planned track, reporting its position when it surfaces.",
  pressure: "A bottom-pressure recorder on the sea floor that detects tsunami waves passing overhead, relayed through a surface buoy by acoustic link and satellite.",
  hydrophone: "A station of the CTBTO International Monitoring System that listens for underwater explosions: hydrophones moored in the ocean's sound channel, cabled to shore, or an island seismometer that picks up the T-phase.",
  observatory: "A sea-floor observatory node: instruments on the sea bed (and profilers above it) powered and read through a cable from shore.",
  mooring: "A moored research array with instruments below the surface and on the sea floor.",
  sosus: "A Cold War shore station of the US Navy's Sound Surveillance System (SOSUS), where cables from sea-floor hydrophone arrays came ashore. The mission was declassified in 1991; this station is closed.",
};

const SOURCE_TAG: Readonly<Record<string, string>> = {
  argo: "ARGO", "ndbc-dart": "NOAA NDBC", "ctbto-ims": "CTBTO", ooi: "OOI", mbari: "MBARI", "ioos-gliders": "US IOOS", "us-navy-cus": "US NAVY · HISTORY",
};

export interface SensorCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[];
  facts: { label: string; value: string }[]; links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
  argoId?: string;
}

/** What this kind of instrument does; an Argo float's parking and profile depths (1,000 m and 2,000 m) in the reader's units. */
export function whatItIs(k: SensorKind, units: UnitSystem = getUnits()): string {
  const depth = (m: number) => { const { num, unit } = splitUnit(fmtMeters(m, 0, units)); return `${(Math.round(Number(num) / 100) * 100).toLocaleString("en-US")} ${unit ?? ""}`.trim(); };
  return k === "float"
    ? `A float that drifts at about ${depth(1000)} deep, dives to ${depth(2000)}, and comes up about every 10 days to send the temperature and salinity it measured by satellite.`
    : WHAT[k];
}

/** The click card, from the row the clicked feature points at (`i`). */
export function sensorDetail(i: number, doc: SensorDoc | null | undefined, now: number = Date.now(), units: UnitSystem = getUnits()): SensorCard | null {
  const r = doc?.rows?.[i];
  if (!r || !isSensorKind(r.k)) return null;
  const src = doc?.sources?.[r.src];
  const facts: { label: string; value: string }[] = [];
  const add = (label: string, value: string | null | undefined) => { if (value) facts.push({ label, value }); };
  add("What it is", whatItIs(r.k, units));
  if (r.k === "hydrophone") add("Station type", r.sub === "t-phase" ? "T-phase station (island seismometer)" : "Hydrophone station (underwater, cabled to shore)");
  add("Operator", r.org || NOT_IN_SOURCES);
  add("Identifier", r.k === "float" ? `WMO ${r.id}` : r.k === "pressure" ? `NDBC ${r.id}` : r.id);
  const age = ageWords(r.t, now);
  if (r.k === "float") add("Last surfaced", r.t ? `${cardTime(r.t) ?? r.t}${age ? ` (${age})` : ""}: it has drifted since` : NOT_IN_SOURCES);
  else if (r.k === "glider" || r.k === "observatory" || r.k === "mooring") add("Last data", r.t ? `${cardTime(r.t) ?? r.t}${age ? ` (${age})` : ""}` : null);
  if (r.k === "pressure") add("Live data feed", r.feed ? "NDBC lists a DART data feed for this station" : "NDBC lists no DART data feed for this station now");
  if (r.k === "sosus") add("In service", r.years || null);
  if (r.depth_m) add("Depth", fmtMeters(r.depth_m, 0, units));
  if (r.cable) add("Cable", r.cable);
  if (r.k === "hydrophone") add("Cable to shore", r.sub === "t-phase" ? null : "Yes: \"connected by 20 - 200 km long underwater cables to a land facility\" (CTBTO)");
  if (r.k === "observatory" && r.src === "ooi") add("Cable to shore", "Yes: OOI's cabled arrays run on fibre and power cable from Pacific City, Oregon (OOI)");
  if (r.ndbc) add("Same site as", `NDBC buoy ${r.ndbc} (on the buoys layer): these are the sea-floor / sub-surface instruments at that site`);
  add("Position", `${r.lat.toFixed(3)}, ${r.lon.toFixed(3)}${r.approx ? ` (${r.approx})` : ""}`);
  add("Source", src ? `${src.name} (${src.licence})` : r.src);
  const stats: { label: string; value: string }[] = [];
  if (age && r.k !== "sosus") stats.push({ label: r.k === "float" ? "Surfaced" : "Data", value: age });
  const links: { label: string; href: string }[] = [];
  if (r.url) links.push({ label: "Source page", href: r.url });
  if (r.loc_src) links.push({ label: "Location source", href: r.loc_src });
  if (r.k === "float") links.push({ label: "Float on Argo Fleet Monitoring", href: `https://fleetmonitoring.euro-argo.eu/float/${encodeURIComponent(r.id)}` });
  if (r.k === "pressure") links.push({ label: "NDBC station page", href: `https://www.ndbc.noaa.gov/station_page.php?station=${encodeURIComponent(r.id)}` });
  const title = titleCaseName(r.n) || (r.k === "float" ? `Argo float ${r.id}` : r.k === "glider" ? `Glider ${r.id}` : r.id);
  return {
    title,
    subtitle: SENSOR_KIND_LABEL[r.k],
    body: [src?.credit ? `${src.credit}` : null, SENSOR_LIMIT_NOTE].filter(Boolean).join("\n\n"),
    stats, facts, links,
    ...(r.k === "float" && /^\d{5,7}$/.test(r.id) ? { argoId: r.id } : {}),
    sourceTag: SOURCE_TAG[r.src] || r.src.toUpperCase(),
    sourceUrl: r.url || src?.url || "",
  };
}

/** Layers-panel status line: counts per kind and each source's data age. */
export function sensorStatusNote(doc: SensorDoc | null | undefined): string {
  const c = doc?.counts || {};
  const parts = SENSOR_KIND_ORDER.filter((k) => c[k]).map((k) => `${(c[k] || 0).toLocaleString("en-US")} ${SENSOR_KIND_LABEL[k].split(" (")[0].toLowerCase()}`);
  const a = doc?.as_of;
  const argo = a?.argo_index && /^\d{14}$/.test(a.argo_index) ? `${a.argo_index.slice(0, 4)}-${a.argo_index.slice(4, 6)}-${a.argo_index.slice(6, 8)}` : null;
  return `${parts.join(", ")}. Snapshot built ${(doc?.built_at || "").slice(0, 10) || "unknown date"}${argo ? `; Argo index of ${argo}, floats that surfaced in the ${a?.argo_window_days} days before it` : ""}; CTBTO stations from its ${a?.ims_map || ""} IMS map. NDBC surface buoys are on the buoys layer. ${SENSOR_LIMIT_NOTE}`;
}
