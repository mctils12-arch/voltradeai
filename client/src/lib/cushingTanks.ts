// Oil tank levels at Cushing, Oklahoma (registry id tank_fill): every tank at its true size, open-roof tanks filled to
// the level read from the shadow inside them in the newest clear satellite picture.
//
// Data: GET /api/data/cushing-tanks (server/cushingTanks.ts; the method is in cushing_tanks.py). A level is a
// MEASURED ESTIMATE and is shown with its date and with how far off such readings were when they were checked.
// A closed-roof tank hides its level from above and a small one is too small to read: both are drawn grey, without a
// number. Not a trading signal, and nothing here says so of itself.
//
// Zoomed out, one tank symbol stands for the hub and carries its total; from TANKS_FROM_ZOOM on, the tanks themselves.
// Hermetic: no React, no maplibre import. `npx tsx --test client/src/lib/cushingTanks.test.ts`.

import { fmtMeters, getUnits, type UnitSystem } from "./units.ts";

export type TankKind = "r" | "n" | "f" | "s";
export interface Tank { id: string; lon: number; lat: number; /** metres */ r: number; wall: number; /** r: read, n: no clear reading lately, f: closed roof, s: too small to read well */ k: TankKind; pct?: number; date?: string }
export interface TankDoc {
  checked: string; picture: string; tanks: Tank[];
  hub: { date: string; mbbl: number; pictures: number }[];
  /** [week ending, million barrels] */
  eia: [string, number][];
  accuracy: { tank: { typicalPoints: number; within10Share: number; over20Share: number; tanks: number }; hub: { averageMbbl: number; readings: number; from: string; to: string }; combined: { averageMbbl: number; countAloneMbbl: number } };
  /** the government's last count carried to the newest picture by the change our own total shows; null when no picture is newer than the count */
  combined: { mbbl: number; date: string; week: string; count: number } | null;
  counts: Record<TankKind, number>;
}

export const TANKS_URL = "/api/data/cushing-tanks";
export const TANKS_SOURCE = "cushing-tanks";
export const TANKS_POINT_SOURCE = "cushing-tanks-at";
export const TANKS_HUB_SOURCE = "cushing-hub";
export const TANK_SHELL_LAYER = "cushing-tanks-shell";
export const TANK_OIL_LAYER = "cushing-tanks-oil";
export const TANK_LABEL_LAYER = "cushing-tanks-label";
export const TANK_HUB_LAYER = "cushing-hub";
export const TANK_ICON = "vt-oil-tank";
export const TANK_ATTRIBUTION = "Contains modified Copernicus Sentinel data · USGS 3DEP · US EIA · © OpenStreetMap contributors";
export const TANK_SOURCE_URL = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=W_EPC0_SAX_YCUOK_MBBL&f=W";
export const TANKS_FROM_ZOOM = 11.5;
export const HUB_UNTIL_ZOOM = 12;
export const HUB_AT: [number, number] = [-96.755, 35.945];
/** where the card's button goes: the middle of the largest group of tanks, tilted so the levels stand up */
export const HUB_VIEW = { center: [-96.7545, 35.938] as [number, number], zoom: 14.6, pitch: 55, bearing: -20 };
/** 340 tanks of 32 corners and their labels: under 1 MB on the graphics card. */
export const TANK_MAX_FEATURES = 600;

/** One hue, light to dark: more oil, darker. The lightest is still yellow: most real roofs are white. */
export const TANK_LEVELS: readonly { from: number; to: number; color: string; label: string }[] = [
  { from: 0, to: 20, color: "#ffe98a", label: "Under 20% full" },
  { from: 20, to: 40, color: "#fdbf2d", label: "20 to 40% full" },
  { from: 40, to: 60, color: "#ee8a16", label: "40 to 60% full" },
  { from: 60, to: 80, color: "#b35309", label: "60 to 80% full" },
  { from: 80, to: 101, color: "#642706", label: "80% full or more" },
];
export const TANK_UNREAD_COLOR = "#94a3b8";
export const TANK_UNREAD_LABEL = "No level: closed roof, small tank or no clear picture";
export const levelColor = (pct: number): string => (TANK_LEVELS.find((l) => pct < l.to) ?? TANK_LEVELS[TANK_LEVELS.length - 1]).color;

const BBL_PER_M3 = 6.28981;
/** the room under the roof, barrels */
export const tankRoomBbl = (t: Pick<Tank, "r" | "wall">): number => Math.PI * t.r * t.r * t.wall * BBL_PER_M3;
export const tankOilBbl = (t: Pick<Tank, "r" | "wall" | "pct">): number => (tankRoomBbl(t) * (t.pct ?? 0)) / 100;
/** to about two figures: the reading is no finer than that */
export function roundBbl(n: number): string {
  if (!(n > 0)) return "0";
  const step = 10 ** Math.max(3, Math.floor(Math.log10(n)) - 1);
  return (Math.round(n / step) * step).toLocaleString("en-US");
}

/** A reading this low is within its error of empty, so it is said as "under 5%". */
export const LOW_PCT = 5;
export const levelText = (pct: number): string => (pct < LOW_PCT ? `<${LOW_PCT}%` : `${pct}%`);
const levelWords = (pct: number): string => (pct < LOW_PCT ? `under ${LOW_PCT}% full` : `about ${pct}% full`);

/** A circle on the ground, `n` corners. */
export function tankRing(lon: number, lat: number, rM: number, n = 32): [number, number][] {
  const dLat = rM / 110_950, dLon = rM / (111_320 * Math.cos((lat * Math.PI) / 180));
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const a = ((i % n) / n) * 2 * Math.PI;
    out.push([+(lon + dLon * Math.cos(a)).toFixed(6), +(lat + dLat * Math.sin(a)).toFixed(6)]);
  }
  return out;
}

type Feature = { type: "Feature"; properties: Record<string, unknown>; geometry: { type: string; coordinates: unknown } };
const fc = (features: Feature[]) => ({ type: "FeatureCollection" as const, features });

/** The three small GeoJSON sources. Empty floating tanks keep a sliver of oil so their colour shows. */
export function tankGeo(d: TankDoc) {
  const shells: Feature[] = [], points: Feature[] = [];
  for (const t of d.tanks.slice(0, TANK_MAX_FEATURES)) {
    const read = t.k === "r" && t.pct != null;
    const properties = {
      id: t.id, k: t.k, wall: t.wall, color: read ? levelColor(t.pct!) : TANK_UNREAD_COLOR,
      ...(read ? { pct: t.pct, oil: Math.max(0.4, (t.wall * t.pct!) / 100), text: levelText(t.pct!) } : {}),
    };
    shells.push({ type: "Feature", properties, geometry: { type: "Polygon", coordinates: [tankRing(t.lon, t.lat, t.r)] } });
    // a little inside the wall: two faces in one place flicker
    if (read) shells.push({ type: "Feature", properties: { ...properties, in: 1 }, geometry: { type: "Polygon", coordinates: [tankRing(t.lon, t.lat, t.r - Math.max(1.2, t.r * 0.05))] } });
    if (read) points.push({ type: "Feature", properties, geometry: { type: "Point", coordinates: [t.lon, t.lat] } });
  }
  const last = d.hub[d.hub.length - 1];
  const hub: Feature = { type: "Feature", properties: { hub: 1, name: "Cushing oil tanks", text: `${Math.round(last.mbbl)}M barrels` }, geometry: { type: "Point", coordinates: HUB_AT } };
  return { shells: fc(shells), points: fc(points), hub: fc([hub]) };
}

const FONT = ["Open Sans Semibold"];
export function tankLayerDefs(color: string): Record<string, unknown>[] {
  return [
    // the oil: as high as it stands in the tank
    { id: TANK_OIL_LAYER, type: "fill-extrusion", source: TANKS_SOURCE, minzoom: TANKS_FROM_ZOOM, filter: ["has", "in"],
      paint: { "fill-extrusion-color": ["get", "color"], "fill-extrusion-height": ["get", "oil"], "fill-extrusion-base": 0, "fill-extrusion-opacity": 0.95, "fill-extrusion-vertical-gradient": true } },
    // the tank round it: clear over the oil, grey where there is no level
    { id: TANK_SHELL_LAYER, type: "fill-extrusion", source: TANKS_SOURCE, minzoom: TANKS_FROM_ZOOM, filter: ["!", ["has", "in"]],
      paint: { "fill-extrusion-color": ["case", ["==", ["get", "k"], "r"], "#e8f1fb", TANK_UNREAD_COLOR], "fill-extrusion-height": ["get", "wall"], "fill-extrusion-base": 0, "fill-extrusion-opacity": 0.28 } },
    { id: TANK_LABEL_LAYER, type: "symbol", source: TANKS_POINT_SOURCE, minzoom: 14,
      layout: { "text-field": ["get", "text"], "text-font": FONT, "text-size": ["interpolate", ["linear"], ["zoom"], 14, 10.5, 16, 14], "text-allow-overlap": false, "text-padding": 1 },
      paint: { "text-color": "#ffffff", "text-halo-color": "#0b1220", "text-halo-width": 1.6 } },
    { id: TANK_HUB_LAYER, type: "symbol", source: TANKS_HUB_SOURCE, maxzoom: HUB_UNTIL_ZOOM,
      layout: { "icon-image": TANK_ICON, "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.45, 8, 0.8], "icon-allow-overlap": true, "icon-ignore-placement": true,
        "text-field": ["step", ["zoom"], "", 5, ["get", "text"]], "text-font": FONT, "text-size": 12, "text-anchor": "top", "text-offset": [0, 1.3], "text-optional": true },
      paint: { "icon-color": color, "icon-halo-color": "#0b1220", "icon-halo-width": 1, "text-color": "#ffffff", "text-halo-color": "#0b1220", "text-halo-width": 1.6 } },
  ];
}
export const TANK_CLICK_LAYERS: readonly string[] = [TANK_SHELL_LAYER, TANK_LABEL_LAYER, TANK_HUB_LAYER];
const SOURCES = [TANKS_SOURCE, TANKS_POINT_SOURCE, TANKS_HUB_SOURCE];

export interface TankMap {
  getSource(id: string): unknown;
  addSource(id: string, src: unknown): void;
  removeSource(id: string): void;
  getLayer(id: string): unknown;
  addLayer(def: unknown, beforeId?: string): void;
  removeLayer(id: string): void;
}
export function addTankLayers(map: TankMap, d: TankDoc, color: string): void {
  const g = tankGeo(d);
  const data: Record<string, unknown> = { [TANKS_SOURCE]: g.shells, [TANKS_POINT_SOURCE]: g.points, [TANKS_HUB_SOURCE]: g.hub };
  for (const id of SOURCES) if (!map.getSource(id)) map.addSource(id, { type: "geojson", data: data[id], attribution: TANK_ATTRIBUTION });
  for (const def of tankLayerDefs(color)) if (!map.getLayer(def.id as string)) map.addLayer(def);
}
/** false when the style is already gone (page leaving) */
export function removeTankLayers(map: TankMap): boolean {
  try {
    for (const id of [TANK_HUB_LAYER, TANK_LABEL_LAYER, TANK_SHELL_LAYER, TANK_OIL_LAYER]) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of SOURCES) if (map.getSource(id)) map.removeSource(id);
    return true;
  } catch { return false; }
}

// ── words ───────────────────────────────────────────────────────────────────
export const day = (iso: string): string => new Date(`${iso.slice(0, 10)}T12:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const million = (n: number): string => `${n.toFixed(1)} million barrels`;
export const NOT_A_SIGNAL = "This is a reading of what is in the tanks, not a trading signal.";

/** How sure one tank's reading is, in plain words. */
export const tankSureness = (d: TankDoc): string =>
  `Checked against a laser survey, half of such tanks read within about ${d.accuracy.tank.typicalPoints} points of the true level and ${Math.round(d.accuracy.tank.within10Share * 100)}% within 10 points. ${Math.round(d.accuracy.tank.over20Share * 100)}% were more than 20 points off, some of them because the oil moved in the day between.`;
export const hubSureness = (d: TankDoc): string =>
  `Over ${d.accuracy.hub.readings} pictures from ${d.accuracy.hub.from.slice(0, 4)} to ${d.accuracy.hub.to.slice(0, 4)}, the total was on average ${d.accuracy.hub.averageMbbl} million barrels off the government's count.`;
export const combinedSureness = (d: TankDoc): string =>
  `The combined total starts from the government's last weekly count and adds the change our pictures show since. It was on average ${d.accuracy.combined.averageMbbl} million barrels off, against ${d.accuracy.combined.countAloneMbbl.toFixed(1)} for that last count alone, so it leans on the count and is no check on it.`;

export interface TankCard {
  title: string; subtitle: string; body: string; peek: string; tankPanel: string;
  facts: { label: string; value: string }[]; stats: { label: string; value: string }[]; sourceTag: string; sourceUrl: string;
}
const READ_FROM = "Read from the shadow inside the tank: its roof floats on the oil, so the lower the oil, the longer the shadow.";

export function tankDetail(t: Tank, d: TankDoc, units: UnitSystem = getUnits()): TankCard {
  const read = t.k === "r" && t.pct != null && t.date;
  const wide = fmtMeters(2 * t.r, 0, units), high = fmtMeters(t.wall, 0, units);
  const facts: { label: string; value: string }[] = [];
  if (read) {
    facts.push({ label: "Satellite picture", value: day(t.date!) });
    const low = t.pct! < LOW_PCT, most = { ...t, pct: LOW_PCT };
    facts.push({ label: "Oil in it", value: low ? `under ${roundBbl(tankOilBbl(most))} barrels` : `about ${roundBbl(tankOilBbl(t))} barrels` });
    facts.push({ label: "Oil stands", value: low ? `under ${fmtMeters((t.wall * LOW_PCT) / 100, 0, units)} deep` : `about ${fmtMeters((t.wall * t.pct!) / 100, 0, units)} deep` });
  }
  facts.push({ label: "Tank", value: `${wide} wide, ${high} high` });
  facts.push({ label: "Holds up to", value: `about ${roundBbl(tankRoomBbl(t))} barrels` });
  facts.push({ label: "Tank size from", value: "US Geological Survey laser survey, Dec 31, 2022" });
  const why = t.k === "f" ? "This tank has a closed roof, so its level can't be seen from above."
    : t.k === "s" ? "This tank is too small for the satellite's pictures, so its level isn't shown."
      : `No clear picture of this tank in the 45 days up to ${day(d.picture)}, so its level isn't shown.`;
  return {
    title: read ? `Oil tank, ${levelWords(t.pct!)}` : "Oil tank",
    subtitle: read ? `Cushing, Oklahoma · ${day(t.date!)}` : `Cushing, Oklahoma · ${t.k === "f" ? "closed roof, level hidden" : t.k === "s" ? "too small to read" : "no clear picture lately"}`,
    peek: read ? `${levelWords(t.pct!).replace(/^./, (c) => c.toUpperCase())} on ${day(t.date!)}` : why,
    body: read ? `${READ_FROM} ${tankSureness(d)}\n\n${NOT_A_SIGNAL}` : why,
    stats: read ? [{ label: "Full", value: levelText(t.pct!) }, { label: "Barrels", value: t.pct! < LOW_PCT ? `<${roundBbl(tankOilBbl({ ...t, pct: LOW_PCT }))}` : `~${roundBbl(tankOilBbl(t))}` }] : [{ label: "Wide", value: wide }, { label: "High", value: high }],
    facts, sourceTag: "Sentinel-2", sourceUrl: TANK_SOURCE_URL, tankPanel: read ? t.id : "",
  };
}

export function hubDetail(d: TankDoc): TankCard {
  const h = d.hub[d.hub.length - 1], e = d.eia[d.eia.length - 1];
  return {
    title: "Cushing oil tanks", subtitle: `Cushing, Oklahoma · ${day(h.date)}`,
    peek: `About ${Math.round(h.mbbl)} million barrels on ${day(h.date)}`,
    stats: [{ label: "Pictures alone", value: `~${Math.round(h.mbbl)}M` }, ...(d.combined ? [{ label: "Combined", value: `~${Math.round(d.combined.mbbl)}M` }] : []), { label: "Government", value: `${e[1].toFixed(1)}M` }],
    facts: [
      { label: "From pictures alone", value: `about ${Math.round(h.mbbl)} million barrels, ${day(h.date)}` },
      ...(d.combined ? [{ label: "Count and pictures combined", value: `about ${Math.round(d.combined.mbbl)} million barrels, ${day(d.combined.date)}` }] : []),
      { label: "Government's count", value: `${million(e[1])}, week ending ${day(e[0])}` },
      { label: "Tanks with a level", value: `${d.counts.r} of ${d.tanks.length}` },
      { label: "No level shown", value: `${d.counts.f} closed roofs, ${d.counts.s} small, ${d.counts.n} without a clear picture` },
      { label: "Last looked", value: day(d.checked) },
    ],
    body: `From pictures alone: ${hubSureness(d).replace(/^O/, "o")} That total is scaled up for tanks that can't be read, with a scale set on the government's counts of 2017 to 2022.${d.combined ? `\n\n${combinedSureness(d)}` : ""}\n\nA clear picture comes about once a week, and clouds can stretch that to several weeks.\n\n${NOT_A_SIGNAL}`,
    sourceTag: "Sentinel-2", sourceUrl: TANK_SOURCE_URL, tankPanel: "hub",
  };
}

export const tankStatusNote = (d: TankDoc): string => {
  const h = d.hub[d.hub.length - 1];
  return `Cushing, Oklahoma: ${d.counts.r} tanks read, newest clear picture ${day(d.picture)}. About ${Math.round(h.mbbl)} million barrels in all; such totals were on average ${d.accuracy.hub.averageMbbl} million off the government's count.`;
};
