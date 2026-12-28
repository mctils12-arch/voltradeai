// AIRPORT WEATHER layer (2026-12-16, map work order item 15): live METAR and
// TAF for every reporting airport, from the Aviation Weather Center's bulk
// cache files (server/airportWx.ts polls them once per server every 5 min).
// RAW overlay: each report as issued, decoded field by field.
//
// SYMBOL (SYMBOLS NOT DOTS): a station-model wind barb — a station circle
// with a staff pointing INTO the wind (the direction it blows from, as the
// report states it) and the standard feathers (half barb 5 kt, barb 10 kt,
// pennant 50 kt); calm is the double circle, variable (VRB) a circle with
// an arrow ring, no wind group a plain circle. Colour = the FAA flight
// category AWC publishes with the report, in the FAA's own convention:
// VFR green, MVFR blue, IFR red, LIFR magenta (a domain convention, like
// knots for wind). A report without a category is grey, "not published".
//
// Hermetic (no React, no maplibre): `npx tsx --test client/src/lib/airportWx.test.ts`.

import { zoomedInOnly } from "./farPoints.ts";
import { fmtCelsius, fmtKm, fmtMeters, getUnits, KM_PER_MI, M_PER_FT, type UnitSystem } from "./units.ts";
import { fmtClockDay, fmtRelative } from "./timeDisplay.ts";

export type FlightCat = "VFR" | "MVFR" | "IFR" | "LIFR";
export const FLIGHT_CATS: readonly FlightCat[] = ["VFR", "MVFR", "IFR", "LIFR"];

/** FAA flight-category colours (convention: VFR green, MVFR blue, IFR red, LIFR magenta). */
export const FLIGHT_CAT_COLOR: Readonly<Record<FlightCat | "none", string>> = {
  VFR: "#22c55e", MVFR: "#3b82f6", IFR: "#ef4444", LIFR: "#d946ef", none: "#94a3b8",
};
export const FLIGHT_CAT_LABEL: Readonly<Record<FlightCat | "none", string>> = {
  VFR: "VFR: ceiling above 3,000 ft and visibility over 5 mi",
  MVFR: "MVFR: ceiling 1,000 to 3,000 ft or visibility 3 to 5 mi",
  IFR: "IFR: ceiling 500 to under 1,000 ft or visibility 1 to under 3 mi",
  LIFR: "LIFR: ceiling under 500 ft or visibility under 1 mi",
  none: "No flight category published with the report",
};

export const AIRPORT_WX_SOURCE_ID = "airport-wx";
export const AIRPORT_WX_LAYER_ID = "airport-wx-sym";
/** Law IV: declared caps (server AIRPORT_WX_MAX_FEATURES; one symbol per station, ~5,100 today). */
export const AIRPORT_WX_MAX_FEATURES = 8000;
/** ~5k points × ~90 B GeoJSON + one 40px SDF sprite per barb bucket. */
export const AIRPORT_WX_VRAM_BUDGET_BYTES = 2 * 1024 * 1024;
export const AIRPORT_WX_POLL_MS = 5 * 60_000;
export const AIRPORT_WX_ATTRIBUTION = "NOAA/NWS Aviation Weather Center";
export const NOT_PUBLISHED = "not published";

// ── barb icons ──────────────────────────────────────────────────────────────
export const BARB_STEP_KT = 5;
export const BARB_MAX_KT = 95;
export const BARB_SPEEDS: readonly number[] = Array.from({ length: BARB_MAX_KT / BARB_STEP_KT + 1 }, (_, i) => i * BARB_STEP_KT);
export const BARB_ICON_CALM = "vt-wxbarb-calm";
export const BARB_ICON_VRB = "vt-wxbarb-vrb";
export const BARB_ICON_NOWIND = "vt-wxbarb-nowind";
export const barbIconName = (kt: number) => `vt-wxbarb-${kt}`;

/** Feather counts for a speed rounded to the nearest 5 kt (WMO station model). */
export function barbFeathers(speedKt: number): { pennants: number; barbs: number; halves: number; bucket: number } {
  const bucket = Math.min(BARB_MAX_KT, Math.max(0, Math.round(speedKt / BARB_STEP_KT) * BARB_STEP_KT));
  let r = bucket;
  const pennants = Math.floor(r / 50); r -= pennants * 50;
  const barbs = Math.floor(r / 10); r -= barbs * 10;
  return { pennants, barbs, halves: r >= 5 ? 1 : 0, bucket };
}

export type WindKind = "calm" | "vrb" | "dir" | "missing";
export function barbIconFor(wind: WindKind, speedKt: number | null): string {
  if (wind === "calm") return BARB_ICON_CALM;
  if (wind === "vrb") return BARB_ICON_VRB;
  if (wind !== "dir" || speedKt == null) return BARB_ICON_NOWIND;
  return barbIconName(barbFeathers(speedKt).bucket);
}

// ── map payload → GeoJSON ──────────────────────────────────────────────────
export interface AirportWxPayload {
  warming_up?: boolean; time?: number; file_time?: string | null; error?: string | null; count?: number;
  counts?: Record<string, number>; fields?: string[]; rows?: Array<Array<string | number | null>>;
}

const isCat = (v: unknown): v is FlightCat => typeof v === "string" && (FLIGHT_CATS as readonly string[]).includes(v);

export function airportWxFeatures(d: AirportWxPayload | null | undefined): { type: "FeatureCollection"; features: Array<{ type: "Feature"; geometry: { type: "Point"; coordinates: [number, number] }; properties: Record<string, string | number> }> } {
  const f = d?.fields || [];
  const ix = (n: string) => f.indexOf(n);
  const I = { id: ix("id"), lat: ix("lat"), lon: ix("lon"), cat: ix("cat"), wdir: ix("wdir"), wspd: ix("wspd"), wind: ix("wind"), t: ix("t") };
  const out: ReturnType<typeof airportWxFeatures>["features"] = [];
  for (const r of d?.rows || []) {
    if (out.length >= AIRPORT_WX_MAX_FEATURES) break;
    const lat = Number(r[I.lat]), lon = Number(r[I.lon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;
    const cat = isCat(r[I.cat]) ? (r[I.cat] as FlightCat) : null;
    const wind = (["calm", "vrb", "dir", "missing"].includes(String(r[I.wind])) ? r[I.wind] : "missing") as WindKind;
    const wspd = r[I.wspd] == null ? null : Number(r[I.wspd]);
    const wdir = wind === "dir" && r[I.wdir] != null ? Number(r[I.wdir]) : 0;
    out.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: [lon, lat] },
      properties: {
        id: String(r[I.id]), c: cat ?? "none", b: barbIconFor(wind, wspd), r: Number.isFinite(wdir) ? wdir : 0,
        // worse weather draws first where symbols collide at low zoom
        k: cat === "LIFR" ? 0 : cat === "IFR" ? 1 : cat === "MVFR" ? 2 : cat === "VFR" ? 3 : 4,
      },
    });
  }
  return { type: "FeatureCollection", features: out };
}

export function catColorExpression(): unknown[] {
  return ["match", ["get", "c"], ...FLIGHT_CATS.flatMap((c) => [c, FLIGHT_CAT_COLOR[c]]), FLIGHT_CAT_COLOR.none];
}

/** One symbol layer: the barb icon, rotated on the MAP to the reported direction (the staff points into the wind). */
export function airportWxLayerDef(): Record<string, unknown> {
  return {
    id: AIRPORT_WX_LAYER_ID, type: "symbol", source: AIRPORT_WX_SOURCE_ID,
    layout: {
      "icon-image": ["get", "b"],
      "icon-rotate": ["get", "r"],
      "icon-rotation-alignment": "map",
      "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.55, 6, 0.72, 10, 0.95],
      // below z5 barbs may not overlap (worse categories win the space); from z5 every station draws
      "icon-allow-overlap": ["step", ["zoom"], false, 5, true],
      "icon-ignore-placement": ["step", ["zoom"], false, 5, true],
      "symbol-sort-key": ["get", "k"],
    },
    paint: { "icon-color": catColorExpression(), "icon-halo-color": "rgba(5,10,19,0.95)", "icon-halo-width": 1.2 },
  };
}

export interface WxMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
}

/** Adds the layer or swaps its data (setData, no re-add). */
export function upsertAirportWxLayer(map: WxMap, d: AirportWxPayload): number {
  const fc = airportWxFeatures(d);
  const src = map.getSource(AIRPORT_WX_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  if (src?.setData) src.setData(fc);
  else map.addSource(AIRPORT_WX_SOURCE_ID, { type: "geojson", data: fc, attribution: AIRPORT_WX_ATTRIBUTION });
  if (!map.getLayer(AIRPORT_WX_LAYER_ID)) map.addLayer(zoomedInOnly(airportWxLayerDef()));
  return fc.features.length;
}

/** Teardown on toggle-off (Law IV): layer then source; false when the style is already gone. */
export function removeAirportWxLayer(map: WxMap | null | undefined): boolean {
  if (!map) return false;
  try {
    if (map.getLayer(AIRPORT_WX_LAYER_ID)) map.removeLayer(AIRPORT_WX_LAYER_ID);
    if (map.getSource(AIRPORT_WX_SOURCE_ID)) map.removeSource(AIRPORT_WX_SOURCE_ID);
    return true;
  } catch {
    return false;
  }
}

/** Layers-panel status: counts per category + the poll's data age (Law V). */
export function airportWxStatusNote(d: AirportWxPayload | null | undefined, now: number = Date.now()): string {
  const c = d?.counts || {};
  const parts = [...FLIGHT_CATS, "none"].filter((k) => c[k]).map((k) => `${(c[k] || 0).toLocaleString("en-US")} ${k === "none" ? "no category" : k}`);
  const age = d?.time ? `polled ${fmtRelative(d.time, now)}` : "poll time unknown";
  return `${(d?.count ?? 0).toLocaleString("en-US")} reporting stations: ${parts.join(", ")} · AWC METAR cache, ${age}${d?.error ? ` · last poll failed (${d.error}), showing the last good one` : ""}`;
}

// ── card ────────────────────────────────────────────────────────────────────
export interface SkyLayer { cover: string; baseFt: number | null }
export interface MetarObs {
  id: string; lat: number; lon: number; raw: string; t: number; type: string; cat: FlightCat | null;
  tempC: number | null; dewC: number | null; wdir: number | null; wspd: number | null; wgst: number | null; wind: WindKind;
  visSm: number | null; visPlus: boolean; altimInHg: number | null; slpHpa: number | null; wx: string | null;
  sky: SkyLayer[]; vertVisFt: number | null; ceilingFt: number | null; elevM: number | null;
}
export interface TafPeriod {
  from: number | null; to: number | null; change: string | null; prob: number | null; wdir: number | null; wvrb: boolean;
  wspd: number | null; wgst: number | null; visSm: number | null; visPlus: boolean; wx: string | null; sky: SkyLayer[]; vertVisFt: number | null;
}
export interface Taf { id: string; raw: string; issued: number | null; validFrom: number | null; validTo: number | null; periods: TafPeriod[] }
export type TrendPoint = [number, number, number | null, number | null, number | null, number | null, number | null, number | null];
export interface AirportWxDetail {
  id: string; name: { site: string; state: string | null; country: string | null; faa: string | null; iata: string | null } | null;
  obs: MetarObs | null; taf: Taf | null; trend: TrendPoint[]; at: number; fileTime: string | null; tafAt: number | null; error: string | null;
}


export function windWords(o: { wind: WindKind; wdir: number | null; wspd: number | null; wgst: number | null }): string {
  if (o.wind === "calm") return "Calm";
  if (o.wind === "missing") return o.wspd == null ? NOT_PUBLISHED : `${o.wspd} kt, direction not in the report`;
  const g = o.wgst != null ? ` gusting ${o.wgst}` : "";
  if (o.wind === "vrb") return `Variable at ${o.wspd ?? "?"}${g} kt`;
  return `From ${String(o.wdir ?? 0).padStart(3, "0")}° at ${o.wspd ?? "?"}${g} kt`;
}

export function visWords(visSm: number | null, plus: boolean, units: UnitSystem = getUnits()): string {
  if (visSm == null) return NOT_PUBLISHED;
  return `${plus ? "at least " : ""}${fmtKm(visSm * KM_PER_MI, visSm * KM_PER_MI < 5 ? 1 : 0, units)}`;
}

export function ceilingWords(ft: number | null, units: UnitSystem = getUnits()): string {
  return ft == null ? "No ceiling (no broken or overcast layer)" : `${fmtMeters(ft * M_PER_FT, 0, units)} above ground`;
}

const COVER: Record<string, string> = { SKC: "sky clear", CLR: "clear below 12,000 ft", CAVOK: "ceiling and visibility OK", FEW: "few", SCT: "scattered", BKN: "broken", OVC: "overcast", OVX: "sky obscured", NSC: "no significant cloud", NCD: "no cloud detected" };
export function skyWords(sky: SkyLayer[], vv: number | null, units: UnitSystem = getUnits()): string {
  const parts = sky.map((l) => `${COVER[l.cover] || l.cover}${l.baseFt != null ? ` at ${fmtMeters(l.baseFt * M_PER_FT, 0, units)}` : ""}`);
  if (vv != null) parts.push(`vertical visibility ${fmtMeters(vv * M_PER_FT, 0, units)}`);
  return parts.length ? parts.join(", ") : NOT_PUBLISHED;
}

export function altimWords(inHg: number | null): string {
  return inHg == null ? NOT_PUBLISHED : `${inHg.toFixed(2)} inHg (${Math.round(inHg * 33.8639)} hPa)`;
}

const CHANGE: Record<string, string> = { FM: "From", BECMG: "Becoming", TEMPO: "Temporarily", PROB: "Chance" };
/** One readable line per TAF period: "From 21:00Z to 05:00Z: wind ..., visibility ..., ..." (times through timeDisplay). */
export function tafLines(taf: Taf | null, now: number = Date.now(), units: UnitSystem = getUnits()): string[] {
  if (!taf) return [];
  return taf.periods.map((p) => {
    const head = p.change === "PROB" ? `${p.prob ?? "?"}% chance` : p.change ? CHANGE[p.change] || p.change : "Initially";
    const span = p.from != null && p.to != null ? ` ${fmtClockDay(p.from, now)} to ${fmtClockDay(p.to, now)}` : "";
    const bits: string[] = [];
    if (p.wspd != null) bits.push(p.wspd === 0 ? "calm" : p.wvrb ? `wind variable ${p.wspd}${p.wgst ? `G${p.wgst}` : ""} kt` : `wind ${String(p.wdir ?? 0).padStart(3, "0")}° ${p.wspd}${p.wgst ? ` gusting ${p.wgst}` : ""} kt`);
    if (p.visSm != null) bits.push(`visibility ${visWords(p.visSm, p.visPlus, units)}`);
    if (p.wx) bits.push(p.wx);
    if (p.sky.length || p.vertVisFt != null) bits.push(skyWords(p.sky, p.vertVisFt, units));
    return `${head}${span}: ${bits.join(", ") || "no change stated"}`;
  });
}

export interface WxCard {
  title: string; subtitle: string; body: string; stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

export function stationTitle(d: Pick<AirportWxDetail, "id" | "name">): string {
  const n = d.name;
  if (!n) return d.id;
  const where = [n.state, n.country && n.country !== "US" ? n.country : null].filter(Boolean).join(", ");
  return `${n.site}${where ? `, ${where}` : ""} (${d.id})`;
}

/** The click card: same structure as the buoy card (title, observation-time subtitle, the reading, the source). */
export function airportWxCard(d: AirportWxDetail, now: number = Date.now(), units: UnitSystem = getUnits()): WxCard {
  const o = d.obs;
  const stats: WxCard["stats"] = [];
  const facts: WxCard["facts"] = [];
  if (o) {
    stats.push({ label: "Category", value: o.cat ?? "—" });
    // knots stay knots in both unit systems (aviation convention, lib/units.ts); the unit sits in the label so the chip never cuts
    stats.push({ label: "Wind kt", value: o.wind === "calm" ? "Calm" : o.wind === "vrb" ? `VRB ${o.wspd ?? "?"}` : o.wind === "dir" ? `${String(o.wdir).padStart(3, "0")}° ${o.wspd}${o.wgst ? `G${o.wgst}` : ""}` : "—" });
    // three chips, so the wind value ("040° 18G27") fits at 768 and 390; the temperature rides in the subtitle
    stats.push({ label: "Ceiling", value: o.ceilingFt == null ? "None" : fmtMeters(o.ceilingFt * M_PER_FT, 0, units) });
    facts.push({ label: "Flight category", value: FLIGHT_CAT_LABEL[o.cat ?? "none"] });
    facts.push({ label: "Wind", value: windWords(o) });
    facts.push({ label: "Visibility", value: visWords(o.visSm, o.visPlus, units) });
    facts.push({ label: "Ceiling", value: ceilingWords(o.ceilingFt, units) });
    facts.push({ label: "Sky", value: skyWords(o.sky, o.vertVisFt, units) });
    if (o.wx) facts.push({ label: "Weather", value: o.wx });
    facts.push({ label: "Temperature / dew point", value: `${fmtCelsius(o.tempC, 0, units)} / ${fmtCelsius(o.dewC, 0, units)}` });
    facts.push({ label: "Altimeter", value: altimWords(o.altimInHg) });
    if (o.slpHpa != null) facts.push({ label: "Sea-level pressure", value: `${o.slpHpa.toFixed(1)} hPa` });
    facts.push({ label: "Observed", value: `${fmtClockDay(o.t, now)} (${fmtRelative(o.t, now)})${o.type === "SPECI" ? ", special report" : ""}` });
  } else {
    facts.push({ label: "Current report", value: "No current METAR in the cache (the TAF below is the latest forecast)" });
  }
  if (d.taf?.issued) facts.push({ label: "TAF issued", value: `${fmtClockDay(d.taf.issued, now)} (${fmtRelative(d.taf.issued, now)})` });
  const body = [
    o ? `METAR: ${o.raw}` : null,
    d.taf ? `TAF: ${d.taf.raw}` : "No TAF is issued for this station.",
    `NOAA/NWS Aviation Weather Center: the report as issued, decoded field by field; wind direction only as the report states it (calm and variable shown as such). Flight category is AWC's own. Not for flight planning or any safety-of-life use.`,
  ].filter(Boolean).join("\n\n");
  return {
    title: stationTitle(d),
    subtitle: o ? `${o.cat ?? "No category"}${o.tempC != null ? ` · ${fmtCelsius(o.tempC, 0, units)}` : ""} · observed ${fmtRelative(o.t, now)}` : "No current observation",
    body, stats, facts,
    links: [{ label: "AWC METAR/TAF for this station", href: `https://aviationweather.gov/data/metar/?id=${encodeURIComponent(d.id)}&hours=12&taf=1` }],
    sourceTag: "AWC METAR",
    sourceUrl: "https://aviationweather.gov/data/api/",
  };
}

// ── trend ───────────────────────────────────────────────────────────────────
export interface TrendSeries { key: string; label: string; unit: string; color: string; pts: Array<[number, number]> }
/** The card's sparklines, in display units (temperature, visibility, ceiling, wind). */
export function trendSeries(trend: TrendPoint[], units: UnitSystem = getUnits()): TrendSeries[] {
  const imp = units === "imperial";
  const mk = (key: string, label: string, unit: string, color: string, idx: number, conv: (v: number) => number): TrendSeries => ({
    key, label, unit, color, pts: trend.filter((p) => p[idx] != null && Number.isFinite(p[idx] as number)).map((p) => [p[0], conv(p[idx] as number)]),
  });
  return [
    mk("temp", "Temperature", imp ? "°F" : "°C", "#f59e0b", 2, (c) => (imp ? c * 9 / 5 + 32 : c)),
    mk("vis", "Visibility", imp ? "mi" : "km", "#38bdf8", 3, (sm) => (imp ? sm : sm * KM_PER_MI)),
    mk("ceil", "Ceiling", imp ? "ft" : "m", "#a78bfa", 4, (ft) => (imp ? ft : ft * M_PER_FT)),
    mk("wind", "Wind", "kt", "#e2e8f0", 5, (kt) => kt),
  ].filter((s) => s.pts.length > 0);
}

/** The category of each trend point, oldest first (null = not published). */
export function trendCats(trend: TrendPoint[]): Array<{ t: number; cat: FlightCat | null }> {
  return trend.map((p) => ({ t: p[0], cat: p[1] >= 0 && p[1] < 4 ? FLIGHT_CATS[p[1]] : null }));
}

/** SVG polyline points for one series inside a w×h box (min/max scaled; a flat series draws mid-height). */
export function sparkPath(pts: Array<[number, number]>, w: number, h: number, t0: number, t1: number): string {
  if (!pts.length) return "";
  const vs = pts.map((p) => p[1]);
  const lo = Math.min(...vs), hi = Math.max(...vs);
  const span = t1 - t0 || 1;
  return pts.map(([t, v]) => {
    const x = ((t - t0) / span) * w;
    const y = hi === lo ? h / 2 : h - ((v - lo) / (hi - lo)) * (h - 2) - 1;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
}

/** "KORD" / "ORD" — the station ids the detail route accepts. */
export const STATION_ID_RE = /^[A-Z0-9]{3,5}$/;
