// One Argo float's track and latest profiles (server/argoFloat.ts): the map track and the card's chart geometry.
// RAW: the float's own readings. No React, no maplibre import.
import { M_PER_FT, type UnitSystem } from "./units";

export interface ArgoFix { c: number; t: string; lat: number; lon: number }
export interface ArgoProfile extends ArgoFix { p: number[]; temp: (number | null)[]; sal: (number | null)[] }
export interface ArgoFloat { wmo: string; track: ArgoFix[]; profiles: ArgoProfile[]; fetched_at: string }

export const ARGO_TRACK_SOURCE = "argo-track";
export const ARGO_TRACK_LAYERS = ["argo-track-line", "argo-track-points", "argo-track-labels"] as const;
const TRACK_COLOR = "#38bdf8";

/** Oldest to newest in one hue, dim to bright, so the order reads without the legend. */
export const PROFILE_RAMP = ["#1e4e79", "#256396", "#2d7ab4", "#3a93d0", "#5fb2ea", "#d6efff"] as const;
export const profileColor = (i: number, n: number): string => PROFILE_RAMP[Math.max(0, PROFILE_RAMP.length - n + i)];

/** Longitudes unwrapped so a float crossing the date line does not draw a line around the world. */
export function unwrap(track: readonly ArgoFix[]): [number, number][] {
  let prev: number | null = null;
  return track.map((f) => {
    let lon = f.lon;
    if (prev != null) lon += Math.round((prev - lon) / 360) * 360;
    prev = lon;
    return [lon, f.lat];
  });
}

export function trackGeoJson(track: readonly ArgoFix[]): { type: "FeatureCollection"; features: unknown[] } {
  const xy = unwrap(track);
  return { type: "FeatureCollection", features: [
    ...(xy.length > 1 ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: xy } }] : []),
    ...track.map((f, i) => ({ type: "Feature", properties: { c: f.c, last: i === track.length - 1 ? 1 : 0, rank: track.length - i }, geometry: { type: "Point", coordinates: xy[i] } })),
  ] };
}

export interface TrackMap {
  getSource(id: string): unknown; addSource(id: string, s: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(l: unknown): void; removeLayer(id: string): void;
}
export function removeArgoTrack(map: TrackMap): void {
  try {
    for (const l of ARGO_TRACK_LAYERS) if (map.getLayer(l)) map.removeLayer(l);
    if (map.getSource(ARGO_TRACK_SOURCE)) map.removeSource(ARGO_TRACK_SOURCE);
  } catch (e) { console.warn("[argo] track teardown after the style went away", e); }
}
export function drawArgoTrack(map: TrackMap, track: readonly ArgoFix[]): void {
  removeArgoTrack(map);
  map.addSource(ARGO_TRACK_SOURCE, { type: "geojson", data: trackGeoJson(track) });
  const pts = ["==", ["geometry-type"], "Point"];
  map.addLayer({ id: ARGO_TRACK_LAYERS[0], type: "line", source: ARGO_TRACK_SOURCE, filter: ["==", ["geometry-type"], "LineString"],
    layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": TRACK_COLOR, "line-width": 2, "line-opacity": 0.85 } });
  map.addLayer({ id: ARGO_TRACK_LAYERS[1], type: "circle", source: ARGO_TRACK_SOURCE, filter: pts,
    paint: { "circle-radius": ["case", ["==", ["get", "last"], 1], 6, 3], "circle-color": ["case", ["==", ["get", "last"], 1], "#ffffff", TRACK_COLOR], "circle-stroke-color": "#0b1220", "circle-stroke-width": 1 } });
  // cycle numbers where they fit, the newest first
  map.addLayer({ id: ARGO_TRACK_LAYERS[2], type: "symbol", source: ARGO_TRACK_SOURCE, filter: pts,
    layout: { "text-field": ["to-string", ["get", "c"]], "text-font": ["Open Sans Semibold"], "text-size": 11, "text-offset": [0.9, 0], "text-anchor": "left", "symbol-sort-key": ["get", "rank"] },
    paint: { "text-color": "#ffffff", "text-halo-color": "#0b1220", "text-halo-width": 1.4 } });
}
/** [west, south, east, north] of the track (its last `n` surfacings), or null for a single fix. */
export function trackBounds(track: readonly ArgoFix[], n = 10_000): [number, number, number, number] | null {
  const xy = unwrap(track).slice(-n);
  if (xy.length < 2) return null;
  const x = xy.map((q) => q[0]), y = xy.map((q) => q[1]);
  return [Math.min(...x), Math.min(...y), Math.max(...x), Math.max(...y)];
}

function kmBetween(a: ArgoFix, b: ArgoFix): number {
  const r = Math.PI / 180, h = Math.sin(((b.lat - a.lat) * r) / 2) ** 2 + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.sin(((b.lon - a.lon) * r) / 2) ** 2;
  return 12742 * Math.asin(Math.min(1, Math.sqrt(h)));
}
/** Straight-line distance surfacing to surfacing; the real path under water is not known. */
export const trackKm = (track: readonly ArgoFix[]): number => track.slice(1).reduce((s, f, i) => s + kmBetween(track[i], f), 0);

export interface Axis { min: number; max: number; ticks: number[] }
export function niceAxis(lo: number, hi: number, want = 4): Axis {
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const raw = (hi - lo) / want, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? 10 * mag;
  const min = Math.floor(lo / step) * step, max = Math.ceil(hi / step) * step, ticks: number[] = [];
  for (let v = min; v <= max + step / 1e6; v += step) ticks.push(Number(v.toFixed(6)));
  return { min, max, ticks };
}

export type Quantity = "temp" | "sal";
export const toShown = (q: Quantity, v: number, units: UnitSystem): number => (q === "temp" && units === "imperial" ? v * 1.8 + 32 : v);
/** Pressure in decibars is depth in metres to within about 1% in the top 2,000 m. */
export const depthShown = (dbar: number, units: UnitSystem): number => (units === "imperial" ? dbar / M_PER_FT : dbar);

export interface ProfileChart { x: Axis; y: Axis; lines: { c: number; t: string; color: string; d: string }[] }
/** Value across, depth down, one line a dive. null when no dive has the quantity. */
export function profileChart(profiles: readonly ArgoProfile[], q: Quantity, w: number, h: number, units: UnitSystem): ProfileChart | null {
  const have = profiles.filter((p) => p[q].some((v) => v != null));
  const vals = have.flatMap((p) => p[q].filter((v): v is number => v != null).map((v) => toShown(q, v, units)));
  if (!vals.length) return null;
  const deep = Math.max(...have.flatMap((p) => p.p.map((d) => depthShown(d, units))));
  const x = niceAxis(Math.min(...vals), Math.max(...vals)), y = { ...niceAxis(0, deep), min: 0 };
  const px = (v: number) => ((v - x.min) / (x.max - x.min)) * w, py = (v: number) => (v / y.max) * h;
  return { x, y, lines: have.map((p, i) => {
    let pen = "M";
    const d = p.p.map((dep, k) => { const v = p[q][k]; if (v == null) return ""; const s = `${pen}${px(toShown(q, v, units)).toFixed(1)} ${py(depthShown(dep, units)).toFixed(1)}`; pen = "L"; return s; }).join("");
    return { c: p.c, t: p.t, color: profileColor(i, have.length), d };
  }) };
}

export interface LatestReading { t: string; c: number; rows: Array<{ depthDbar: number; temp: number | null; sal: number | null }> }
/** What the float measured on its newest dive: its reading nearest the surface, then the ones nearest 100, 300, 1,000
 *  and 2,000 m. A depth it did not sample is left out, never filled in. */
export function latestReading(profiles: readonly ArgoProfile[]): LatestReading | null {
  for (let n = profiles.length - 1; n >= 0; n--) {
    const f = profiles[n], got = f.p.map((d, i) => ({ depthDbar: d, temp: f.temp[i], sal: f.sal[i] })).filter((r) => r.temp != null || r.sal != null);
    if (!got.length) continue;
    // a level can hold one of the two only: prefer one with both
    const near = (want: number, within: number) => got.filter((r) => Math.abs(r.depthDbar - want) <= within)
      .sort((a, b) => (Number(b.temp != null && b.sal != null) - Number(a.temp != null && a.sal != null)) || Math.abs(a.depthDbar - want) - Math.abs(b.depthDbar - want))[0];
    const rows = [near(0, 20), near(100, 15), near(300, 30), near(1000, 75), near(2000, 100)].filter((r, i, a) => r && a.indexOf(r) === i);
    if (rows.length) return { t: f.t, c: f.c, rows };
  }
  return null;
}
