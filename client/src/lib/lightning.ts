// Lightning (2026-12-16) — GOES GLM flashes from server/glmLightning.ts
// (/api/data/lightning). RAW overlay, display-only, no predictive claim.
//
// Draw: one symbol per flash (vt-lightning: a cloud with a bolt — weather
// lightning, not the power-plant bolt), colour and opacity by AGE. The age
// fade is driven by the shared frame loop (render/frameCore.ts, Law I): the
// loop moves a single "now" target and rewrites two paint expressions every
// FADE_EVERY_MS — never on a map event, never per data tick. Coverage: each
// satellite's field-of-view bounds AS THE FILES PUBLISH THEM, drawn as a dashed
// outline: outside them GLM sees nothing, so an empty area there is a gap in
// coverage, not clear sky.
//
// "Drawn at cloud height": GLM measures no altitude. Its positions are
// navigated onto an assumed lightning ellipsoid (14 km above the equator,
// 6 km above the poles); the card states that height as nominal, not measured.
// MapLibre symbol layers carry no z offset, so the symbol sits at its map
// position; the registry's altitudeRef "msl" + the card carry the height.

import { fmtKm2, fmtMeters, getUnits, splitUnit, type UnitSystem } from "./units";
import { fmtDateTime, type ClockOpts } from "./timeDisplay";

export const LIGHTNING_SOURCE_ID = "lightning";
export const LIGHTNING_LAYER_ID = "lightning-sym";
export const LIGHTNING_FOV_SOURCE_ID = "lightning-fov";
export const LIGHTNING_FOV_LAYER_ID = "lightning-fov-line";
export const LIGHTNING_ICON = "vt-lightning";
export const LIGHTNING_POLL_MS = 60_000;
export const LIGHTNING_ATTRIBUTION = "NOAA GOES-R GLM (NOAA Open Data on AWS)";
export const LIGHTNING_SOURCE_URL = "https://registry.opendata.aws/noaa-goes/";
/** Time between paint rewrites for the age fade. The two expressions read each
 *  flash's time, so MapLibre builds every lightning tile again for each rewrite
 *  (up to 12,000 symbols, and all their labels' cross-tile matching). At 4 a
 *  second that was most of a 1 s frame over the US with every layer on
 *  (2026-12-27). A flash loses 0.45 opacity in 280 s: 10 s is a step of 0.016. */
export const FADE_EVERY_MS = 10_000;

// ── Law IV (RENDERING & MOTION LAW): declared cap, VRAM budget, teardown ─────
/** Matches server SERVE_CAP (newest kept; the response and status line state the cut). */
export const maxFeatures = 12_000;
/** MB: 12k symbol quads (4 verts × ~48 B) + collision/paint arrays ≈ 4 MB, one icon. */
export const vramBudget = 6;

export interface LightningMap {
  getSource(id: string): unknown; addSource(id: string, src: unknown): void; removeSource(id: string): void;
  getLayer(id: string): unknown; addLayer(def: unknown, beforeId?: string): void; removeLayer(id: string): void;
  setPaintProperty?(layer: string, prop: string, value: unknown): void;
}
let attached: LightningMap | null = null;
let stopFade: (() => void) | null = null;
/** Teardown on toggle-off: stops the fade loop, removes layers and sources. Idempotent. */
export function dispose(): void {
  stopFade?.(); stopFade = null;
  if (attached) removeLightningLayers(attached);
  attached = null;
}

export type FlashRow = [number, number, number, number | null, number | null, number | null, number];
export interface SatInfo {
  code: number; slot: string; sub_lon: number | null; fov: [number, number, number, number] | null;
  last_file_end: number | null; file_latency_s: number | null; newest_age_s: number | null;
  files_read: number; files_failed: number; last_error: string | null;
}
export interface LightningResponse {
  kind?: string; warming_up?: boolean; poll_ms?: number; window_s?: number;
  last_poll_at?: number | null; poll_error?: string | null; decoder_error?: string | null;
  total?: number; dropped_over_cap?: number; count?: number; count_in_view?: number; capped?: boolean; count_before_cap?: number;
  nominal_altitude?: { equator: number; pole: number; note?: string };
  sats?: SatInfo[]; flashes?: FlashRow[];
}

/** Age bands for colour + legend (seconds). */
export const AGE_BANDS: ReadonlyArray<{ maxS: number; color: string; label: string }> = [
  { maxS: 60, color: "#fffbe6", label: "Flash under 1 min old" },
  { maxS: 300, color: "#ffd23f", label: "Flash 1-5 min old" },
  { maxS: 900, color: "#ff8c42", label: "Flash 5-15 min old" },
];
export const FOV_COLOR = "#8fb3ff";

export const SAT_NAME: Readonly<Record<number, string>> = { 19: "GOES-19 (GOES-East)", 18: "GOES-18 (GOES-West)" };

/** Flashes → GeoJSON points; `t` is epoch SECONDS (float32-safe in style expressions). */
export function lightningFeatures(d: LightningResponse | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const rows = Array.isArray(d?.flashes) ? d!.flashes! : [];
  return {
    type: "FeatureCollection",
    features: rows.map((r, i) => ({ type: "Feature", geometry: { type: "Point", coordinates: [r[2], r[1]] }, properties: { i, t: Math.round(r[0] / 100) / 10 } })),
  };
}

/** Densified rectangle so the outline follows the lat/lon box on the globe too. */
export function fovFeatures(d: LightningResponse | null | undefined): { type: "FeatureCollection"; features: unknown[] } {
  const feats: unknown[] = [];
  for (const s of d?.sats || []) {
    if (!s.fov) continue;
    const [w, so, e, n] = s.fov;
    const pts: number[][] = [];
    const step = 2;
    for (let x = w; x < e; x += step) pts.push([x, so]);
    for (let y = so; y < n; y += step) pts.push([e, y]);
    for (let x = e; x > w; x -= step) pts.push([x, n]);
    for (let y = n; y > so; y -= step) pts.push([w, y]);
    pts.push([w, so]);
    feats.push({ type: "Feature", geometry: { type: "LineString", coordinates: pts }, properties: { sat: s.code } });
  }
  return { type: "FeatureCollection", features: feats };
}

/** Paint expressions for "now" (epoch seconds): colour by age band, opacity fades with age.
 *  (Size is NOT age-driven: icon-size is a layout property, and rewriting it would
 *  re-place every symbol on each fade step.) */
export function agePaint(nowSec: number): { color: unknown[]; opacity: unknown[] } {
  const [b0, b1, b2] = AGE_BANDS;
  return {
    color: ["step", ["get", "t"], b2.color, nowSec - b1.maxS, b1.color, nowSec - b0.maxS, b0.color],
    opacity: ["interpolate", ["linear"], ["get", "t"], nowSec - b2.maxS, 0.15, nowSec - b1.maxS, 0.55, nowSec - 20, 1, nowSec, 1],
  };
}

export function lightningLayerDefs(nowSec: number): Record<string, unknown>[] {
  const p = agePaint(nowSec);
  return [
    {
      id: LIGHTNING_FOV_LAYER_ID, type: "line", source: LIGHTNING_FOV_SOURCE_ID,
      paint: { "line-color": FOV_COLOR, "line-width": 1.2, "line-opacity": 0.7, "line-dasharray": [4, 3] },
    },
    {
      id: LIGHTNING_LAYER_ID, type: "symbol", source: LIGHTNING_SOURCE_ID,
      layout: { "icon-image": LIGHTNING_ICON, "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.34, 6, 0.48, 10, 0.6], "icon-allow-overlap": true, "icon-ignore-placement": true,
        // newest on top, by the minute: MapLibre draws every distinct key separately
        "symbol-sort-key": ["round", ["/", ["get", "t"], 60]] },
      paint: { "icon-color": p.color, "icon-opacity": p.opacity, "icon-halo-color": "#0b1220", "icon-halo-width": 1 },
    },
  ];
}

export function addLightningLayers(map: LightningMap, d: LightningResponse, nowMs: number = Date.now()): void {
  attached = map;
  const pts = lightningFeatures(d), fov = fovFeatures(d);
  const src = map.getSource(LIGHTNING_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  const fsrc = map.getSource(LIGHTNING_FOV_SOURCE_ID) as { setData?: (x: unknown) => void } | undefined;
  if (src?.setData) src.setData(pts); else map.addSource(LIGHTNING_SOURCE_ID, { type: "geojson", data: pts, attribution: LIGHTNING_ATTRIBUTION });
  if (fsrc?.setData) fsrc.setData(fov); else map.addSource(LIGHTNING_FOV_SOURCE_ID, { type: "geojson", data: fov });
  for (const def of lightningLayerDefs(nowMs / 1000)) if (!map.getLayer(String(def.id))) map.addLayer(def);
}

export function removeLightningLayers(map: LightningMap): boolean {
  try {
    for (const id of [LIGHTNING_LAYER_ID, LIGHTNING_FOV_LAYER_ID]) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of [LIGHTNING_SOURCE_ID, LIGHTNING_FOV_SOURCE_ID]) if (map.getSource(id)) map.removeSource(id);
    return true;
  } catch {
    return false;
  }
}

/** Frame-loop callback factory (Law I): at most once every FADE_EVERY_MS, move the
 *  age expressions to the wall-clock now. `register` wraps frameCore().register. */
export function startAgeFade(map: LightningMap, register: (fn: (dt: number, now: number) => void, opts: { label: string }) => () => void, clock: () => number = Date.now): () => void {
  stopFade?.();
  let last = 0;
  const off = register(() => {
    const now = clock();
    if (now - last < FADE_EVERY_MS) return;
    last = now;
    if (!map.getLayer(LIGHTNING_LAYER_ID) || !map.setPaintProperty) return;
    const p = agePaint(now / 1000);
    map.setPaintProperty(LIGHTNING_LAYER_ID, "icon-color", p.color);
    map.setPaintProperty(LIGHTNING_LAYER_ID, "icon-opacity", p.opacity);
  }, { label: "lightning-age-fade" });
  stopFade = off;
  return () => { off(); if (stopFade === off) stopFade = null; };
}

export function nominalCloudKm(lat: number, eq = 14, pole = 6): number {
  const r = (lat * Math.PI) / 180;
  return eq * Math.cos(r) ** 2 + pole * Math.sin(r) ** 2;
}

const QF: Readonly<Record<number, string>> = {
  0: "good",
  1: "degraded: constituent events out of time order",
  3: "degraded: event count over the algorithm's limit",
  5: "degraded: duration over the algorithm's limit",
};

function ageText(ms: number, now: number): string {
  const s = Math.max(0, Math.round((now - ms) / 1000));
  return s < 90 ? `${s} s ago` : `${Math.round(s / 60)} min ago`;
}

export interface LightningCard {
  title: string; subtitle: string; body: string;
  stats: { label: string; value: string }[]; facts: { label: string; value: string }[];
  links: { label: string; href: string }[]; sourceTag: string; sourceUrl: string;
}

export function lightningDetail(i: number, d: LightningResponse | null | undefined, now: number = Date.now(), units: UnitSystem = getUnits(), clock: ClockOpts = {}): LightningCard | null {
  const r = d?.flashes?.[i];
  if (!r) return null;
  const [t, lat, lon, energy, area, qf, sat] = r;
  const eq = d?.nominal_altitude?.equator ?? 14, pole = d?.nominal_altitude?.pole ?? 6;
  const hKm = nominalCloudKm(lat, eq, pole);
  const satInfo = d?.sats?.find((s) => s.code === sat);
  const facts = [
    { label: "Time (first light)", value: `${fmtDateTime(t, { seconds: true, ...clock })} (${ageText(t, now)})` },
    { label: "Seen by", value: SAT_NAME[sat] || `GOES-${sat}` },
    { label: "Position", value: `${lat.toFixed(3)}, ${lon.toFixed(3)} (energy-weighted centre of the flash)` },
    { label: "Nominal cloud height", value: `${fmtMeters(hKm * 1000, 0, units)}: GLM's assumed lightning height here (${fmtMeters(eq * 1000, 0, units)} at the equator to ${fmtMeters(pole * 1000, 0, units)} at the poles); not measured` },
    { label: "Radiant energy", value: energy != null ? `${energy.toLocaleString("en-US")} fJ (optical, at 777.4 nm, seen from orbit)` : "not published" },
    { label: "Area lit", value: area != null ? fmtKm2(area, units) : "not published" },
    { label: "Quality flag", value: qf != null ? (QF[qf] ?? `code ${qf}`) : "not published" },
    { label: "Latency", value: `${satInfo?.file_latency_s != null ? `NOAA published the file ${satInfo.file_latency_s} s after its 20 s window closed` : "NOAA files cover 20 s each"}; we read new files every ${Math.round((d?.poll_ms ?? 60_000) / 1000)} s` },
  ];
  return {
    title: "Lightning flash",
    subtitle: `${SAT_NAME[sat] || `GOES-${sat}`} · ${ageText(t, now)}`,
    body: "Total lightning (in-cloud and cloud-to-ground alike) seen from geostationary orbit by the Geostationary Lightning Mapper. GLM detects about 70-90% of flashes and places them within a few km (more error near the edge of its view). Where GOES-East and GOES-West overlap, one flash can appear twice, once per satellite. Not for safety-of-life use.",
    // stat chips carry the unit in the LABEL (units.splitUnit convention): "AREA MI² / 174"
    stats: [
      { label: "Age", value: ageText(t, now) },
      area != null ? (() => { const a = splitUnit(fmtKm2(area, units)); return { label: `Area ${a.unit ?? ""}`.trim(), value: a.num }; })()
        : { label: "Area", value: "not published" },
      (() => { const h = splitUnit(fmtMeters(hKm * 1000, 0, units)); return { label: `Cloud ht ${h.unit ?? ""}`.trim(), value: h.num }; })(),
    ],
    facts,
    links: [{ label: "NOAA GOES on AWS", href: LIGHTNING_SOURCE_URL }],
    sourceTag: "NOAA GLM",
    sourceUrl: LIGHTNING_SOURCE_URL,
  };
}

/** Panel status line (Law V): count per satellite, newest data age, latency, coverage, caps, failures. */
export function lightningStatusNote(d: LightningResponse | null | undefined): string {
  if (!d) return "no response";
  const per = (d.sats || []).map((s) => {
    const n = (d.flashes || []).filter((f) => f[6] === s.code).length;
    return `${s.slot} ${n.toLocaleString("en-US")}${s.newest_age_s != null ? ` (newest file ${s.newest_age_s} s old)` : ""}${s.last_error ? ` [${s.last_error}]` : ""}`;
  });
  return [
    `last ${Math.round((d.window_s ?? 900) / 60)} min of GLM flashes: ${per.join(", ")}`,
    d.capped ? `showing the newest ${d.count?.toLocaleString("en-US")} of ${d.count_before_cap?.toLocaleString("en-US")} in view` : null,
    d.decoder_error ? `DECODER DOWN: ${d.decoder_error}` : null,
    d.poll_error ? `poll failed: ${d.poll_error}` : null,
    "latency ~20 s per NOAA file + our 1-min read",
    "coverage = the dashed GLM field-of-view boxes, to ~52-54° latitude; outside them is unobserved, not clear",
  ].filter(Boolean).join(" · ");
}
