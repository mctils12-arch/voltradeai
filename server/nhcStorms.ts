/**
 * nhcStorms.ts — HURRICANES / TROPICAL STORMS layer (2026-12-16, /data map
 * item 8). RAW overlay: the National Hurricane Center's (and the Central
 * Pacific Hurricane Center's) own advisory products displayed as published —
 * forecast cone, forecast track and points, past track and positions, and the
 * current wind field (34/50/64-kt radii BY QUADRANT, the polygons NHC
 * publishes; never smoothed into circles). No predictive claim of our own.
 *
 * Sources (US Government work, public domain):
 *   - https://www.nhc.noaa.gov/CurrentStorms.json — which storms are active,
 *     their bin (AT1..AT5, EP1..EP5, CP1..CP5), classification, intensity,
 *     pressure and advisory links. Atlantic + East Pacific (NHC) + Central
 *     Pacific (CPHC).
 *   - NWS/NHC ArcGIS tropical service (mapservices.weather.noaa.gov) — the
 *     same GIS shapefile products re-served as layers per bin; queried as
 *     GeoJSON ONLY for bins that are active (zero GIS calls off-season).
 * JTWC (West Pacific / Indian Ocean) is NOT included: its warning graphics are
 * DoD products without a clean public GIS feed of the same kind — filed, not
 * scraped.
 *
 * One poll per SERVER (never per user/tab), every 15 min: NHC issues
 * advisories every 6 h (intermediate every 3 h); CurrentStorms.json refreshes
 * within minutes of an advisory. Empty is a first-class state: the payload
 * says "no active tropical cyclones" with the time we checked.
 *
 * Tests: server/nhcStorms.test.ts runs the parser on a REAL archived advisory
 * (Hurricane Milton, AL142024 advisory 18 — server/__fixtures__/
 * nhc_al142024_adv018.json, built by scripts/nhc_fixture_build.py).
 */

export const CURRENT_STORMS_URL = "https://www.nhc.noaa.gov/CurrentStorms.json";
export const NHC_ARCGIS = "https://mapservices.weather.noaa.gov/tropical/rest/services/tropical/NHC_tropical_weather/MapServer";
const UA = "voltradeai-datacore/1.0 (public-data map; contact via site)";

/** The per-bin ArcGIS sub-layers this layer draws, by their published name suffix. */
export const GIS_PARTS = {
  forecastPoints: "Forecast Points",
  forecastTrack: "Forecast Track",
  forecastCone: "Forecast Cone",
  pastPoints: "Past Points",
  pastTrack: "Past Track",
  windField: "Advisory Wind Field",
} as const;
export type GisPart = keyof typeof GIS_PARTS;

type Props = Record<string, unknown>;
type Geom = { type: string; coordinates: unknown };
export interface Feat { type?: string; geometry?: Geom | null; properties?: Props | null }
type FC = { type: "FeatureCollection"; features: Feat[] };

/** One CurrentStorms.json activeStorms entry (only the fields this layer reads). */
export interface StormMeta {
  id?: string; binNumber?: string; name?: string; classification?: string; intensity?: string | number; pressure?: string | number;
  latitudeNumeric?: number; longitudeNumeric?: number; lastUpdate?: string;
  publicAdvisory?: { advNum?: string; issuance?: string; url?: string } | null;
  forecastGraphics?: { url?: string } | null;
}

const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** NHC storm-type codes (stormtype / classification) → words. Unknown codes are shown as published. */
export const CLASS_LABEL: Readonly<Record<string, string>> = {
  HU: "Hurricane", MH: "Major hurricane", TS: "Tropical storm", TD: "Tropical depression",
  STS: "Subtropical storm", SS: "Subtropical storm", STD: "Subtropical depression", SD: "Subtropical depression",
  PTC: "Potential tropical cyclone", PT: "Post-tropical cyclone", EX: "Extratropical cyclone",
  LO: "Low", DB: "Disturbance", WV: "Tropical wave", TY: "Typhoon",
};

/** The symbol kind a classification draws with (SYMBOLS NOT DOTS). */
export type StormGlyph = "hurricane" | "storm" | "depression" | "other";
export function glyphOf(code: unknown): StormGlyph {
  const c = String(code || "").toUpperCase();
  if (c === "HU" || c === "MH" || c === "TY") return "hurricane";
  if (c === "TS" || c === "STS" || c === "SS") return "storm";
  if (c === "TD" || c === "STD" || c === "SD") return "depression";
  return "other";
}

/** Saffir-Simpson category from 1-min sustained wind in knots (NHC's published scale); 0 = below hurricane force. */
export function saffirSimpson(kt: number | null | undefined): number | null {
  if (kt == null || !Number.isFinite(kt)) return null;
  if (kt >= 137) return 5;
  if (kt >= 113) return 4;
  if (kt >= 96) return 3;
  if (kt >= 83) return 2;
  if (kt >= 64) return 1;
  return 0;
}

const TZ_OFFSET_H: Readonly<Record<string, number>> = {
  UTC: 0, GMT: 0, Z: 0, AST: -4, EDT: -4, EST: -5, CDT: -5, CST: -6, MDT: -6, MST: -7,
  PDT: -7, PST: -8, AKDT: -8, AKST: -9, HDT: -9, HST: -10, CHST: 10, SST: -11,
};
const MON: Readonly<Record<string, number>> = { JAN: 0, FEB: 1, MAR: 2, APR: 3, MAY: 4, JUN: 5, JUL: 6, AUG: 7, SEP: 8, OCT: 9, NOV: 10, DEC: 11 };

/** "1100 AM EDT Wed Oct 09 2024" (NHC advdate) → ISO UTC, or null when the zone or shape is unknown. */
export function parseAdvDate(s: string | null | undefined): string | null {
  const m = /^\s*(\d{1,2})(\d{2})\s+(AM|PM)\s+([A-Za-z]+)\s+\w+\s+([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})\s*$/.exec(String(s || ""));
  if (!m) return null;
  const off = TZ_OFFSET_H[m[4].toUpperCase()];
  const mon = MON[m[5].toUpperCase()];
  if (off == null || mon == null) return null;
  let h = Number(m[1]) % 12;
  if (m[3] === "PM") h += 12;
  const ms = Date.UTC(Number(m[7]), mon, Number(m[6]), h, Number(m[2])) - off * 3_600_000;
  return new Date(ms).toISOString();
}

/** "2024100912" (YYYYMMDDHH, UTC) → ISO. */
export function parseDtg(s: unknown): string | null {
  const m = /^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})?$/.exec(String(s ?? ""));
  if (!m) return null;
  return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], m[5] ? +m[5] : 0)).toISOString();
}

const num = (v: unknown): number | null => {
  if (v == null || v === "") return null;
  const n = Number(v);
  // NHC writes 9999 for "not forecast" (e.g. motion beyond tau 0, pressure beyond tau 0)
  return Number.isFinite(n) && n !== 9999 && n !== -9999 ? n : null;
};

/** Decimate every ring/line to at most `max` vertices (display only; the endpoints kept). */
export function decimate(coords: number[][], max: number): number[][] {
  if (coords.length <= max) return coords;
  const step = Math.ceil(coords.length / max);
  const out: number[][] = [];
  for (let i = 0; i < coords.length; i += step) out.push(coords[i]);
  const last = coords[coords.length - 1];
  const tail = out[out.length - 1];
  if (tail[0] !== last[0] || tail[1] !== last[1]) out.push(last);
  return out;
}
function decimateGeometry(g: Geom | null | undefined, max: number): Geom | null {
  if (!g || !g.type || !Array.isArray(g.coordinates)) return null;
  const ring = (r: number[][]) => decimate(r, max);
  switch (g.type) {
    case "Point": return g;
    case "LineString": return { type: g.type, coordinates: ring(g.coordinates as number[][]) };
    case "MultiLineString":
    case "Polygon": return { type: g.type, coordinates: (g.coordinates as number[][][]).map(ring) };
    case "MultiPolygon": return { type: g.type, coordinates: (g.coordinates as number[][][][]).map((p) => p.map(ring)) };
    default: return null;
  }
}

export interface StormSummary {
  id: string;               // e.g. "al142024"
  bin: string | null;       // AT1..CP5
  name: string;             // "Milton"
  classification: string | null;   // NHC code (HU, MH, TS, ...)
  classLabel: string;
  glyph: StormGlyph;
  category: number | null;  // Saffir-Simpson (0 = below hurricane force)
  maxWindKt: number | null;
  gustKt: number | null;
  pressureMb: number | null;
  movementDirDeg: number | null;
  movementSpeedKt: number | null;
  lat: number | null;
  lon: number | null;
  advisoryNum: string | null;
  advisoryText: string | null;  // as published ("1100 AM EDT Wed Oct 09 2024")
  advisoryIso: string | null;   // the same instant in UTC
  advisoryUrl: string | null;
  graphicsUrl: string | null;
  basin: string | null;
  /** 34/50/64-kt wind radii by quadrant (nautical miles), as published */
  windRadiiNm: Array<{ kt: number; ne: number | null; se: number | null; sw: number | null; nw: number | null }>;
}

export interface StormsPayload {
  kind: "raw";
  source: string;
  checked_at: string | null;    // when we last asked NHC (ISO)
  ok: boolean;                  // false: the last poll failed (cache is the previous good one)
  error?: string;
  fixture?: string;             // set only for the archived-advisory fixture (tests / harness)
  storms: StormSummary[];
  /** every drawable feature, one collection: properties.part = cone|track|past|point|wind, properties.storm = id */
  features: FC;
}

const MAX_RING = 360;

/**
 * One storm's GIS parts (ArcGIS GeoJSON, lower-case NHC field names) + its
 * CurrentStorms.json entry (may be null — the fixture has none) → summary +
 * display features. Pure.
 */
export function parseStorm(parts: Partial<Record<GisPart, FC>>, meta: StormMeta | null, binHint?: string | null): { storm: StormSummary; features: Feat[] } | null {
  const pts = (parts.forecastPoints?.features || []).filter((f) => f?.geometry?.type === "Point");
  const tau0 = pts.find((f) => num(f.properties?.tau) === 0) || null;
  const p0: Props = tau0?.properties || {};
  const idRaw = String(meta?.id || parts.windField?.features?.[0]?.properties?.stormid || "").toLowerCase();
  const nameRaw = String(meta?.name || p0.stormname || "").replace(/^(Hurricane|Major Hurricane|Tropical Storm|Tropical Depression|Subtropical Storm|Subtropical Depression|Potential Tropical Cyclone|Post-Tropical Cyclone|Remnants of)\s+/i, "").trim();
  if (!idRaw && !nameRaw) return null;
  const id = idRaw || nameRaw.toLowerCase();
  const code = String(meta?.classification || p0.stormtype || "").toUpperCase() || null;
  const maxWind = num(meta?.intensity) ?? num(p0.maxwind);
  const winds = (parts.windField?.features || [])
    .map((f) => f?.properties || {})
    .filter((p) => num(p.radii) != null)
    .map((p) => ({ kt: num(p.radii)!, ne: num(p.ne), se: num(p.se), sw: num(p.sw), nw: num(p.nw) }))
    .sort((a, b) => a.kt - b.kt);
  const coords = tau0?.geometry?.coordinates as number[] | undefined;
  const advText = p0.advdate ? String(p0.advdate) : null;
  const storm: StormSummary = {
    id,
    bin: meta?.binNumber || binHint || null,
    name: nameRaw || id.toUpperCase(),
    classification: code,
    classLabel: code ? (CLASS_LABEL[code] || `NHC class ${code}`) : "Classification not published",
    glyph: glyphOf(code),
    category: num(p0.ssnum) ?? saffirSimpson(maxWind),
    maxWindKt: maxWind,
    gustKt: num(p0.gust),
    pressureMb: num(meta?.pressure) ?? num(p0.mslp),
    movementDirDeg: num(p0.tcdir),
    movementSpeedKt: num(p0.tcspd),
    lat: num(meta?.latitudeNumeric) ?? (Array.isArray(coords) ? coords[1] : null),
    lon: num(meta?.longitudeNumeric) ?? (Array.isArray(coords) ? coords[0] : null),
    advisoryNum: meta?.publicAdvisory?.advNum ? String(meta.publicAdvisory.advNum) : (p0.advisnum != null ? String(p0.advisnum) : null),
    advisoryText: advText,
    advisoryIso: meta?.publicAdvisory?.issuance || meta?.lastUpdate || parseAdvDate(advText),
    advisoryUrl: meta?.publicAdvisory?.url || null,
    graphicsUrl: meta?.forecastGraphics?.url || null,
    basin: (p0.basin ? String(p0.basin) : id.slice(0, 2)).toUpperCase() || null,
    windRadiiNm: winds,
  };
  const out: Feat[] = [];
  const push = (part: string, f: Feat, props: Props) => {
    const g = decimateGeometry(f?.geometry, MAX_RING);
    if (!g) return;
    out.push({ type: "Feature", geometry: g, properties: { part, storm: id, ...props } });
  };
  // draw order within the one source is decided by style layers; collect by part
  for (const f of parts.forecastCone?.features || []) push("cone", f, {});
  for (const f of parts.windField?.features || []) {
    const kt = num(f?.properties?.radii);
    if (kt != null) push("wind", f, { kt });
  }
  for (const f of parts.pastTrack?.features || []) push("past", f, {});
  for (const f of parts.forecastTrack?.features || []) push("track", f, {});
  for (const f of parts.pastPoints?.features || []) {
    const p = f?.properties || {};
    const kt = num(p.intensity);
    const t = parseDtg(p.dtg);
    push("point", f, { tau: null, when: "past", glyph: glyphOf(p.stormtype), cat: saffirSimpson(kt), kt, mb: num(p.mslp), t, cls: p.stormtype ?? null });
  }
  for (const f of pts) {
    const p = f.properties || {};
    const tau = num(p.tau);
    const kt = num(p.maxwind);
    push("point", f, {
      tau, when: tau === 0 ? "current" : "forecast", glyph: glyphOf(p.stormtype), cat: num(p.ssnum) ?? saffirSimpson(kt), kt,
      gust: num(p.gust), mb: num(p.mslp), label: p.datelbl ?? null, valid: p.fldatelbl ?? null, cls: p.stormtype ?? null,
    });
  }
  return { storm, features: out };
}

// ── live fetch ──────────────────────────────────────────────────────────────

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

/** "AT1 Forecast Cone" → its layer id, from the service's own layer list (never hard-coded ids). */
export function indexServiceLayers(svc: unknown): Map<string, number> {
  const idx = new Map<string, number>();
  const layers = (svc as { layers?: Array<{ id?: unknown; name?: unknown }> } | null)?.layers;
  for (const l of Array.isArray(layers) ? layers : []) {
    if (typeof l?.name === "string" && typeof l.id === "number" && Number.isInteger(l.id)) idx.set(l.name.trim(), l.id);
  }
  return idx;
}

let layerIndex: Map<string, number> | null = null;

async function getJson(fetchImpl: FetchFn, url: string): Promise<unknown> {
  const r = await fetchImpl(url, { headers: { "User-Agent": UA, Accept: "application/json" }, signal: AbortSignal.timeout(25_000) });
  if (!r.ok) throw new Error(`${url.split("?")[0]} -> ${r.status}`);
  return r.json();
}

export async function fetchStorms(fetchImpl: FetchFn = fetch): Promise<StormsPayload> {
  const checked = new Date().toISOString();
  const cur = (await getJson(fetchImpl, CURRENT_STORMS_URL)) as { activeStorms?: unknown } | null;
  const active: StormMeta[] = Array.isArray(cur?.activeStorms) ? (cur.activeStorms as StormMeta[]) : [];
  const storms: StormSummary[] = [];
  const features: Feat[] = [];
  if (active.length) {
    if (!layerIndex) layerIndex = indexServiceLayers(await getJson(fetchImpl, `${NHC_ARCGIS}?f=json`));
    for (const s of active) {
      const bin = String(s?.binNumber || "");
      const parts: Partial<Record<GisPart, FC>> = {};
      for (const [part, suffix] of Object.entries(GIS_PARTS) as Array<[GisPart, string]>) {
        const lid = layerIndex.get(`${bin} ${suffix}`);
        if (lid == null) continue;
        try {
          parts[part] = (await getJson(fetchImpl, `${NHC_ARCGIS}/${lid}/query?where=1%3D1&outFields=*&outSR=4326&f=geojson`)) as FC;
        } catch (e) {
          // one missing product must not hide the storm; say so loudly (Law V)
          console.error(`[datacore] nhc ${bin} ${suffix}: ${errMsg(e)}`);
        }
      }
      const parsed = parseStorm(parts, s, bin);
      if (parsed) { storms.push(parsed.storm); features.push(...parsed.features); }
    }
  }
  return { kind: "raw", source: NHC_SOURCE_LINE, checked_at: checked, ok: true, storms, features: { type: "FeatureCollection", features } };
}

export const NHC_SOURCE_LINE = "NOAA National Hurricane Center / Central Pacific Hurricane Center (public domain)";

/** The archived-advisory fixture (tests + harness) → the same payload shape as a live poll. */
export function payloadFromFixture(fx: { fixture?: string; bin?: string; layers?: Partial<Record<GisPart, FC>> } | null, checkedAt: string): StormsPayload {
  const parsed = parseStorm(fx?.layers || {}, null, fx?.bin || null);
  return {
    kind: "raw", source: NHC_SOURCE_LINE, checked_at: checkedAt, ok: true, fixture: String(fx?.fixture || "fixture"),
    storms: parsed ? [parsed.storm] : [],
    features: { type: "FeatureCollection", features: parsed ? parsed.features : [] },
  };
}

// ── cache + poll (one upstream poll per server) ─────────────────────────────

let cache: StormsPayload | null = null;
let polling = false;

export function latestStorms(): StormsPayload | null {
  return cache;
}

/** Test seam. */
export function _setStormsCache(p: StormsPayload | null): void {
  cache = p;
  layerIndex = null;
}

export async function refreshStorms(fetchImpl: FetchFn = fetch): Promise<void> {
  try {
    cache = await fetchStorms(fetchImpl);
  } catch (e) {
    const msg = errMsg(e);
    console.error(`[datacore] nhc storms refresh FAILED (serving last good, if any): ${msg}`);
    cache = cache
      ? { ...cache, ok: false, error: msg }
      : { kind: "raw", source: NHC_SOURCE_LINE, checked_at: null, ok: false, error: msg, storms: [], features: { type: "FeatureCollection", features: [] } };
  }
}

/** 15-min poll, eager at boot (pollers fire once at startup, never wait). */
export function bootStormsPoll(intervalMs = 15 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshStorms();
  setInterval(() => { refreshStorms(); }, intervalMs).unref?.();
}

/** Express handler body for GET /api/data/hurricanes. */
interface JsonRes { setHeader(name: string, value: string): unknown; json(body: unknown): unknown }
export function registerHurricaneRoutes(app: { get(path: string, h: (req: unknown, res: JsonRes) => unknown): unknown }): void {
  bootStormsPoll();
  app.get("/api/data/hurricanes", (_req, res) => {
    const hit = latestStorms();
    res.setHeader("Cache-Control", "public, max-age=300");
    if (!hit) return res.json({ kind: "raw", source: NHC_SOURCE_LINE, warming_up: true, storms: [], features: { type: "FeatureCollection", features: [] } });
    res.json(hit);
  });
}
