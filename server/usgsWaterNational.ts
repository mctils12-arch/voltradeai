/**
 * usgsWaterNational.ts — every USGS real-time streamgage, nationwide.
 *
 * EXTENDS the `rivergauges` layer (server/usgsWater.ts, 14 barge-corridor
 * gauges) to the whole national network. The corridor poller, its archive
 * and the plants-near-rivergauges cross-tie are untouched; the corridor
 * becomes a FILTER over this national set (each national row carries a
 * `corridor` flag from usgsWater.ts's USGS_GAUGES list).
 *
 * SOURCE: USGS Water Data OGC API (api.waterdata.usgs.gov/ogcapi/v0), the
 * modernized replacement for the legacy waterservices.usgs.gov IV service.
 * Per poll, ONE bulk request per parameter — never one per site:
 *   - latest-continuous, parameter_code=00060 (discharge, ft³/s)  ~14k series
 *   - latest-continuous, parameter_code=00065 (gage height, ft)   ~13k series
 * and once a day the site names/types from combined-metadata (~29k series
 * rows, ~17k sites). Keyless; the API is rate-limited per IP through
 * api.data.gov (X-RateLimit-* headers; keyless allowance is far above our
 * 2 requests/hour + 1/day). Live-verified 2026-12-16: 14,270 discharge and
 * 13,358 gage-height series returned in one page each (limit=50000, no
 * `next` link).
 *
 * HONESTY: values are USGS provisional readings as published (they revise);
 * a reading older than STALE_DAYS is dropped from the live map rather than
 * shown as current; every row keeps its own observation time so the card
 * states its age. Flood stage is NOT a USGS quantity — it comes from the
 * NWS National Water Prediction Service, and only where NWS links a forecast
 * point to this USGS site id (usgsId match, never a nearest-point guess).
 *
 * Public domain (USGS, NOAA/NWS). Display-only: nothing here feeds the bot.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir } from "./datacoreArchive";
import { USGS_GAUGES } from "./usgsWater";
import type { Express } from "express";

const OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections";
const NWPS = "https://api.water.noaa.gov/nwps/v1";
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

/** A reading older than this is not shown as live (seasonal/ice-affected or
 *  discontinued series stay in latest-continuous for months — a 2025 value
 *  was seen in the 2026-12-16 probe). */
export const STALE_DAYS = 7;

/** Compact wire row — positional to keep ~17k rows small:
 *  [site, name, lon, lat, flowCfs, flowT, stageFt, stageT, provisional, corridor, siteType]
 *  times are epoch seconds; null where the site does not publish that
 *  parameter (or its reading is stale). */
export type NationalRow = [
  string, string | null, number, number,
  number | null, number | null, number | null, number | null,
  0 | 1, 0 | 1, string | null,
];

export interface LatestReading { v: number; t: number; prov: boolean; lon: number; lat: number }
export interface SiteMeta { name: string | null; st: string | null }

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

/** The slice of an OGC API FeatureCollection this module reads (upstream JSON — every field optional). */
interface OgcFeature { properties?: Record<string, unknown> | null; geometry?: { coordinates?: unknown } | null }
interface OgcCollection { features?: OgcFeature[] }
const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));

const CORRIDOR = new Set(USGS_GAUGES.map((g) => g.site));

/** "USGS-07010000" → "07010000"; other agencies' ids pass through unchanged. */
export function siteNo(id: unknown): string | null {
  if (typeof id !== "string" || !id) return null;
  return id.startsWith("USGS-") ? id.slice(5) : id;
}

/** latest-continuous FeatureCollection → newest reading per site. A site can
 *  carry several series for one parameter (primary + secondary sensors); the
 *  newest observation wins. USGS missing-value sentinels are skipped. Pure. */
export function parseLatestContinuous(json: OgcCollection | null | undefined): Map<string, LatestReading> {
  const out = new Map<string, LatestReading>();
  for (const f of json?.features || []) {
    const p: Record<string, unknown> = f?.properties || {};
    const site = siteNo(p.monitoring_location_id);
    const c = f?.geometry?.coordinates;
    if (!site || !Array.isArray(c)) continue;
    const lon = Number(c[0]), lat = Number(c[1]);
    const v = parseFloat(String(p.value));
    const t = Date.parse(String(p.time));
    if (!Number.isFinite(lon) || !Number.isFinite(lat) || !Number.isFinite(v) || !Number.isFinite(t)) continue;
    if (v <= -999999) continue;
    const prev = out.get(site);
    if (prev && prev.t >= t / 1000) continue;
    out.set(site, { v, t: Math.round(t / 1000), prov: p.approval_status !== "Approved", lon, lat });
  }
  return out;
}

/** combined-metadata FeatureCollection → name + site type per site. Pure. */
export function parseSiteMeta(json: OgcCollection | null | undefined): Map<string, SiteMeta> {
  const out = new Map<string, SiteMeta>();
  for (const f of json?.features || []) {
    const p: Record<string, unknown> = f?.properties || {};
    const site = siteNo(p.monitoring_location_id);
    if (!site || out.has(site)) continue;
    out.set(site, { name: str(p.monitoring_location_name), st: str(p.site_type_code) });
  }
  return out;
}

/** Joins the two parameter maps + metadata into wire rows. Readings older
 *  than STALE_DAYS are nulled; a site left with neither is dropped. Pure. */
export function mergeNational(
  flow: Map<string, LatestReading>, stage: Map<string, LatestReading>,
  meta: Map<string, SiteMeta>, nowMs: number,
): NationalRow[] {
  const floor = nowMs / 1000 - STALE_DAYS * 86400;
  const sites = new Set<string>([...Array.from(flow.keys()), ...Array.from(stage.keys())]);
  const rows: NationalRow[] = [];
  for (const site of Array.from(sites)) {
    const f = flow.get(site);
    const s = stage.get(site);
    const fOk = f && f.t >= floor ? f : null;
    const sOk = s && s.t >= floor ? s : null;
    if (!fOk && !sOk) continue;
    const geo = (fOk || sOk)!;
    const m = meta.get(site);
    rows.push([
      site, m?.name ?? null,
      Math.round(geo.lon * 1e5) / 1e5, Math.round(geo.lat * 1e5) / 1e5,
      fOk ? fOk.v : null, fOk ? fOk.t : null,
      sOk ? sOk.v : null, sOk ? sOk.t : null,
      (fOk?.prov || sOk?.prov) ? 1 : 0,
      CORRIDOR.has(site) ? 1 : 0,
      m?.st ?? null,
    ]);
  }
  rows.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return rows;
}

async function getJson<T>(fetchImpl: FetchFn, url: string, timeoutMs: number): Promise<T> {
  const r = await fetchImpl(url, { headers: UA, signal: AbortSignal.timeout(timeoutMs) });
  if (!r.ok) throw new Error(`${new URL(url).host} -> ${r.status}`);
  return JSON.parse(await r.text());
}

export function latestUrl(param: "00060" | "00065"): string {
  return `${OGC}/latest-continuous/items?f=json&parameter_code=${param}&limit=50000` +
    "&properties=monitoring_location_id,parameter_code,time,value,approval_status";
}

export function metaUrl(): string {
  return `${OGC}/combined-metadata/items?f=json&limit=50000&parameter_code=00060,00065` +
    "&data_type=Continuous%20values&skipGeometry=true" +
    "&properties=monitoring_location_id,monitoring_location_name,site_type_code";
}

// ── national snapshot cache + poll ──────────────────────────────────────────

let snap: { at: number; rows: NationalRow[]; meta_at: number | null; source: "live" | "disk" } | null = null;
let meta: { at: number; map: Map<string, SiteMeta> } | null = null;
let polling = false;

function snapPath(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "usgswater_national", "latest.json.gz");
}

/** Cold-boot first paint (Law V): the last good snapshot from disk. */
export function loadNationalSnapshot(baseDir?: string): typeof snap {
  try {
    const j = JSON.parse(zlib.gunzipSync(fs.readFileSync(snapPath(baseDir))).toString("utf8"));
    if (Array.isArray(j?.rows) && typeof j.at === "number") {
      return { at: j.at, rows: j.rows, meta_at: j.meta_at ?? null, source: "disk" };
    }
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[datacore] usgswater national snapshot read:", errMsg(e));
  }
  return null;
}

function saveSnapshot(s: NonNullable<typeof snap>, baseDir?: string): void {
  try {
    const fp = snapPath(baseDir);
    fs.mkdirSync(path.dirname(fp), { recursive: true });
    fs.writeFileSync(fp, zlib.gzipSync(JSON.stringify({ at: s.at, meta_at: s.meta_at, rows: s.rows })));
  } catch (e) {
    console.error("[datacore] usgswater national snapshot write:", errMsg(e));
  }
}

export function latestNational(): typeof snap {
  return snap;
}

export async function refreshNational(fetchImpl: FetchFn = fetch as any, nowMs?: number, baseDir?: string): Promise<void> {
  const now = nowMs ?? Date.now();
  if (!meta || now - meta.at > 24 * 3600_000) {
    try {
      meta = { at: now, map: parseSiteMeta(await getJson<OgcCollection>(fetchImpl, metaUrl(), 120_000)) };
    } catch (e) {
      // names are cosmetic next to the readings — serve without them, loudly
      console.error("[datacore] usgswater national metadata FAILED (cards show site numbers only):", errMsg(e));
    }
  }
  try {
    const [fj, sj] = await Promise.all([
      getJson<OgcCollection>(fetchImpl, latestUrl("00060"), 90_000),
      getJson<OgcCollection>(fetchImpl, latestUrl("00065"), 90_000),
    ]);
    const rows = mergeNational(parseLatestContinuous(fj), parseLatestContinuous(sj), meta?.map || new Map(), now);
    if (rows.length) {
      snap = { at: now, rows, meta_at: meta?.at ?? null, source: "live" };
      saveSnapshot(snap, baseDir);
    } else {
      console.error("[datacore] usgswater national: upstream returned 0 usable rows — keeping last snapshot");
    }
  } catch (e) {
    console.error("[datacore] usgswater national refresh FAILED — serving last snapshot:", errMsg(e));
    if (!snap) snap = loadNationalSnapshot(baseDir);
  }
}

export function _resetNationalForTests(): void {
  snap = null; meta = null; polling = false;
  seriesCache.clear(); floodCache.clear();
}

/** Hourly: USGS gages report every 15–60 min and transmit hourly. Two bulk
 *  requests per poll + one metadata request per day, for the whole server. */
export function bootUsgsNationalPoll(intervalMs = 60 * 60_000): void {
  if (polling) return;
  polling = true;
  snap = loadNationalSnapshot();
  // let boot-critical work go first; the disk snapshot serves meanwhile
  setTimeout(() => { refreshNational(); }, 20_000).unref?.();
  setInterval(() => { refreshNational(); }, intervalMs).unref?.();
}

// ── per-site card: 72 h trend + NWS flood stage (server-cached) ─────────────

export interface SeriesOut { flow: Array<[number, number]>; stage: Array<[number, number]> }

/** continuous items → hourly-thinned series per parameter (last value in each
 *  UTC hour), oldest first. Pure. */
export function parseSeries(json: OgcCollection | null | undefined): SeriesOut {
  const by: Record<string, Map<number, [number, number]>> = { "00060": new Map(), "00065": new Map() };
  for (const f of json?.features || []) {
    const p: Record<string, unknown> = f?.properties || {};
    const m = by[String(p.parameter_code)];
    if (!m) continue;
    const t = Date.parse(String(p.time)), v = parseFloat(String(p.value));
    if (!Number.isFinite(t) || !Number.isFinite(v) || v <= -999999) continue;
    const hour = Math.floor(t / 3600_000);
    const prev = m.get(hour);
    if (!prev || prev[0] < t / 1000) m.set(hour, [Math.round(t / 1000), v]);
  }
  const sorted = (m: Map<number, [number, number]>) => Array.from(m.values()).sort((a, b) => a[0] - b[0]);
  return { flow: sorted(by["00060"]), stage: sorted(by["00065"]) };
}

export interface FloodInfo {
  lid: string; name: string | null; stage_units: string | null;
  categories: { action: number | null; minor: number | null; moderate: number | null; major: number | null };
  observed: { stage: number | null; unit: string | null; category: string | null; t: string | null } | null;
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) && v > -999 ? v : null);

/** NWPS gauge detail → flood categories, only when it names THIS USGS site. Pure. */
/** The slice of an NWPS /gauges/{lid} body this module reads. */
interface NwpsStage { stage?: unknown }
export interface NwpsGauge {
  lid?: unknown; usgsId?: unknown; name?: unknown;
  flood?: { stageUnits?: unknown; categories?: { action?: NwpsStage; minor?: NwpsStage; moderate?: NwpsStage; major?: NwpsStage } } | null;
  status?: { observed?: { primary?: unknown; primaryUnit?: unknown; floodCategory?: unknown; validTime?: unknown } | null } | null;
}
export function parseNwpsGauge(d: NwpsGauge | null | undefined, site: string): FloodInfo | null {
  if (!d || String(d.usgsId || "") !== site) return null;
  const c = d.flood?.categories || {};
  const cats = {
    action: num(c.action?.stage), minor: num(c.minor?.stage),
    moderate: num(c.moderate?.stage), major: num(c.major?.stage),
  };
  const o = d.status?.observed;
  return {
    lid: String(d.lid), name: str(d.name), stage_units: str(d.flood?.stageUnits),
    categories: cats,
    observed: o ? {
      stage: num(o.primary), unit: str(o.primaryUnit),
      category: str(o.floodCategory), t: str(o.validTime),
    } : null,
  };
}

const SERIES_TTL = 15 * 60_000;
const FLOOD_TTL = 12 * 3600_000;
const CACHE_MAX = 400;
const seriesCache = new Map<string, { at: number; p: Promise<SeriesOut> }>();
const floodCache = new Map<string, { at: number; p: Promise<FloodInfo | null> }>();

function cached<T>(m: Map<string, { at: number; p: Promise<T> }>, key: string, ttl: number, now: number, mk: () => Promise<T>): Promise<T> {
  const hit = m.get(key);
  if (hit && now - hit.at < ttl) return hit.p;
  const p = mk();
  m.set(key, { at: now, p });
  p.catch(() => m.delete(key)); // a failure is not cached
  if (m.size > CACHE_MAX) m.delete(m.keys().next().value as string);
  return p;
}

export function siteSeries(site: string, fetchImpl: FetchFn = fetch as any, nowMs?: number): Promise<SeriesOut> {
  const now = nowMs ?? Date.now();
  return cached(seriesCache, site, SERIES_TTL, now, async () => {
    const start = new Date(now - 72 * 3600_000).toISOString().replace(/\.\d+Z$/, "Z");
    const url = `${OGC}/continuous/items?f=json&monitoring_location_id=USGS-${site}` +
      `&parameter_code=00060,00065&datetime=${start}/..&limit=10000&skipGeometry=true` +
      "&properties=parameter_code,time,value";
    return parseSeries(await getJson<OgcCollection>(fetchImpl, url, 30_000));
  });
}

/** NWS flood stage for a USGS site: candidates from a ~2 km bbox around the
 *  gauge, matched ONLY by NWS's own usgsId field. null = NWS links no
 *  forecast point to this site. */
export function siteFlood(site: string, lat: number, lon: number, fetchImpl: FetchFn = fetch as any, nowMs?: number): Promise<FloodInfo | null> {
  const now = nowMs ?? Date.now();
  return cached(floodCache, site, FLOOD_TTL, now, async () => {
    const d = 0.02;
    const list = await getJson<{ gauges?: Array<{ lid?: unknown }> }>(fetchImpl,
      `${NWPS}/gauges?bbox.xmin=${lon - d}&bbox.ymin=${lat - d}&bbox.xmax=${lon + d}&bbox.ymax=${lat + d}&srid=EPSG_4326`,
      20_000);
    const lids = (list?.gauges || []).map((g) => g?.lid).filter((x): x is string => typeof x === "string").slice(0, 4);
    for (const lid of lids) {
      const info = parseNwpsGauge(await getJson<NwpsGauge>(fetchImpl, `${NWPS}/gauges/${encodeURIComponent(lid)}`, 20_000), site);
      if (info) return info;
    }
    return null;
  });
}

// ── routes (registered from routes.ts with one call) ────────────────────────

export function registerRiverGaugesNational(app: Pick<Express, "get">): void {
  bootUsgsNationalPoll();
  app.get("/api/data/rivergauges/national", (_req, res) => {
    const s = latestNational();
    if (!s) return res.json({ kind: "raw", warming_up: true, count: 0, rows: [] });
    res.set("Cache-Control", "public, max-age=300");
    res.json({
      kind: "raw",
      source: "USGS Water Data OGC API (latest-continuous) — public domain",
      attribution: "Data courtesy U.S. Geological Survey",
      time: s.at, meta_time: s.meta_at, served_from: s.source, stale_days: STALE_DAYS,
      columns: ["site", "name", "lon", "lat", "flow_cfs", "flow_t", "stage_ft", "stage_t", "provisional", "corridor", "site_type"],
      count: s.rows.length,
      note: `latest provisional readings as published; readings older than ${STALE_DAYS} days are not shown as live`,
      rows: s.rows,
    });
  });
  app.get("/api/data/rivergauges/site/:site", async (req, res) => {
    const site = String(req.params.site || "");
    if (!/^\d{8,15}$/.test(site)) return res.status(400).json({ error: "bad site number" });
    const row = latestNational()?.rows.find((r) => r[0] === site);
    const [series, flood] = await Promise.allSettled([
      siteSeries(site),
      row ? siteFlood(site, row[3], row[2]) : Promise.resolve(null),
    ]);
    if (series.status === "rejected") console.error(`[datacore] usgs series ${site}:`, errMsg(series.reason));
    if (flood.status === "rejected") console.error(`[datacore] nwps flood ${site}:`, errMsg(flood.reason));
    res.set("Cache-Control", "public, max-age=600");
    res.json({
      kind: "raw", site,
      series: series.status === "fulfilled" ? series.value : null,
      series_error: series.status === "rejected" ? "USGS series unavailable right now" : null,
      flood: flood.status === "fulfilled" ? flood.value : null,
      flood_error: flood.status === "rejected" ? "NWS flood-stage lookup unavailable right now" : null,
      source: "USGS Water Data OGC API (continuous, 72 h) · NOAA/NWS National Water Prediction Service (flood categories)",
    });
  });
}
