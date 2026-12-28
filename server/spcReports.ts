/**
 * spcReports.ts — SEVERE STORMS / TORNADOES layer (2026-12-16, /data map item
 * 11). RAW overlay: NOAA Storm Prediction Center preliminary local storm
 * reports (tornado, wind, hail) for SPC's "today" and "yesterday" report days,
 * plus SPC's Day 1 categorical convective OUTLOOK (a forecast, labelled as one).
 * Displayed as published; no predictive claim of our own.
 *
 * Sources (US Government work, public domain):
 *   https://www.spc.noaa.gov/climo/reports/today_filtered.csv
 *   https://www.spc.noaa.gov/climo/reports/yesterday_filtered.csv
 *   https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson
 * The CSV is three sections, each with its own header line: tornado
 * (Time,F_Scale,...), wind (Time,Speed,...), hail (Time,Size,...). Times are
 * UTC HHMM within SPC's report day, which runs 1200 UTC to 1159 UTC the next
 * day (the page header: "20261215 1200 UTC - 20261216 1159 UTC"). Wind speed
 * is in mph ("UNK" = damage report, no measured speed); hail size is in
 * hundredths of an inch (175 = 1.75 in). Reports are PRELIMINARY: unverified,
 * may duplicate, and are revised later in Storm Data.
 *
 * NWS tornado / severe-thunderstorm WARNING polygons are already on the map in
 * the `alerts` layer (server/nwsAlerts.ts); that layer is extended client-side
 * (distinct outline per warning class), not duplicated here.
 *
 * One poll per SERVER (never per user/tab): today every 10 min, yesterday and
 * the outlook every 60 min (SPC updates today's reports about every 5-15 min
 * during events; the Day 1 outlook is issued 5 times a day).
 */

export const SPC_TODAY_URL = "https://www.spc.noaa.gov/climo/reports/today_filtered.csv";
export const SPC_YESTERDAY_URL = "https://www.spc.noaa.gov/climo/reports/yesterday_filtered.csv";
export const SPC_OUTLOOK_URL = "https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson";
const UA = "voltradeai-datacore/1.0 (public-data map; contact via site)";
export const SPC_SOURCE_LINE = "NOAA/NWS Storm Prediction Center (public domain)";

export type ReportKind = "tornado" | "wind" | "hail";

export interface StormReport {
  k: ReportKind;
  t: string | null;          // ISO UTC
  hhmm: string;              // as published
  mag: number | null;        // tornado: EF number when rated; wind: mph; hail: inches
  magRaw: string;            // as published ("UNK", "EF1", "70", "175")
  loc: string;
  county: string;
  st: string;
  lat: number;
  lon: number;
  cmt: string;
  office: string | null;     // NWS office id from the trailing "(XXX)"
  day: "today" | "yesterday";
}

/** The SPC report day (YYYY-MM-DD, its 1200 UTC start) that contains `nowMs`. */
export function reportDayOf(nowMs: number): string {
  return new Date(nowMs - 12 * 3_600_000).toISOString().slice(0, 10);
}

function addDays(day: string, n: number): string {
  return new Date(Date.parse(`${day}T00:00:00Z`) + n * 86_400_000).toISOString().slice(0, 10);
}

/** HHMM within report day `day` → ISO UTC (1200-2359 on `day`, 0000-1159 on the next date). */
export function reportTime(day: string, hhmm: string): string | null {
  const m = /^(\d{2})(\d{2})$/.exec(hhmm.trim());
  if (!m || +m[1] > 23 || +m[2] > 59) return null;
  const date = +m[1] >= 12 ? day : addDays(day, 1);
  return `${date}T${m[1]}:${m[2]}:00.000Z`;
}

const HEADER: Readonly<Record<string, ReportKind>> = { F_Scale: "tornado", Speed: "wind", Size: "hail" };

/** Magnitude in the source's own unit (null when "UNK" or not a number). */
export function magnitudeOf(k: ReportKind, raw: string): number | null {
  const v = raw.trim().toUpperCase();
  if (!v || v === "UNK") return null;
  if (k === "tornado") {
    const m = /^E?F?(\d)$/.exec(v);
    return m ? +m[1] : null;
  }
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return null;
  return k === "hail" ? Math.round(n) / 100 : n;
}

/** One SPC report CSV (three sections) → rows. Malformed rows are counted, never guessed. */
export function parseReportsCsv(text: string, day: string, label: "today" | "yesterday"): { rows: StormReport[]; skipped: number } {
  const rows: StormReport[] = [];
  let kind: ReportKind | null = null;
  let skipped = 0;
  for (const line of String(text || "").split(/\r?\n/)) {
    if (!line.trim()) continue;
    const parts = line.split(",");
    if (parts[0] === "Time") { kind = HEADER[parts[1]] ?? null; continue; }
    if (!kind || parts.length < 8) { skipped++; continue; }
    const [hhmm, magRaw, loc, county, st, latS, lonS] = parts;
    const cmt = parts.slice(7).join(",").trim();   // comments may contain commas; always the last field
    const lat = Number(latS), lon = Number(lonS);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) { skipped++; continue; }
    const office = /\(([A-Z]{3})\)\s*$/.exec(cmt)?.[1] ?? null;
    rows.push({
      k: kind, t: reportTime(day, hhmm), hhmm: hhmm.trim(), mag: magnitudeOf(kind, magRaw), magRaw: magRaw.trim(),
      loc: loc.trim(), county: county.trim(), st: st.trim(), lat, lon, cmt, office, day: label,
    });
  }
  return { rows, skipped };
}

/** SPC "significant severe" thresholds (EF2+ tornado, 65 kt / 75 mph+ wind, 2 in+ hail). */
export function isSignificant(r: Pick<StormReport, "k" | "mag">): boolean {
  if (r.mag == null) return false;
  return r.k === "tornado" ? r.mag >= 2 : r.k === "wind" ? r.mag >= 75 : r.mag >= 2;
}

export interface OutlookArea { label: string; label2: string; fill: string; stroke: string; dn: number; geometry: unknown }
export interface Outlook { issued: string | null; valid: string | null; expires: string | null; forecaster: string | null; areas: OutlookArea[] }

/** SPC Day 1 categorical outlook GeoJSON → areas (lowest risk first, so the highest draws on top). */
type Props = Record<string, unknown>;
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export function parseOutlook(json: unknown): Outlook | null {
  const fs = (json as { features?: unknown } | null)?.features;
  const feats = (Array.isArray(fs) ? fs : []) as Array<{ geometry?: unknown; properties?: Props | null } | null>;
  const areas: OutlookArea[] = [];
  let p0: Props | null = null;
  for (const f of feats) {
    const p = f?.properties || {};
    if (!f?.geometry || typeof p.LABEL !== "string") continue;
    p0 = p0 || p;
    areas.push({ label: p.LABEL, label2: String(p.LABEL2 || p.LABEL), fill: String(p.fill || "#888888"), stroke: String(p.stroke || "#888888"), dn: Number(p.DN) || 0, geometry: f.geometry });
  }
  areas.sort((a, b) => a.dn - b.dn);
  if (!p0 && !feats.length) return { issued: null, valid: null, expires: null, forecaster: null, areas: [] };
  // live files carry *_ISO; archived ones only the compact YYYYMMDDHHMM (UTC) fields
  const when = (iso: unknown, compact: unknown): string | null => {
    if (typeof iso === "string" && Number.isFinite(Date.parse(iso))) return new Date(iso).toISOString();
    const m = /^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})$/.exec(String(compact ?? ""));
    return m ? new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5])).toISOString() : null;
  };
  return {
    issued: when(p0?.ISSUE_ISO, p0?.ISSUE),
    valid: when(p0?.VALID_ISO, p0?.VALID),
    expires: when(p0?.EXPIRE_ISO, p0?.EXPIRE),
    forecaster: p0?.FORECASTER ? String(p0.FORECASTER) : null,
    areas,
  };
}

export interface ReportsPayload {
  kind: "raw";
  source: string;
  checked_at: string | null;
  ok: boolean;
  error?: string;
  fixture?: string;
  days: Array<{ label: "today" | "yesterday"; day: string; from: string; to: string; count: number; skipped: number; fetched_at: string | null }>;
  counts: Record<ReportKind, number>;
  reports: StormReport[];
  outlook: Outlook | null;
  outlook_fetched_at: string | null;
}

// ── fetch + cache (one poll per server) ─────────────────────────────────────

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

async function getText(fetchImpl: FetchFn, url: string): Promise<string> {
  const r = await fetchImpl(url, { headers: { "User-Agent": UA }, signal: AbortSignal.timeout(25_000) });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.text();
}

interface DayCache { day: string; rows: StormReport[]; skipped: number; at: number }
let today: DayCache | null = null;
let yesterday: DayCache | null = null;
let outlook: { at: number; o: Outlook | null } | null = null;
let lastCheck: number | null = null;
let lastError: string | null = null;
let polling = false;

const HOUR = 3_600_000;

/** Test seam. */
export function _resetReports(): void { today = null; yesterday = null; outlook = null; lastCheck = null; lastError = null; }

export function buildPayload(): ReportsPayload | null {
  if (!lastCheck) return null;
  const days: ReportsPayload["days"] = [];
  const reports: StormReport[] = [];
  for (const [label, c] of [["today", today], ["yesterday", yesterday]] as const) {
    if (!c) continue;
    days.push({ label, day: c.day, from: `${c.day}T12:00:00.000Z`, to: `${addDays(c.day, 1)}T11:59:00.000Z`, count: c.rows.length, skipped: c.skipped, fetched_at: new Date(c.at).toISOString() });
    reports.push(...c.rows);
  }
  const counts: Record<ReportKind, number> = { tornado: 0, wind: 0, hail: 0 };
  for (const r of reports) counts[r.k]++;
  return {
    kind: "raw", source: SPC_SOURCE_LINE, checked_at: new Date(lastCheck).toISOString(), ok: !lastError, ...(lastError ? { error: lastError } : {}),
    days, counts, reports, outlook: outlook?.o ?? null, outlook_fetched_at: outlook ? new Date(outlook.at).toISOString() : null,
  };
}

export async function refreshReports(fetchImpl: FetchFn = fetch, nowMs: number = Date.now()): Promise<void> {
  const day = reportDayOf(nowMs);
  const errors: string[] = [];
  try {
    const p = parseReportsCsv(await getText(fetchImpl, SPC_TODAY_URL), day, "today");
    today = { day, rows: p.rows, skipped: p.skipped, at: nowMs };
  } catch (e) {
    errors.push(`today: ${errMsg(e)}`);
    if (today && today.day !== day) today = null;   // never show last day's reports as today's
  }
  const yDay = addDays(day, -1);
  if (!yesterday || yesterday.day !== yDay || nowMs - yesterday.at >= HOUR) {
    try {
      const p = parseReportsCsv(await getText(fetchImpl, SPC_YESTERDAY_URL), yDay, "yesterday");
      yesterday = { day: yDay, rows: p.rows, skipped: p.skipped, at: nowMs };
    } catch (e) {
      errors.push(`yesterday: ${errMsg(e)}`);
      if (yesterday && yesterday.day !== yDay) yesterday = null;
    }
  }
  if (!outlook || nowMs - outlook.at >= HOUR) {
    try {
      outlook = { at: nowMs, o: parseOutlook(JSON.parse(await getText(fetchImpl, SPC_OUTLOOK_URL))) };
    } catch (e) {
      errors.push(`outlook: ${errMsg(e)}`);
    }
  }
  lastCheck = nowMs;
  lastError = errors.length ? errors.join("; ") : null;
  // loud on failure (Law V): a silent fall-through is how staleness recurs
  if (lastError) console.error(`[datacore] spc reports refresh: ${lastError}`);
}

/** The fixture payload (tests + harness): a REAL archived SPC day and outlook. */
export function payloadFromFixture(csv: string, day: string, outlookJson: unknown, checkedAt: string, name: string): ReportsPayload {
  const p = parseReportsCsv(csv, day, "today");
  const counts: Record<ReportKind, number> = { tornado: 0, wind: 0, hail: 0 };
  for (const r of p.rows) counts[r.k]++;
  return {
    kind: "raw", source: SPC_SOURCE_LINE, checked_at: checkedAt, ok: true, fixture: name,
    days: [{ label: "today", day, from: `${day}T12:00:00.000Z`, to: `${addDays(day, 1)}T11:59:00.000Z`, count: p.rows.length, skipped: p.skipped, fetched_at: checkedAt }],
    counts, reports: p.rows, outlook: parseOutlook(outlookJson), outlook_fetched_at: checkedAt,
  };
}

export function bootReportsPoll(intervalMs = 10 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshReports();
  setInterval(() => { refreshReports(); }, intervalMs).unref?.();
}

interface JsonRes { setHeader(name: string, value: string): unknown; json(body: unknown): unknown }
export function registerStormReportRoutes(app: { get(path: string, h: (req: unknown, res: JsonRes) => unknown): unknown }): void {
  bootReportsPoll();
  app.get("/api/data/storm-reports", (_req, res) => {
    const p = buildPayload();
    res.setHeader("Cache-Control", "public, max-age=120");
    if (!p) return res.json({ kind: "raw", source: SPC_SOURCE_LINE, warming_up: true, reports: [], days: [], outlook: null });
    res.json(p);
  });
}
