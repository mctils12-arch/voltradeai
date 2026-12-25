/**
 * One Argo float's whole track and its latest profiles, for the ocean-sensors card (RAW, as the float sent them).
 *
 * SOURCE: Argovis (University of Colorado Boulder), a copy of the International Argo Program's data, first; Ifremer
 * ERDDAP, dataset ArgoFloats, when Argovis fails. Both keyless; the data are CC BY 4.0 (SEANOE DOI 10.17882/42182).
 *   https://argovis-api.colorado.edu/argo                      optional ARGOVIS_API_KEY raises its rate limit
 *   https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json
 * Two, because ERDDAP unloaded the whole dataset for a while on 2026-12-25 and answered every float 404: that answer
 * is a failure of the source ("unknown datasetID"), never "this float has no data".
 * Two requests a float: every surfacing (one row a cycle), then the levels of its last PROFILES cycles. Only levels
 * whose pressure and temperature the data centre flags good or probably good (QC 1 or 2) are asked for, and a salinity
 * is kept only on its own good flag (a failing cell reads 12 PSU in the open Pacific: float 4903000, 2026-12-25). Argovis gives a value's corrected version
 * where the program has published one; otherwise it is the real-time value.
 *
 * Asked only when a card opens. Held 6 h (a float surfaces about every 10 days), at most CACHE_MAX floats, MAX_ASKS
 * upstream at once; a failed refresh serves the last good answer.
 */
import type { Express } from "express";

export const ARGO_ERDDAP = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.json";
export const ARGOVIS = "https://argovis-api.colorado.edu/argo";
export const PROFILES = 6;
export const MAX_LEVELS = 160;
const TTL_MS = 6 * 3600_000;
const CACHE_MAX = 150;
const MAX_ASKS = 3;

export interface ArgoFix { c: number; t: string; lat: number; lon: number }
export interface ArgoProfile extends ArgoFix { p: number[]; temp: (number | null)[]; sal: (number | null)[] }
export interface ArgoFloat { wmo: string; track: ArgoFix[]; profiles: ArgoProfile[]; fetched_at: string; via: string }

interface Table { table?: { columnNames?: string[]; rows?: unknown[][] } }

function records(json: unknown): Array<Record<string, unknown>> {
  const t = (json as Table | null)?.table;
  if (!Array.isArray(t?.rows) || !Array.isArray(t?.columnNames)) return [];
  const names = t.columnNames;
  return t.rows.map((r) => Object.fromEntries(names.map((n, i) => [n, r[i]])));
}
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Argovis rows -> the same column table ERDDAP answers, so one parser reads both. */
export function argovisTable(json: unknown): Table {
  const rows: unknown[][] = [];
  for (const r of Array.isArray(json) ? json : []) {
    // compression=minimal: [id, lon, lat, time, ...]; full: an object with `data`, one array a variable
    const o = Array.isArray(r) ? null : (r as Record<string, unknown>);
    const m = /_(\d+)(D?)$/.exec(String(o ? o._id : (r as unknown[])[0]));
    if (!m) continue;
    const xy = o ? (o.geolocation as { coordinates?: unknown[] } | undefined)?.coordinates : [(r as unknown[])[1], (r as unknown[])[2]];
    const head = [Number(m[1]), m[2] ? "D" : "A", o ? o.timestamp : (r as unknown[])[3], xy?.[1], xy?.[0]];
    if (!o) { rows.push(head); continue; }
    const names = (o.data_info as unknown[][] | undefined)?.[0] ?? [], data = (o.data as unknown[][] | undefined) ?? [];
    const col = (n: string): unknown[] => data[names.indexOf(n)] ?? [];
    const [p, T, S, pq, tq, sq] = ["pressure", "temperature", "salinity", "pressure_argoqc", "temperature_argoqc", "salinity_argoqc"].map(col);
    const good = (q: unknown) => q === 1 || q === 2;
    p.forEach((v, i) => { if (good(pq[i]) && good(tq[i])) rows.push([...head, v, T[i], S[i], sq[i]]); });
  }
  return { table: { columnNames: ["cycle_number", "direction", "time", "latitude", "longitude", "pres", "temp", "psal", "psal_qc"], rows } };
}

/** One fix a cycle, oldest first; where a cycle reported both ways, the ascent (the end of the dive). */
export function parseTrack(json: unknown): ArgoFix[] {
  const by = new Map<number, ArgoFix & { up: boolean }>();
  for (const r of records(json)) {
    const c = num(r.cycle_number), lat = num(r.latitude), lon = num(r.longitude), t = String(r.time ?? "");
    if (c == null || lat == null || lon == null || Math.abs(lat) > 90 || Math.abs(lon) > 180 || !Number.isFinite(Date.parse(t))) continue;
    const up = r.direction !== "D";
    if (!by.has(c) || up) by.set(c, { c, t, lat, lon, up });
  }
  return Array.from(by.values()).sort((a, b) => a.c - b.c).map(({ up: _up, ...f }) => f);
}

/** Levels grouped by cycle, shallow to deep, thinned evenly to MAX_LEVELS with both ends kept. */
export function parseProfiles(json: unknown): ArgoProfile[] {
  const by = new Map<number, { fix: ArgoFix; rows: Array<[number, number | null, number | null]>; up: boolean }>();
  for (const r of records(json)) {
    const c = num(r.cycle_number), p = num(r.pres), lat = num(r.latitude), lon = num(r.longitude);
    if (c == null || p == null || p < 0 || lat == null || lon == null) continue;
    const T = num(r.temp), S = /^[12]$/.test(String(r.psal_qc)) ? num(r.psal) : null, up = r.direction !== "D";
    if (T == null && S == null) continue;
    let g = by.get(c);
    if (!g || (up && !g.up)) by.set(c, (g = { fix: { c, t: String(r.time ?? ""), lat, lon }, rows: [], up }));
    if (g.up === up) g.rows.push([p, T, S]);
  }
  return Array.from(by.values()).sort((a, b) => a.fix.c - b.fix.c).map(({ fix, rows }) => {
    rows.sort((a, b) => a[0] - b[0]);
    const n = Math.min(MAX_LEVELS, rows.length);
    const kept = n === rows.length ? rows : Array.from({ length: n }, (_, i) => rows[Math.round((i * (rows.length - 1)) / (n - 1))]);
    return { ...fix, p: kept.map((x) => x[0]), temp: kept.map((x) => x[1]), sal: kept.map((x) => x[2]) };
  });
}

export const argovisTrackUrl = (wmo: string): string => `${ARGOVIS}?platform=${wmo}&compression=minimal`;
export const argovisProfilesUrl = (wmo: string, since: string): string =>
  `${ARGOVIS}?platform=${wmo}&startDate=${encodeURIComponent(since)}&data=temperature,salinity,temperature_argoqc,salinity_argoqc,pressure_argoqc`;
export const trackUrl = (wmo: string): string =>
  `${ARGO_ERDDAP}?${encodeURIComponent("cycle_number,direction,time,latitude,longitude")}&${encodeURIComponent(`platform_number="${wmo}"`)}&distinct()`;
export const profilesUrl = (wmo: string, from: number): string =>
  `${ARGO_ERDDAP}?${encodeURIComponent("cycle_number,direction,time,latitude,longitude,pres,temp,psal,psal_qc")}`
  + [`platform_number="${wmo}"`, `cycle_number>=${from}`, 'pres_qc=~"[12]"', 'temp_qc=~"[12]"'].map((q) => `&${encodeURIComponent(q)}`).join("");

export class ArgoFloats {
  private held = new Map<string, { at: number; v: ArgoFloat }>();
  private asking = new Map<string, Promise<ArgoFloat | null>>();
  constructor(private fetchImpl: typeof fetch = fetch, private now: () => number = Date.now) {}

  /** null = the source has no such float; throws "busy" or the source's failure when nothing is held. */
  async get(wmo: string): Promise<ArgoFloat | null> {
    const h = this.held.get(wmo);
    if (h && this.now() - h.at < TTL_MS) return h.v;
    let ask = this.asking.get(wmo);
    if (!ask) {
      if (this.asking.size >= MAX_ASKS) { if (h) return h.v; throw new Error("busy"); }
      ask = this.fetchFloat(wmo).finally(() => this.asking.delete(wmo));
      this.asking.set(wmo, ask);
    }
    try { return await ask; } catch (e) { if (h) return h.v; throw e; }
  }

  private async json(url: string): Promise<unknown> {
    const argovis = url.startsWith(ARGOVIS), key = process.env.ARGOVIS_API_KEY?.trim();
    const r = await this.fetchImpl(url, { signal: AbortSignal.timeout(argovis ? 12_000 : 25_000),
      headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)", ...(argovis && key ? { "x-argokey": key } : {}) } });
    if (r.status === 404) { // both answer 404 for "no matching rows"; ERDDAP also for a dataset it has unloaded
      if (/unknown datasetID/i.test(await r.text())) throw new Error("Argo ERDDAP has the dataset unloaded");
      return null;
    }
    if (!r.ok) throw new Error(`${argovis ? "Argovis" : "Argo ERDDAP"} HTTP ${r.status}`);
    return r.json();
  }

  private async fetchFloat(wmo: string): Promise<ArgoFloat | null> {
    const lastOf = (t: ArgoFix[]) => t[Math.max(0, t.length - PROFILES)];
    let got: Pick<ArgoFloat, "track" | "profiles" | "via"> | null = null;
    try {
      const track = parseTrack(argovisTable(await this.json(argovisTrackUrl(wmo))));
      if (track.length) got = { via: "Argovis", track, profiles: parseProfiles(argovisTable(await this.json(argovisProfilesUrl(wmo, lastOf(track).t)))) };
    } catch (e) { console.warn(`[argo] ${wmo}: ${(e as Error)?.message || e}; asking Ifremer`); }
    if (!got) {
      const track = parseTrack(await this.json(trackUrl(wmo)));
      if (!track.length) return null;
      got = { via: "Ifremer ERDDAP", track, profiles: parseProfiles(await this.json(profilesUrl(wmo, lastOf(track).c))) };
    }
    const v: ArgoFloat = { wmo, ...got, fetched_at: new Date(this.now()).toISOString() };
    this.held.delete(wmo);
    this.held.set(wmo, { at: this.now(), v });
    if (this.held.size > CACHE_MAX) this.held.delete(this.held.keys().next().value as string);
    return v;
  }
}

export function registerArgoRoutes(app: Express, floats: ArgoFloats = new ArgoFloats()): void {
  app.get("/api/data/argo/:wmo", async (req, res) => {
    const wmo = String(req.params.wmo);
    if (!/^\d{5,7}$/.test(wmo)) return res.status(400).json({ error: "an Argo float number has 5 to 7 digits" });
    try {
      const v = await floats.get(wmo);
      if (!v) return res.status(404).json({ error: "no data published for this float" });
      res.setHeader("cache-control", "public, max-age=3600");
      res.json({ kind: "raw", source: `Argo Program via ${v.via}`, licence: "CC BY 4.0", ...v });
    } catch (e) {
      const busy = (e as Error)?.message === "busy";
      if (!busy) console.warn(`[argo] ${wmo}: ${(e as Error)?.message || e}`);
      res.status(503).setHeader("retry-after", busy ? "5" : "60");
      res.json({ error: busy ? "busy, try again in a moment" : "the Argo data service did not answer" });
    }
  });
}
