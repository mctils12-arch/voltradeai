/**
 * Shared ArcGIS FeatureServer read for camera adapters whose OWNER publishes
 * the camera list as a public feature layer (WSDOT, Iowa DOT, NCDOT).
 * One paged `query` per catalog refresh (where=1=1, WGS84), stopping when
 * the server stops saying `exceededTransferLimit`. Pure helpers + one fetch
 * loop; the CameraService decides how often this runs (one call per server
 * per catalog TTL).
 */

export interface ArcgisFeature {
  attributes: Record<string, unknown>;
  geometry?: { x?: number; y?: number } | null;
}

/** Hosts we accept a still from, per adapter: a still URL on any other host
 *  is dropped (the camera is then not served at all — never re-hosted from a
 *  third party the source merely links to). */
export function hostOf(url: unknown): string | null {
  if (typeof url !== "string") return null;
  const m = /^https:\/\/([^/:?#]+)(?::\d+)?\//i.exec(url.trim());
  return m ? m[1].toLowerCase() : null;
}

export const str = (v: unknown): string => (v == null ? "" : String(v)).trim();
export const strOrNull = (v: unknown): string | null => { const t = str(v); return t === "" ? null : t; };

/** Read every feature of one layer. Throws on a total failure (HTTP or an
 *  ArcGIS error body), so the service keeps last-known and logs loudly. */
export async function arcgisQueryAll(
  fetchImpl: typeof fetch,
  layerUrl: string,
  opts: { outFields?: string; pageSize?: number; maxPages?: number; timeoutMs?: number } = {},
): Promise<ArcgisFeature[]> {
  const pageSize = opts.pageSize ?? 2000;
  const maxPages = opts.maxPages ?? 10;
  const out: ArcgisFeature[] = [];
  for (let page = 0; page < maxPages; page++) {
    const q = new URLSearchParams({
      where: "1=1", outFields: opts.outFields ?? "*", outSR: "4326", returnGeometry: "true",
      f: "json", resultOffset: String(page * pageSize), resultRecordCount: String(pageSize),
    });
    const r = await fetchImpl(`${layerUrl}/query?${q}`, { signal: AbortSignal.timeout(opts.timeoutMs ?? 30_000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const j = (await r.json()) as { features?: ArcgisFeature[]; exceededTransferLimit?: boolean; error?: { message?: string } };
    if (j.error) throw new Error(`ArcGIS error: ${j.error.message ?? "unknown"}`);
    const feats = Array.isArray(j.features) ? j.features : [];
    out.push(...feats);
    if (!j.exceededTransferLimit || feats.length === 0) break;
  }
  return out;
}

/** WGS84 point of a feature (geometry first, else named attribute fields). */
export function pointOf(f: ArcgisFeature, latField?: string, lonField?: string): { lat: number; lon: number } | null {
  let lat = Number(f.geometry?.y), lon = Number(f.geometry?.x);
  if ((!Number.isFinite(lat) || !Number.isFinite(lon)) && latField && lonField) {
    lat = Number(f.attributes?.[latField]); lon = Number(f.attributes?.[lonField]);
  }
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || (lat === 0 && lon === 0)) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon };
}
