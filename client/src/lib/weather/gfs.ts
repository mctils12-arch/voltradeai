// gfs — where the wind and temperature fields come from.
//
// NOAA's Global Forecast System, 0.25° (about 17 mi), the whole Earth, one
// forecast step per hour, four model runs a day. A US government work in the
// public domain ("may be used without charge for any lawful purpose",
// weather.gov/disclaimer, read 2026-12-27), so nothing here has to change if
// the map is sold.
//
// THE BROWSER READS IT DIRECTLY, from NOAA's own open-data copies on Amazon
// (first) and Microsoft (second): both answer byte-range requests from any site
// (checked from a browser 2026-12-27; the Google copy does not let web pages read it). One hour's file is about 540 MB, but its index lists where each field
// starts, so we fetch only the fields that are switched on: 0.9 MB each, once
// an hour, kept in the browser's cache. Our server does no work and holds no
// memory for these layers.
//
// Pure except where a fetch is passed in; no DOM.

export type FieldId = "u10" | "v10" | "t2";

/** how each field is named in the .idx file */
export const FIELD_IDX: Record<FieldId, { param: string; level: string; category: number; parameter: number }> = {
  u10: { param: "UGRD", level: "10 m above ground", category: 2, parameter: 2 },
  v10: { param: "VGRD", level: "10 m above ground", category: 2, parameter: 3 },
  t2: { param: "TMP", level: "2 m above ground", category: 0, parameter: 0 },
};

export const GFS_HOSTS = [
  "https://noaa-gfs-bdp-pds.s3.amazonaws.com",
  "https://noaagfs.blob.core.windows.net/gfs",
] as const;

const HOUR = 3_600_000;
/** A run's first hours are published about 3.5 h after it starts. */
export const RUN_READY_MS = 3.5 * HOUR;
/** how many runs back we are willing to go before calling the source down */
export const MAX_RUNS_BACK = 4;

export interface GfsStep {
  /** start of the model run, ms UTC */
  runMs: number;
  /** hours from the run to the moment shown */
  fhour: number;
  /** the moment the field describes, ms UTC */
  validMs: number;
}

/** The newest run whose files should be up, then older ones, each at the forecast hour nearest `nowMs`. */
export function gfsSteps(nowMs: number, runsBack = MAX_RUNS_BACK): GfsStep[] {
  const validMs = Math.round(nowMs / HOUR) * HOUR;
  const newest = Math.floor((nowMs - RUN_READY_MS) / (6 * HOUR)) * 6 * HOUR;
  const out: GfsStep[] = [];
  for (let i = 0; i < runsBack; i++) {
    const runMs = newest - i * 6 * HOUR;
    out.push({ runMs, fhour: Math.round((validMs - runMs) / HOUR), validMs });
  }
  return out;
}

const p2 = (n: number) => String(n).padStart(2, "0");

export function gfsPath(s: GfsStep): string {
  const d = new Date(s.runMs);
  const ymd = `${d.getUTCFullYear()}${p2(d.getUTCMonth() + 1)}${p2(d.getUTCDate())}`;
  const hh = p2(d.getUTCHours());
  return `/gfs.${ymd}/${hh}/atmos/gfs.t${hh}z.pgrb2.0p25.f${String(s.fhour).padStart(3, "0")}`;
}

/** Byte range [start, end] of a field from the text of the .idx file, or null when it is not listed. */
export function idxRange(idx: string, field: FieldId): [number, number] | null {
  const { param, level } = FIELD_IDX[field];
  const lines = idx.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const c = lines[i].split(":");
    if (c[3] !== param || c[4] !== level) continue;
    const start = Number(c[1]);
    // the next message starts where this one ends; submessages share an offset
    let j = i + 1;
    while (j < lines.length && Number(lines[j].split(":")[1]) === start) j++;
    const next = Number((lines[j] ?? "").split(":")[1]);
    if (!Number.isFinite(start) || !Number.isFinite(next) || next <= start) return null;
    return [start, next - 1];
  }
  return null;
}

export type FetchLike = (url: string, init?: { headers?: Record<string, string> }) => Promise<Response>;

export interface FetchedStep { step: GfsStep; host: string; bytes: Record<string, ArrayBuffer> }
/** fields already in the browser's cache for a step, or null */
export type CachedStep = (step: GfsStep) => Promise<Record<string, ArrayBuffer> | null>;

/**
 * Fetch `fields` for the hour nearest `nowMs`: newest run first, first host
 * first. A run that is not up yet (404) falls back to the one before it at
 * the SAME moment, so the map keeps showing now; a host that is down falls
 * back to the other copy. Throws when nothing answers.
 */
export async function fetchStep(fields: readonly FieldId[], nowMs: number, fetchImpl: FetchLike, cached: CachedStep = async () => null): Promise<FetchedStep> {
  let last: unknown = null;
  for (const step of gfsSteps(nowMs)) {
    // a newer run is always asked for before an older one is taken from the cache
    const have = await cached(step);
    if (have) return { step, host: GFS_HOSTS[0], bytes: have };
    for (const host of GFS_HOSTS) {
      try {
        return { step, host, bytes: await fetchFields(host, step, fields, fetchImpl) };
      } catch (e) {
        last = e;
      }
    }
  }
  throw last instanceof Error ? last : new Error("NOAA GFS did not answer");
}

/** The same, for one known step (so wind and temperature always show the same hour). */
export async function fetchFields(host: string, step: GfsStep, fields: readonly FieldId[], fetchImpl: FetchLike): Promise<Record<string, ArrayBuffer>> {
  const url = host + gfsPath(step);
  const ir = await fetchImpl(`${url}.idx`);
  if (!ir.ok) throw new Error(`NOAA GFS index: HTTP ${ir.status}`);
  const idx = await ir.text();
  const out: Record<string, ArrayBuffer> = {};
  await Promise.all(fields.map(async (f) => {
    const range = idxRange(idx, f);
    if (!range) throw new Error(`NOAA GFS index has no ${FIELD_IDX[f].param} at ${FIELD_IDX[f].level}`);
    const r = await fetchImpl(url, { headers: { Range: `bytes=${range[0]}-${range[1]}` } });
    // 200 would be the whole 540 MB file: refuse it before reading a byte of it
    if (r.status !== 206) { await r.body?.cancel().catch((e) => console.debug("[weather] unread answer:", e)); throw new Error(`NOAA GFS field: HTTP ${r.status}`); }
    const buf = await r.arrayBuffer();
    if (buf.byteLength !== range[1] - range[0] + 1) throw new Error("NOAA GFS field arrived incomplete");
    out[f] = buf;
  }));
  return out;
}
