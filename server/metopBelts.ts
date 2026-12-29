/**
 * metopBelts.ts - how much radiation is really in each belt, measured: the
 * daily counts two polar satellites (MetOp-B and MetOp-C) make as they cross
 * under every belt about 14 times a day.
 *
 * NOAA NCEI, "POES/MetOp Radiation Belt Indices" (instrument SEM-2 MEPED),
 * US government work, no key. One text file per satellite per year, rewritten
 * daily, normally 1 to 4 days behind. Read 2026-12-28: the two satellites agree
 * day by day (correlation 0.97 to 1.00 for the electrons, whole of 2026).
 *
 * RAW counts, compared with the same satellite's own median over its last 365
 * days ("typical"), because NOAA says the numbers are not calibrated from one
 * satellite to the next. The two are then averaged. Zones are NOAA's own:
 * inner L < 2, gap ("slot") L 2 to 2.5, outer L > 2.5 (L is about the distance
 * from the Earth's middle at the magnetic equator, in Earth radii).
 *
 * Read only when somebody has the layer on, at most every 6 hours, kept in
 * memory as a few numbers. No archive, no forecast, no dose.
 */

export const METOP_BASE = "https://data.ngdc.noaa.gov/instruments/solar-space-observing/particle-detectors/sem/poes-belt-indices";
export const SATELLITES = [{ dir: "metop01", code: "M01", name: "MetOp-B" }, { dir: "metop03", code: "M03", name: "MetOp-C" }] as const;
export const METOP_TTL_MS = 6 * 3_600_000;
export const METOP_RETRY_MS = 10 * 60_000;
const ONE_DAY_MS = 86_400_000;
/** fewer days than this is no basis for "typical" */
export const METOP_MIN_DAYS = 90;
/** NOAA's sensor numbers: electrons over 300 keV (90-degree detector); protons 35 to 70 MeV (all directions) */
const ELECTRONS = 5, PROTONS = 19;

/** how many times a typical day's count; null where there is no reading */
export interface MetopReading {
  day: string | null;
  satellites: string[];
  electrons: { inner: number | null; gap: number | null; outer: number | null };
  protons: number | null;
  /** share of the last year's days with less in the outer belt than this one, 0 to 1 */
  outerRank: number | null;
  error: string | null;
}
const NONE: MetopReading = { day: null, satellites: [], electrons: { inner: null, gap: null, outer: null }, protons: null, outerRank: null, error: null };

interface Day { at: number; inner: number; gap: number; outer: number; protons: number }

/** One year file to days. -1 is NOAA's "too few to count": left out, never read as zero. */
export function parseBeltFile(text: string): Day[] {
  const days = new Map<number, Day>();
  for (const line of text.split("\n")) {
    const f = line.trim().split(/\s+/);
    if (f.length !== 8 || !/^\d+$/.test(f[0])) continue;
    const [d, m, y, sensor, , inner, gap, outer] = f.map(Number);
    if ((sensor !== ELECTRONS && sensor !== PROTONS) || !(y > 2000)) continue;
    const at = Date.UTC(y, m - 1, d), row = days.get(at) ?? { at, inner: NaN, gap: NaN, outer: NaN, protons: NaN };
    const ok = (v: number): number => (v > 0 && Number.isFinite(v) ? v : NaN);
    if (sensor === ELECTRONS) { row.inner = ok(inner); row.gap = ok(gap); row.outer = ok(outer); } else row.protons = ok(inner);
    days.set(at, row);
  }
  return [...days.values()].sort((a, b) => a.at - b.at);
}

const KEYS = ["inner", "gap", "outer", "protons"] as const;
type Ratios = Record<(typeof KEYS)[number], number | null>;

/** A satellite's day against its own last 365 days. */
export function againstTypical(days: readonly Day[], at: number): { ratio: Ratios; outerRank: number | null } | null {
  const now = days.find((d) => d.at === at), past = days.filter((d) => d.at <= at && d.at > at - 365 * ONE_DAY_MS);
  if (!now) return null;
  const ratio = {} as Ratios;
  for (const k of KEYS) {
    const v = past.map((d) => d[k]).filter(Number.isFinite).sort((a, b) => a - b);
    ratio[k] = v.length >= METOP_MIN_DAYS && Number.isFinite(now[k]) ? now[k] / v[v.length >> 1] : null;
  }
  const outer = past.map((d) => d.outer).filter(Number.isFinite);
  return { ratio, outerRank: ratio.outer === null ? null : outer.filter((v) => v < now.outer).length / outer.length };
}

export function combine(bySat: ReadonlyArray<{ name: string; days: Day[] }>): MetopReading {
  const last = Math.max(...bySat.map((s) => s.days.at(-1)?.at ?? -Infinity));
  if (!Number.isFinite(last)) return { ...NONE, error: "no days in NOAA's files" };
  const got = bySat.map((s) => ({ name: s.name, r: againstTypical(s.days, last) })).filter((s) => s.r?.ratio.outer != null);
  if (!got.length) return { ...NONE, error: "too few days to say what is typical" };
  const mean = (k: (typeof KEYS)[number]): number | null => {
    const v = got.map((s) => s.r!.ratio[k]).filter((x): x is number => x != null);
    return v.length ? +Math.exp(v.reduce((a, x) => a + Math.log(x), 0) / v.length).toFixed(3) : null;
  };
  return {
    day: new Date(last).toISOString().slice(0, 10), satellites: got.map((s) => s.name),
    electrons: { inner: mean("inner"), gap: mean("gap"), outer: mean("outer") }, protons: mean("protons"),
    outerRank: +(got.reduce((a, s) => a + s.r!.outerRank!, 0) / got.length).toFixed(3), error: null,
  };
}

type FetchLike = (url: string, init?: { signal?: AbortSignal; headers?: Record<string, string> }) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

export function createMetopBelts(fetchImpl: FetchLike, now: () => number = Date.now) {
  let held: MetopReading = NONE, triedAt = -Infinity, inFlight: Promise<MetopReading> | null = null;
  const file = async (dir: string, code: string, year: number): Promise<Day[]> => {
    const r = await fetchImpl(`${METOP_BASE}/${dir}/bi_${code}_${year}.txt`, { signal: AbortSignal.timeout(30_000), headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" } });
    if (!r.ok) throw new Error(`NOAA answered ${r.status}`);
    return parseBeltFile(await r.text());
  };
  /** this year, and last year too while this one is short of 365 days */
  const satellite = async (s: (typeof SATELLITES)[number]): Promise<{ name: string; days: Day[] }> => {
    const year = new Date(now()).getUTCFullYear();
    const [a, b] = await Promise.allSettled([file(s.dir, s.code, year - 1), file(s.dir, s.code, year)]);
    // the new year's file appears a few days late: last year's alone will do
    if (a.status === "rejected" && b.status === "rejected") throw b.reason;
    return { name: s.name, days: [a, b].flatMap((x) => (x.status === "fulfilled" ? x.value : [])) };
  };
  return function read(): Promise<MetopReading> {
    if (inFlight) return inFlight;
    if (now() - triedAt < (held.error ? METOP_RETRY_MS : METOP_TTL_MS)) return Promise.resolve(held);
    triedAt = now();
    inFlight = (async () => {
      const got = await Promise.allSettled(SATELLITES.map(satellite));
      const up = got.flatMap((g) => (g.status === "fulfilled" ? [g.value] : [])), bad = got.find((g) => g.status === "rejected") as PromiseRejectedResult | undefined;
      const fresh = up.length ? combine(up) : { ...NONE, error: bad?.reason instanceof Error ? bad.reason.message : String(bad?.reason) };
      held = fresh.day === null && held.day !== null ? { ...held, error: fresh.error } : fresh; // the last good reading, with its own day
      inFlight = null;
      return held;
    })();
    return inFlight;
  };
}
