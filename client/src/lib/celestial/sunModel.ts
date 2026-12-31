// sunModel: what stands on the Sun and when, for sunGlobe.ts to draw. No DOM and no GL, so all of it is testable.
//
// REAL (NOAA Space Weather Prediction Center, US government work, public domain, no key): every numbered sunspot group
// with its place, size and spot count, once a day; every flare with its start, peak, end, strength and the group it came
// from. DRAWN: the churning surface, the loops, the prominences and how a flare looks; no spacecraft sends those as
// something a picture can be flown around. sunFacts() says which is which, and the card prints it.
//
// The page reads NOAA itself, and only once the Sun is worth it on screen: a server route would restart the bot.
import type { Vec3 } from "./moonGlobeMath.ts";
import { surfaceLonLat } from "./moonSurface.ts";
import { axisEclOfDate, equatorNodeDirEclOfDate, primeMeridianDeg } from "./rotation.ts";
import { solarSystemState } from "./solarSystem.ts";

const D2R = Math.PI / 180, DAY = 86_400_000;
const NOAA = "https://services.swpc.noaa.gov/json/";
export const SUN_FEEDS = {
  regions: `${NOAA}solar_regions.json`,
  events: `${NOAA}edited_events.json`,
  recent: `${NOAA}goes/primary/xray-flares-7-day.json`,
  latest: `${NOAA}goes/primary/xray-flares-latest.json`,
} as const;
/** The surface, the loops and a replayed flare all run about this much faster than on the real Sun. */
export const SUN_SPEEDUP = 100;
export const MAX_REGIONS = 24;
export const MAX_SPOTS = 8;

export interface SunRegion {
  /** NOAA's number; below 0 for one made up because the list did not come. */
  id: number;
  latDeg: number;
  /** longitude fixed to the turning Sun (the IAU frame rotation.ts uses), at `atMs`. */
  lonDeg: number;
  atMs: number;
  /** millionths of the visible hemisphere. */
  area: number;
  spots: number;
  /** east-west length, degrees. */
  extentDeg: number;
  /** beta-gamma or beta-delta: tangled fields, the ones that flare hardest. */
  complex: boolean;
  /** NOAA's last look at it was today's; false = it has turned to the side nobody on Earth sees. */
  facing: boolean;
}
export interface SunFlare { beginMs: number; maxMs: number; endMs: number; label: string; wm2: number; region: number }

// ── the feeds ───────────────────────────────────────────────────────────────

type Row = Record<string, unknown>;
const rows = (j: unknown): Row[] => (Array.isArray(j) ? j.filter((r): r is Row => !!r && typeof r === "object") : []);
const n = (v: unknown): number => (v === null || v === undefined || v === "" ? NaN : Number(v));
/** NOAA leaves the zone off: it is always UTC. */
export const noaaMs = (t: unknown): number => (typeof t === "string" ? Date.parse(/[zZ]|[+-]\d\d:?\d\d$/.test(t) ? t : `${t}Z`) : NaN);

/** The newest look at every group, and the ones last seen up to two weeks ago, by then on the far side.
 *  `subEarthLon(ms)`: the longitude of the turning Sun that faces the Earth at that moment. */
export function parseRegions(j: unknown, subEarthLon: (ms: number) => number): SunRegion[] {
  const list = rows(j).map((r) => ({ r, day: noaaMs(`${String(r.observed_date).slice(0, 10)}T00:00:00Z`) })).filter((x) => Number.isFinite(x.day) && n(x.r.region) > 0);
  const newest = Math.max(...list.map((x) => x.day));
  const last = new Map<number, { r: Row; day: number }>();
  for (const x of list) {
    const id = n(x.r.region), was = last.get(id);
    if (newest - x.day <= 14 * DAY && Number.isFinite(n(x.r.latitude)) && Number.isFinite(n(x.r.longitude)) && (!was || x.day > was.day)) last.set(id, x);
  }
  const out: SunRegion[] = [];
  last.forEach(({ r, day }, id) => {
    const facing = day === newest, east = n(r.longitude), area = n(r.area) || 0;
    if (!facing && east > -45) return;        // it faded on the side we see: gone, not hidden
    if (Math.abs(east) > 91 && facing) return;
    const atMs = day + DAY;                   // the list gives places as of midnight at the end of its day
    out.push({
      id, latDeg: n(r.latitude), lonDeg: wrap(subEarthLon(atMs) - east), atMs, area, spots: Math.max(0, n(r.number_spots) || 0),
      extentDeg: Math.max(0, n(r.extent) || 0), complex: /[GD]/i.test(String(r.mag_class ?? "")), facing,
    });
  });
  return out.sort((a, b) => Number(b.facing) - Number(a.facing) || b.area - a.area).slice(0, MAX_REGIONS);
}

const CLASS_WM2: Record<string, number> = { A: 1e-8, B: 1e-7, C: 1e-6, M: 1e-5, X: 1e-4 };
/** "M1.2" as watts a square metre: NOAA's own published scale. 0 for anything else. */
export const flareWm2 = (label: unknown): number => {
  const m = /^([ABCMX])(\d+(?:\.\d+)?)$/.exec(String(label ?? "").trim());
  return m ? CLASS_WM2[m[1]] * Number(m[2]) : 0;
};

/** The edited list names each flare's group but runs hours behind; the satellite's own list is current and knows no place.
 *  The two GOES satellites report every flare twice: one is kept. */
export function parseFlares(events: unknown, recent: unknown): SunFlare[] {
  const out: SunFlare[] = [];
  const add = (f: SunFlare): void => {
    if (!(f.wm2 > 0) || !Number.isFinite(f.beginMs) || !Number.isFinite(f.maxMs)) return;
    if (!(f.endMs >= f.maxMs)) f.endMs = f.maxMs + Math.max(60_000, f.maxMs - f.beginMs);
    const twin = out.find((o) => Math.abs(o.maxMs - f.maxMs) <= 6 * 60_000);
    if (!twin) out.push(f);
    else if (!twin.region && f.region) twin.region = f.region;
  };
  for (const r of rows(events)) if (r.type === "XRA") {
    add({ beginMs: noaaMs(r.begin_datetime), maxMs: noaaMs(r.max_datetime), endMs: noaaMs(r.end_datetime), label: String(r.particulars1 ?? ""), wm2: flareWm2(r.particulars1), region: n(r.region) || 0 });
  }
  for (const r of rows(recent)) {
    add({ beginMs: noaaMs(r.begin_time), maxMs: noaaMs(r.max_time), endMs: noaaMs(r.end_time), label: String(r.max_class ?? ""), wm2: flareWm2(r.max_class), region: 0 });
  }
  return out.sort((a, b) => a.maxMs - b.maxMs);
}

/** Going on now: the newest flare, peaked in the last 20 minutes and not yet called over. */
export function flareNow(latest: unknown, nowMs: number): SunFlare | null {
  const r = rows(latest)[0], max = noaaMs(r?.max_time), end = noaaMs(r?.end_time), wm2 = flareWm2(r?.max_class);
  if (!r || !(wm2 >= CLASS_WM2.C) || nowMs - max > 20 * 60_000 || max - nowMs > 5 * 60_000 || (Number.isFinite(end) && end < nowMs)) return null;
  return { beginMs: noaaMs(r.begin_time), maxMs: max, endMs: max + 20 * 60_000, label: String(r.max_class), wm2, region: 0 };
}

/** The longitude of the turning Sun that faces the Earth: 0 on NOAA's map of the day. */
export function subEarthLon(ms: number): number {
  const at = new Map(solarSystemState(ms).map((b) => [b.id as string, b.helioAu])), e = at.get("earth")!, s = at.get("sun")!;
  const l = Math.hypot(e.x - s.x, e.y - s.y, e.z - s.z), Z = axisEclOfDate("sun", ms), X = equatorNodeDirEclOfDate("sun", ms);
  const Y = { x: Z.y * X.z - Z.z * X.y, y: Z.z * X.x - Z.x * X.z, z: Z.x * X.y - Z.y * X.x };
  return surfaceLonLat({ x: (e.x - s.x) / l, y: (e.y - s.y) / l, z: (e.z - s.z) / l }, X, Y, Z, primeMeridianDeg("sun", ms)).lonDeg;
}

// ── places ──────────────────────────────────────────────────────────────────

const wrap = (d: number): number => ((((d + 180) % 360) + 360) % 360) - 180;
/** The Sun is no solid ball: its middle turns faster than its poles (Snodgrass & Ulrich 1990), degrees a day against the
 *  fixed 14.1844 that rotation.ts turns it by. */
export function driftDegPerDay(latDeg: number): number {
  const s = Math.sin(latDeg * D2R) ** 2;
  return 14.713 - 2.396 * s - 1.787 * s * s - 14.1844;
}
export const regionLon = (r: SunRegion, nowMs: number): number => wrap(r.lonDeg + driftDegPerDay(r.latDeg) * Math.max(-20, Math.min(20, (nowMs - r.atMs) / DAY)));

/** Flares for the made-up groups: no strength is claimed for them. */
export const standInFlares = (nowMs: number): SunFlare[] => [[-3, 5e-5], [-1, 9e-6], [-6, 2e-5], [-4, 4e-6], [-2, 1.2e-5]]
  .map(([region, wm2], i) => ({ beginMs: nowMs - (i + 1) * 9e6, maxMs: nowMs - (i + 1) * 9e6 + 3e5, endMs: nowMs - (i + 1) * 9e6 + 1.2e6, label: "", wm2, region }));
/** Groups for when NOAA cannot be read: the Sun is never blank, and the card says that they are made up. */
export const STAND_INS: readonly SunRegion[] = [[14, 20, 260, 14, 11], [-17, 95, 120, 7, 8], [11, -70, 60, 4, 6], [-12, -35, 420, 22, 14], [21, 160, 90, 5, 7], [-20, -140, 180, 9, 9]]
  .map(([latDeg, lonDeg, area, spots, extentDeg], i) => ({ id: -1 - i, latDeg, lonDeg, atMs: 0, area, spots, extentDeg, complex: area > 200, facing: true }));

// ── what is built from them ─────────────────────────────────────────────────

/** A repeatable random number for a place: the same group looks the same on every visit. */
export function seeded(seed: number): () => number {
  let a = (seed * 2654435761) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const unit = (lonDeg: number, latDeg: number): Vec3 => {
  const c = Math.cos(latDeg * D2R);
  return { x: c * Math.cos(lonDeg * D2R), y: c * Math.sin(lonDeg * D2R), z: Math.sin(latDeg * D2R) };
};

export interface RegionShape {
  dir: Vec3;
  /** along the group: from the trailing spots to the leading ones; and across it. */
  along: Vec3; across: Vec3;
  /** half its length, radians. */
  half: number;
  /** 0..1 how busy: loops, brightness. */
  busy: number;
  /** x along, y across (in half lengths), radius (radians). */
  spots: { x: number; y: number; r: number }[];
}
/** Spot sizes add up to NOAA's area; how they lie inside the group is made up from the usual pattern: one big leader ahead
 *  and a little nearer the equator, smaller ones trailing. */
export function regionShape(r: SunRegion, i: number, nowMs: number): RegionShape {
  const rnd = seeded((r.id || 77 + i) + 1), lon = regionLon(r, nowMs), dir = unit(lon, r.latDeg);
  const lo = lon * D2R, la = r.latDeg * D2R;
  const east = { x: -Math.sin(lo), y: Math.cos(lo), z: 0 }, north = { x: -Math.sin(la) * Math.cos(lo), y: -Math.sin(la) * Math.sin(lo), z: Math.cos(la) };
  const lean = -Math.sign(r.latDeg || 1) * (0.1 + Math.abs(la) * 0.5), c = Math.cos(lean), s = Math.sin(lean);
  const mix = (a: number, b: number): Vec3 => ({ x: east.x * a + north.x * b, y: east.y * a + north.y * b, z: east.z * a + north.z * b });
  const half = Math.max(0.02, Math.min(0.13, Math.max((r.extentDeg / 2) * D2R, 0.022 + 0.0035 * Math.sqrt(r.area))));
  const spots: RegionShape["spots"] = [], count = r.area > 0 ? Math.min(MAX_SPOTS, Math.max(1, r.spots)) : 0;
  let left = r.area;
  for (let k = 0; k < count; k++) {
    const share = k === count - 1 ? left : left * (k === 0 ? 0.55 : 0.4);
    left -= share;
    const lead = k === 0 || (k > 1 && rnd() < 0.3);
    spots.push({ x: count === 1 ? 0 : lead ? 0.55 + (k ? (rnd() - 0.5) * 0.6 : 0) : -0.55 + (rnd() - 0.5) * 0.7, y: k ? (rnd() - 0.5) * 0.7 : 0, r: Math.sqrt(2e-6 * share) });
  }
  return { dir, along: mix(c, s), across: mix(-s, c), half, busy: Math.min(1, 0.25 + 0.05 * Math.sqrt(r.area) + (r.complex ? 0.2 : 0)), spots };
}

/** One strand of glowing gas: two feet on the surface, how high it stands (radii), which group's flare lights it. */
export interface Strand { a: Vec3; b: Vec3; high: number; lean: number; width: number; seed: number; region: number; kind: 0 | 1 | 2 }
export const STEADY = 0, ERUPTS = 1, AFTERGLOW = 2;
export function strandsOf(s: RegionShape, region: number, seed: number, share = 1): Strand[] {
  const rnd = seeded(seed * 7 + 3), out: Strand[] = [];
  const foot = (x: number, y: number): Vec3 => {
    const p = { x: s.dir.x + (s.along.x * x + s.across.x * y) * s.half, y: s.dir.y + (s.along.y * x + s.across.y * y) * s.half, z: s.dir.z + (s.along.z * x + s.across.z * y) * s.half };
    const l = Math.hypot(p.x, p.y, p.z);
    return { x: p.x / l, y: p.y / l, z: p.z / l };
  };
  const g = (): number => (rnd() + rnd() + rnd() - 1.5) / 1.5;
  const steady = Math.round((26 + 80 * s.busy) * share);
  for (let i = 0; i < steady; i++) {
    // strands come in bundles that share their feet and shape, as they do in the pictures
    const reach = 0.35 + 1.25 * Math.pow(rnd(), 1.6), x = 0.55 * reach + 0.12, y = g() * 0.75;
    const lean = g() * 0.5, high = s.half * x * (0.75 + 0.9 * rnd()), strands = 1 + Math.floor(rnd() * 3.5);
    for (let k = 0; k < strands && out.length < steady; k++) {
      out.push({
        a: foot(-x + g() * 0.09, y + g() * 0.09), b: foot(x + g() * 0.09, y * 0.8 + g() * 0.09), high: high * (1 + g() * 0.1), lean: (lean + g() * 0.08) * s.half,
        width: s.half * (0.010 + 0.022 * rnd()), seed: rnd(), region, kind: STEADY,
      });
    }
  }
  for (let i = 0; i < Math.round(54 * share); i++) {
    const x = 0.22 + g() * 0.1, y = 0.25 + g() * 0.2;
    out.push({ a: foot(-x, -y), b: foot(x, y), high: 0.86 + 0.28 * rnd(), lean: g() * 0.55, width: s.half * (0.03 + 0.07 * rnd()), seed: rnd(), region, kind: ERUPTS });
  }
  for (let i = 0; i < Math.round(46 * share); i++) {
    const y = -0.62 + 1.24 * ((i + rnd() * 0.7) / 46 / share), x = 0.2 + 0.08 * g();
    out.push({ a: foot(-x, y - 0.1), b: foot(x, y + 0.1), high: s.half * (0.26 + 0.22 * rnd()), lean: g() * 0.03 * s.half, width: s.half * (0.012 + 0.016 * rnd()), seed: rnd(), region, kind: AFTERGLOW });
  }
  return out;
}

// ── the flares, one after another ───────────────────────────────────────────

export interface FlarePlay { flare: SunFlare; region: number; at: number; now: boolean }
/** The replay: every flare of the last three days at the group it came from, oldest first and round again; a week where
 *  three days had too few. Each keeps its real length, sped up SUN_SPEEDUP times, held between 7 and 16 seconds. */
export class FlareShow {
  private list: { flare: SunFlare; region: number; start: number; len: number }[] = [];
  private total = 0;
  private live: { flare: SunFlare; region: number } | null = null;
  readonly days: number;
  constructor(flares: readonly SunFlare[], regions: readonly SunRegion[], nowMs: number, now: SunFlare | null = null) {
    const at = (f: SunFlare): number => (f.region ? regions.findIndex((r) => r.id % 10_000 === f.region % 10_000) : -1);
    const since = (d: number): SunFlare[] => flares.filter((f) => f.maxMs > nowMs - d * DAY && f.maxMs <= nowMs + 3_600_000 && f.wm2 >= CLASS_WM2.B && at(f) >= 0);
    const few = since(3).length < 4;
    this.days = few ? 7 : 3;
    let t = 2;
    for (const f of since(this.days)) {
      const len = Math.max(7, Math.min(16, (f.endMs - f.beginMs) / 1000 / SUN_SPEEDUP));
      this.list.push({ flare: f, region: at(f), start: t, len });
      t += len + 2.5;
    }
    this.total = t;
    if (now) {
      const known = at(now), big = regions.findIndex((r) => r.facing);       // NOAA names the place hours later: the biggest group until then
      if (known >= 0 || big >= 0) this.live = { flare: now, region: known >= 0 ? known : big };
    }
  }
  /** the group that flared most, for a look up close; the biggest one when none did. */
  busiest(regions: readonly SunRegion[]): number {
    const sum = regions.map((r) => (r.facing ? r.area * 1e-9 : 0));
    for (const x of this.list) sum[x.region] += x.flare.wm2;
    return sum.indexOf(Math.max(...sum));
  }
  get count(): number { return this.list.length; }
  get biggest(): SunFlare | null { return this.list.reduce<SunFlare | null>((b, x) => (!b || x.flare.wm2 > b.wm2 ? x.flare : b), null); }
  /** What is flaring at a moment of the show's own clock, seconds; `at` runs 0..1 through it. */
  at(sec: number): FlarePlay | null {
    if (this.live) return { ...this.live, at: (sec % 14) / 14, now: true };
    if (!this.list.length) return null;
    const t = ((sec % this.total) + this.total) % this.total;
    const x = this.list.find((e) => t >= e.start && t < e.start + e.len);
    return x ? { flare: x.flare, region: x.region, at: (t - x.start) / x.len, now: false } : null;
  }
}

/** 0..1 for how big a flare is drawn: B1 0.1, C1 0.3, M1 0.6, X1 0.9. */
export const flareSize = (wm2: number): number => Math.max(0.08, Math.min(1, 0.3 + 0.3 * Math.log10(Math.max(1e-9, wm2) / CLASS_WM2.C)));
/** How bright at `at`: up fast, down slowly, as the X-rays go. */
export const flareLight = (at: number): number => {
  const up = Math.min(1, Math.max(0, at / 0.16)), down = Math.max(0, (at - 0.16) / 0.84);
  return up * up * (3 - 2 * up) * Math.exp(-3.4 * down) * (1 - Math.max(0, (at - 0.9) / 0.1));
};
