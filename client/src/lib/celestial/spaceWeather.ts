// spaceWeather — the Sun's weather in the space view: flares, radiation
// storms, eruptions and magnetic storms, and the solar wind, each its own
// switch, at true positions among the planets (Mike, July 2026: "the space
// weather data rendered over the space/solar-system view — planets and storms
// at true relative positions, with separate toggleable layers for the four
// things above and dramatically better visuals than a standard weather map").
//
// WHAT IS MEASURED AND WHAT IS WORKED OUT (said in the panel too)
//  · Eruptions: direction, width, speed and the time at 21.5 solar radii are
//    NASA's own records (DONKI). Where the front is NOW is worked out from
//    them with the standard drag model (Vrsnak et al. 2013, Solar Physics 285:
//    295; drag 0.2e-7 per km, the paper's usual value), because a fast
//    eruption is slowed by the wind it ploughs into. Checked 2026-12-27 on the
//    17 eruptions since Oct 25 for which NASA's model gives an Earth arrival:
//    median difference 17 hours (constant speed: 24). Not tuned to them.
//  · The front is drawn as the part of a sphere inside NASA's half-angle. The
//    cloud's texture is decoration on that shape, seeded by the eruption's id.
//  · Solar wind: the spiral that a wind of the speed measured now draws as the
//    Sun turns (Parker 1958). The arms are evenly spaced guides, not streams
//    that somebody observed. The specks on them move at that speed.
//  · Radiation path: the same spiral, through Earth: the way fast particles
//    come. It glows only while NOAA's S scale is 1 or more.
//  · Magnetosphere: Shue et al. 1998 (JGR 103:17691) boundary from the wind
//    speed and Bz measured now, with a typical 5 particles per cubic cm because
//    the small feeds carry no density. Colour = NOAA's planetary Kp.
//
// SCALE: everything goes through the caller's compress(), like the bodies.
// Law I: nothing here listens to anything; the space frame's own draw calls
// it. Idle costs nothing. Law IV: MAX_FRONTS and PUFFS bound the work.
//
// Hermetic but for draw*(): no DOM import, no clock read. `npx tsx --test`.

import { AU_M, solarSystemState } from "./solarSystem.js";
import { axisEclOfDate, primeMeridianDirEclOfDate, rotationRateDegPerDay } from "./rotation.js";

export interface Vec3 { x: number; y: number; z: number }

// ── the answers of /api/data/spaceweather/events and /api/data/spaceweather ──

export interface Cme {
  id: string; start: string; at21_5: string; lat: number; lon: number; halfAngle: number; speedKms: number;
  source: string | null; region: number | null; link: string | null;
  nasa: { earthAt: string | null; glancing: boolean; kpMax: number | null; arrivals: { place: string; at: string }[] } | null;
}
export interface Flare { id: string; begin: string; peak: string | null; end: string | null; cls: string; source: string | null; region: number | null; link: string | null }
export interface SunRegion { region: number; date: string; lat: number; carrLon: number; where: string | null; area: number | null; spots: number | null; mProb: number | null; xProb: number | null }

export interface SpaceWeatherData {
  cmes: Cme[]; flares: Flare[]; regions: SunRegion[];
  /** measured now; null = not read */
  windKms: number | null; bzNt: number | null;
  /** 3-hour planetary Kp, oldest first */
  kp: { t: number; kp: number }[];
  /** NOAA radiation storm scale 0..5, now */
  sScale: number | null;
  xray: string | null;
  /** when the server read NASA's list (ms) */
  eventsAt: number | null;
  measuredAt: number | null;
  error: string | null;
}

type Row = Record<string, unknown>;
const row = (v: unknown): Row => (typeof v === "object" && v !== null ? (v as Row) : {});
/** our own route's rows, already checked by the server's parsers */
const arr = <T,>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : []);
const n = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
/** NOAA stamps are UTC and often carry no Z. */
const utcMs = (s: unknown): number => (typeof s === "string" ? Date.parse(/Z$|[+-]\d\d:?\d\d$/.test(s) ? s : `${s.replace(" ", "T")}+00:00`) : NaN);

/** Both answers into one record; either may be missing. */
export function asSpaceWeather(eventsAnswer: unknown, nowAnswer: unknown): SpaceWeatherData {
  const events = row(eventsAnswer), now = row(nowAnswer), wind = row(now.wind), label = row(now.xray_flare).label;
  const sOf = n(row(row(now.scales).current).s);
  return {
    cmes: arr(events.cmes), flares: arr(events.flares), regions: arr(events.regions),
    windKms: n(wind.speedKms), bzNt: n(wind.bzNt),
    kp: arr<unknown>(now.kp_recent).map(row).map((r) => ({ t: utcMs(r.t), kp: Number(r.kp) }))
      .filter((r) => Number.isFinite(r.t) && Number.isFinite(r.kp)).sort((a, b) => a.t - b.t),
    sScale: sOf, xray: typeof label === "string" ? label : null,
    eventsAt: n(row(events.at).cmes), measuredAt: n(now.time),
    error: typeof events.error === "string" ? events.error : null,
  };
}

// ── the four switches (the spaceAssets pref pattern: per browser, live) ──────

export type SpaceWeatherLayer = "flares" | "radiation" | "storms" | "wind";
export type SpaceWeatherLayers = Record<SpaceWeatherLayer, boolean>;
const KEY = "vt-space-weather";
const DEFAULTS: SpaceWeatherLayers = { flares: true, radiation: true, storms: true, wind: true };
let layers: SpaceWeatherLayers = { ...DEFAULTS };
try {
  const raw = JSON.parse(globalThis.localStorage?.getItem(KEY) ?? "{}");
  for (const k of Object.keys(DEFAULTS) as SpaceWeatherLayer[]) if (typeof raw?.[k] === "boolean") layers[k] = raw[k];
} catch (e) { void e; /* no storage, or not ours: defaults */ }
const listeners = new Set<() => void>();
export const getSpaceWeatherLayers = (): SpaceWeatherLayers => layers;
export function setSpaceWeatherLayer(k: SpaceWeatherLayer, on: boolean): void {
  if (layers[k] === on) return;
  layers = { ...layers, [k]: on };
  try { globalThis.localStorage?.setItem(KEY, JSON.stringify(layers)); } catch (e) { void e; /* this page only */ }
  for (const f of Array.from(listeners)) f();
}
export function subscribeSpaceWeatherLayers(f: () => void): () => void { listeners.add(f); return () => { listeners.delete(f); }; }

// ── vectors ─────────────────────────────────────────────────────────────────

const DEG = Math.PI / 180;
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const unit = (a: Vec3): Vec3 => { const l = Math.hypot(a.x, a.y, a.z) || 1; return { x: a.x / l, y: a.y / l, z: a.z / l }; };
const mix = (a: Vec3, p: number, b: Vec3, q: number, c: Vec3, r: number): Vec3 => ({ x: a.x * p + b.x * q + c.x * r, y: a.y * p + b.y * q + c.y * r, z: a.z * p + b.z * q + c.z * r });

let earthMemo: { ms: number; p: Vec3 } | null = null;
/** Earth from the Sun, metres, ecliptic of date (the frame the bodies use). */
export function earthPos(ms: number): Vec3 {
  if (earthMemo?.ms !== ms) {
    const e = solarSystemState(ms).find((b) => b.id === "earth")!.helioAu;
    earthMemo = { ms, p: { x: e.x * AU_M, y: e.y * AU_M, z: e.z * AU_M } };
  }
  return earthMemo.p;
}

/** Stonyhurst axes at an instant: x toward Earth in the Sun's equator, z its
 *  north pole, y the Sun's WEST limb as seen from Earth. */
export function stonyhurstAxes(ms: number): { x: Vec3; y: Vec3; z: Vec3 } {
  const z = unit(axisEclOfDate("sun", ms));
  const y = unit(cross(z, earthPos(ms)));
  return { x: cross(y, z), y, z };
}
/** A direction from latitude and longitude (west positive) at an instant. */
export function stonyhurstDir(lat: number, lonWest: number, ms: number): Vec3 {
  const a = stonyhurstAxes(ms);
  const c = Math.cos(lat * DEG);
  return mix(a.x, c * Math.cos(lonWest * DEG), a.y, c * Math.sin(lonWest * DEG), a.z, Math.sin(lat * DEG));
}
/** A spot fixed on the turning Sun, from its Carrington longitude. */
export function carringtonDir(lat: number, lon: number, ms: number): Vec3 {
  const z = unit(axisEclOfDate("sun", ms));
  const x = unit(primeMeridianDirEclOfDate("sun", ms));
  const c = Math.cos(lat * DEG);
  return mix(x, c * Math.cos(lon * DEG), cross(z, x), c * Math.sin(lon * DEG), z, Math.sin(lat * DEG));
}
/** "S10W60" → degrees; null when it is not written that way. */
export function parseSunPlace(s: string | null): { lat: number; lonWest: number } | null {
  const m = /^([NS])(\d{1,2})([EW])(\d{1,3})$/.exec(s ?? "");
  return m ? { lat: Number(m[2]) * (m[1] === "N" ? 1 : -1), lonWest: Number(m[4]) * (m[3] === "W" ? 1 : -1) } : null;
}

// ── eruptions ───────────────────────────────────────────────────────────────

export const SUN_R_M = 695_700_000;
export const DRAG_PER_KM = 0.2e-7;
export const WIND_DEFAULT_KMS = 450;
/** past this the front is faint and the straight-line picture stops meaning much */
export const FRONT_MAX_AU = 2.6;
export const MAX_FRONTS = 14;
/** Drawn as clouds; the rest are thin shells. All 14 as clouds hid the planets and took 37 ms a frame on a laptop
 *  (seen in a real browser, 2026-12-27). */
export const MAX_CLOUDS = 4;
/** specks of cloud drawn per front */
export const PUFFS = 260;

const windFor = (kms: number | null): number => Math.min(700, Math.max(300, kms ?? WIND_DEFAULT_KMS));

/** How far out the front is at `ms`, metres; 0 before the eruption. */
export function frontRadiusM(c: Pick<Cme, "at21_5" | "speedKms">, ms: number, windKms: number | null): number {
  const t = (ms - Date.parse(c.at21_5)) / 1000;
  const r0 = 21.5 * SUN_R_M;
  if (!Number.isFinite(t)) return 0;
  if (t < 0) return Math.max(0, r0 + c.speedKms * 1000 * t); // NASA's speed is measured on the way to 21.5 radii
  const w = windFor(windKms), dv = c.speedKms - w, s = dv >= 0 ? 1 : -1;
  return r0 + ((s / DRAG_PER_KM) * Math.log(1 + s * DRAG_PER_KM * dv * t) + w * t) * 1000;
}
/** When the front reaches a distance; null when not within 20 days. */
export function arrivalMs(c: Pick<Cme, "at21_5" | "speedKms">, distM: number, windKms: number | null): number | null {
  let lo = Date.parse(c.at21_5), hi = lo + 20 * 86_400_000;
  if (!Number.isFinite(lo) || frontRadiusM(c, hi, windKms) < distM) return null;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (frontRadiusM(c, m, windKms) < distM) lo = m; else hi = m; }
  return hi;
}

export interface Front {
  cme: Cme; axis: Vec3; rM: number;
  /** degrees between the eruption's axis and Earth */
  offEarthDeg: number;
  /** Earth is inside NASA's width */
  towardEarth: boolean;
  earthAt: number | null; earthAtBy: "NASA" | "estimate" | null;
}
/** The eruptions worth a cloud: near Earth's distance or closer in, those that may touch Earth first, then the fastest. */
export function cloudsOf(fronts: readonly Front[]): Front[] {
  return fronts.filter((f) => f.rM < 1.3 * AU_M).slice(0, MAX_CLOUDS);
}
const axisCache = new Map<string, Vec3>();
/** The eruption keeps the direction it left in; the Sun turns under it. */
function axisOf(c: Cme): Vec3 {
  const k = `${c.id}|${c.lat}|${c.lon}`;
  let a = axisCache.get(k);
  if (!a) { a = stonyhurstDir(c.lat, c.lon, Date.parse(c.at21_5)); if (axisCache.size > 200) axisCache.clear(); axisCache.set(k, a); }
  return a;
}
/** Every front still in view at `ms`, Earth-bound ones first, then the fastest. */
export function frontsAt(cmes: readonly Cme[], ms: number, windKms: number | null, max = MAX_FRONTS): Front[] {
  const ep = earthPos(ms), ed = unit(ep), er = Math.hypot(ep.x, ep.y, ep.z);
  const out: Front[] = [];
  for (const cme of cmes) {
    if (!(Date.parse(cme.start) <= ms)) continue;
    const rM = frontRadiusM(cme, ms, windKms);
    if (rM < 2 * SUN_R_M || rM > FRONT_MAX_AU * AU_M) continue;
    const axis = axisOf(cme);
    const offEarthDeg = Math.acos(Math.min(1, Math.max(-1, dot(axis, ed)))) / DEG;
    const towardEarth = offEarthDeg <= cme.halfAngle;
    const nasaAt = cme.nasa?.earthAt ? Date.parse(cme.nasa.earthAt) : null;
    const est = towardEarth ? arrivalMs(cme, er, windKms) : null;
    out.push({ cme, axis, rM, offEarthDeg, towardEarth, earthAt: nasaAt ?? est, earthAtBy: nasaAt !== null ? "NASA" : est !== null ? "estimate" : null });
  }
  return out.sort((a, b) => Number(b.earthAtBy !== null) - Number(a.earthAtBy !== null) || b.cme.speedKms - a.cme.speedKms).slice(0, max);
}

// ── wind spiral ─────────────────────────────────────────────────────────────

/** Where on its spiral arm a parcel at radius r sits: the arm's foot now is at
 *  `footDeg` (inertial, in the Sun's equator); the wind left r/v ago. */
export function spiralAngleDeg(footDeg: number, rM: number, windKms: number): number {
  return footDeg - rotationRateDegPerDay("sun") * (Math.max(0, rM - 2.5 * SUN_R_M) / (windKms * 1000) / 86_400);
}

// ── magnetosphere (Shue et al. 1998) ────────────────────────────────────────

const EARTH_R_M = 6_371_000;
export const NOMINAL_DENSITY_CM3 = 5;
export function magnetopause(windKms: number, bzNt: number): { r0: number; alpha: number } {
  const dp = 1.6726e-6 * NOMINAL_DENSITY_CM3 * windKms * windKms; // nPa
  return {
    r0: (10.22 + 1.29 * Math.tanh(0.184 * (bzNt + 8.14))) * Math.pow(dp, -1 / 6.6),
    alpha: (0.58 - 0.007 * bzNt) * (1 + 0.024 * Math.log(dp)),
  };
}
/** Kp for the 3-hour bin that holds `ms`; null outside the record. */
export function kpAt(kp: readonly { t: number; kp: number }[], ms: number): number | null {
  for (let i = kp.length - 1; i >= 0; i--) if (ms >= kp[i].t) return ms - kp[i].t < 6 * 3_600_000 ? kp[i].kp : null;
  return null;
}
/** NOAA's G scale from Kp: G1 at 5 … G5 at 9. */
/** NOAA's regions are one day's map: shown for that day and two either side,
 *  never for a week the list says nothing about */
export const regionsAt = (regions: readonly SunRegion[], ms: number): SunRegion[] =>
  regions.filter((r) => Math.abs(ms - Date.parse(`${r.date.slice(0, 10)}T12:00:00Z`)) <= 2.5 * 86_400_000);
export const gScale = (kp: number): number => Math.max(0, Math.min(5, Math.floor(kp + 0.34) - 4));

// ── words ───────────────────────────────────────────────────────────────────

const hours = (msDiff: number): string => {
  const h = Math.abs(msDiff) / 3_600_000;
  return h < 1 ? `${Math.max(1, Math.round(h * 60))} min` : h < 48 ? `${Math.round(h)} h` : `${Math.round(h / 24)} days`;
};
const kms = (v: number): string => `${Math.round(v).toLocaleString("en-US")} km/s`;
const plural = (k: number, w: string): string => `${k} ${w}${k === 1 ? "" : "s"}`;

/** The panel's one line per switch. `when` formats a time the site's way. */
export function spaceWeatherLines(d: SpaceWeatherData | null, ms: number, when: (ms: number) => string): Record<SpaceWeatherLayer, string> {
  if (!d) return { flares: "on, reading the sources", radiation: "on, reading the sources", storms: "on, reading the sources", wind: "on, reading the sources" };
  const fl = d.flares.filter((f) => Date.parse(f.begin) <= ms);
  const last = fl[0];
  const fronts = frontsAt(d.cmes, ms, d.windKms, Infinity);
  const hit = fronts.filter((f) => f.earthAtBy !== null);
  const kp = kpAt(d.kp, ms), g = kp === null ? null : gScale(kp);
  const eruptions = d.eventsAt === null && !d.cmes.length ? "NASA's eruption list has not been read yet"
    : !fronts.length ? "no eruption on its way out"
      : `${plural(fronts.length, "eruption")} on the way out, ${hit.length ? `${hit.length} may touch Earth` : "none aimed at Earth"}`;
  const next = hit.filter((f) => f.earthAt! > ms).sort((a, b) => a.earthAt! - b.earthAt!)[0];
  return {
    flares: `${d.xray ? `X-rays now ${d.xray}` : "X-ray level not read"}; ${plural(regionsAt(d.regions, ms).length, "sunspot region")}; ${last ? `last listed flare ${last.cls}, ${when(Date.parse(last.peak ?? last.begin))}` : "no flare in NASA's list for the last 8 days"}`,
    radiation: d.sScale === null ? "radiation level not read" : d.sScale >= 1 ? `radiation storm S${d.sScale} now, along the glowing path` : "no radiation storm now; the thin path is the way particles would come",
    storms: `${eruptions}${next ? `; next about ${when(next.earthAt!)} (${next.earthAtBy === "NASA" ? "NASA's model" : "our estimate"})` : ""}; at Earth ${kp === null ? "Kp not read for this time" : `Kp ${Math.round(kp * 10) / 10}, ${g ? `magnetic storm G${g}` : "no magnetic storm"}`}`,
    wind: d.windKms === null ? `wind speed not read; drawn for a typical ${WIND_DEFAULT_KMS} km/s` : `${kms(d.windKms)} measured near Earth now; the spiral is worked out from it`,
  };
}

// ── drawing (Canvas 2D, called from the space frame's own draw) ─────────────

export interface DrawEnv {
  ctx: CanvasRenderingContext2D;
  w: number; h: number;
  timeMs: number;
  /** layout metres → CSS px; null behind the camera */
  project: (p: Vec3) => { x: number; y: number; depth: number } | null;
  /** px per metre at depth 1 (perspectiveScalePx) */
  k: number;
  /** heliocentric metres → layout metres */
  compress: (rM: number) => number;
  /** the camera's axes: toward the scene, right, up */
  basis: { f: Vec3; r: Vec3; u: Vec3 };
  sun: { x: number; y: number; discPx: number; behind: boolean };
  earth: { pos: Vec3; x: number; y: number; discPx: number; behind: boolean };
  labels: boolean;
}

type RGB = readonly [number, number, number];
/** eruption colour by speed: slow violet, ordinary cyan, fast amber, extreme red-white */
const SPEED_RAMP: ReadonlyArray<readonly [number, RGB]> = [[300, [120, 110, 255]], [500, [70, 190, 255]], [1000, [255, 190, 90]], [2000, [255, 95, 70]]];
export function speedColor(v: number): RGB {
  if (v <= SPEED_RAMP[0][0]) return SPEED_RAMP[0][1];
  for (let i = 1; i < SPEED_RAMP.length; i++) {
    const [v1, c1] = SPEED_RAMP[i], [v0, c0] = SPEED_RAMP[i - 1];
    if (v <= v1) { const t = (v - v0) / (v1 - v0); return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * t)) as unknown as RGB; }
  }
  return SPEED_RAMP[SPEED_RAMP.length - 1][1];
}
const KP_CALM: RGB = [90, 200, 170], KP_ACTIVE: RGB = [240, 200, 90], KP_STORM: RGB = [255, 90, 80];
const kpColor = (kp: number | null): RGB => (kp === null ? [150, 165, 190] : kp >= 5 ? KP_STORM : kp >= 4 ? KP_ACTIVE : KP_CALM);
const WIND_RGB: RGB = [150, 185, 235], RAD_RGB: RGB = [235, 110, 255], FLARE_RGB: RGB = [255, 236, 190];
const rgba = (c: RGB, a: number): string => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

const hash = (s: string): number => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h >>> 0; };
const rand = (seed: number): (() => number) => { let a = seed; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; }; };

/** The cloud's specks in cone units: [polar fraction 0..1, azimuth, radius fraction, brightness, size]. */
export function puffs(id: string): Float32Array {
  const r = rand(hash(id)), out = new Float32Array(PUFFS * 5);
  for (let i = 0; i < PUFFS; i++) {
    const front = i < PUFFS * 0.7;
    // even over the cap (sqrt), a little clumped along azimuth so it reads as plasma
    const th = Math.sqrt((i % (PUFFS * 0.7) + 0.5) / (PUFFS * 0.7));
    const az = i * 2.399963 + (r() - 0.5) * 0.9;
    out[i * 5] = front ? th : 0.55 + 0.45 * r();
    out[i * 5 + 1] = az;
    out[i * 5 + 2] = front ? 1 - 0.07 * r() - 0.05 * th * th : 0.3 + 0.65 * r();
    out[i * 5 + 3] = (front ? 0.55 + 0.45 * r() : 0.12 + 0.2 * r());
    out[i * 5 + 4] = front ? 0.8 + 0.7 * r() : 1.1 + 0.9 * r();
  }
  return out;
}

const MAX_STRIDE = 4;
export interface SpaceWeatherDrawn { fronts: number; clouds: number; labels: string[]; windArms: number; magnetosphere: boolean; regions: number; flares: number; radiationPath: boolean; ms: number }

export function createSpaceWeatherLayer(makeCanvas: () => HTMLCanvasElement) {
  let data: SpaceWeatherData | null = null;
  const glow = new Map<string, HTMLCanvasElement>();
  const puffCache = new Map<string, Float32Array>();
  let cloud: HTMLCanvasElement | null = null;
  let drawn: SpaceWeatherDrawn = blank();
  /** 1 = every speck; 2 = every second and so on, for a device that is slow at them */
  let stride = 1;
  let fronts: Front[] = [];
  /** what the cloud canvas holds: while the view stands still it is only copied */
  let held = "";
  function blank(): SpaceWeatherDrawn { return { fronts: 0, clouds: 0, labels: [], windArms: 0, magnetosphere: false, regions: 0, flares: 0, radiationPath: false, ms: 0 }; }

  /** a soft round sprite in one colour; colours are quantised so the cache stays small */
  function sprite(c: RGB): HTMLCanvasElement {
    const q = c.map((v) => Math.round(v / 24) * 24) as unknown as RGB;
    const key = q.join();
    let s = glow.get(key);
    if (!s) {
      s = makeCanvas(); s.width = s.height = 32;
      const g = s.getContext("2d")!, gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
      gr.addColorStop(0, rgba(q, 1)); gr.addColorStop(0.35, rgba(q, 0.45)); gr.addColorStop(1, rgba(q, 0));
      g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
      if (glow.size > 48) glow.clear();
      glow.set(key, s);
    }
    return s;
  }
  const at = (env: DrawEnv, dir: Vec3, rM: number): { x: number; y: number; depth: number } | null => {
    const r = env.compress(rM);
    return env.project({ x: dir.x * r, y: dir.y * r, z: dir.z * r });
  };

  /** a line of points; breaks where a point falls behind the camera */
  function line(env: DrawEnv, pts: ({ x: number; y: number } | null)[], style: string, width: number): void {
    const { ctx } = env;
    ctx.strokeStyle = style; ctx.lineWidth = width; ctx.beginPath();
    let open = false;
    for (const p of pts) { if (!p) { open = false; continue; } if (open) ctx.lineTo(p.x, p.y); else { ctx.moveTo(p.x, p.y); open = true; } }
    ctx.stroke();
  }

  function equatorDir(env: { timeMs: number }, deg: number, ax = stonyhurstAxes(env.timeMs)): Vec3 {
    return mix(ax.x, Math.cos(deg * DEG), ax.y, Math.sin(deg * DEG), ax.z, 0);
  }

  function drawWind(env: DrawEnv): void {
    const v = windFor(data!.windKms), ax = stonyhurstAxes(env.timeMs), arms = 12;
    // feet turn with the Sun: hang them on its prime meridian, seen in this instant's axes
    const pm = unit(primeMeridianDirEclOfDate("sun", env.timeMs));
    const base = Math.atan2(dot(pm, ax.y), dot(pm, ax.x)) / DEG;
    const { ctx } = env;
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const steps = 56, maxAu = 5.5;
    const radii = Array.from({ length: steps + 1 }, (_, i) => (0.03 + (maxAu - 0.03) * Math.pow(i / steps, 1.7)) * AU_M);
    const pts = Array.from({ length: arms }, (_, a) => radii.map((r) => at(env, equatorDir(env, spiralAngleDeg(base + (a * 360) / arms, r, v), ax), r)));
    // the whole spiral squeezed into a few pixels must not glow like a lamp
    const auPx = (env.compress(AU_M) * env.k) / Math.max(1, env.project({ x: 0, y: 0, z: 0 })?.depth ?? 1);
    const calm = Math.min(1, Math.max(0.12, auPx / 160));
    // one stroke per ring of radii, so a dozen strokes carry all the arms
    for (let b = 0; b < 8; b++) {
      const i0 = (b * steps) / 8, i1 = ((b + 1) * steps) / 8;
      ctx.strokeStyle = rgba(WIND_RGB, calm * (0.26 * Math.pow(1 - b / 8, 1.3) + 0.03)); ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (const arm of pts) {
        let open = false;
        for (let i = i0; i <= i1; i++) { const p = arm[i]; if (!p) { open = false; continue; } if (open) ctx.lineTo(p.x, p.y); else { ctx.moveTo(p.x, p.y); open = true; } }
      }
      ctx.stroke();
    }
    // specks: parcels that left every 9 hours, each still going straight out
    const s = sprite(WIND_RGB), gap = 9 * 3600, reach = (maxAu * AU_M) / (v * 1000);
    const phase = ((env.timeMs / 1000) % gap + gap) % gap;
    for (let a = 0; a < arms; a++) for (let age = phase; age < reach; age += gap) {
      const r = 2.5 * SUN_R_M + v * 1000 * age;
      const p = at(env, equatorDir(env, spiralAngleDeg(base + (a * 360) / arms, r, v), ax), r);
      if (!p || p.x < -8 || p.y < -8 || p.x > env.w + 8 || p.y > env.h + 8) continue;
      ctx.globalAlpha = calm * Math.max(0.05, 0.6 * (1 - r / (maxAu * AU_M)));
      ctx.drawImage(s, p.x - 3, p.y - 3, 6, 6);
    }
    ctx.restore();
    drawn.windArms = arms;
  }

  function drawRadiationPath(env: DrawEnv): void {
    const v = windFor(data!.windKms), ax = stonyhurstAxes(env.timeMs);
    const ep = earthPos(env.timeMs), er = Math.hypot(ep.x, ep.y, ep.z);
    // Stonyhurst zero is Earth, so the foot is as far west as the Sun turned while the wind travelled
    const foot = -spiralAngleDeg(0, er, v), lat = Math.asin(dot(unit(ep), ax.z));
    const storm = data!.sScale ?? 0, pts: ({ x: number; y: number } | null)[] = [];
    for (let i = 0; i <= 64; i++) {
      const r = (0.02 * AU_M) + (er - 0.02 * AU_M) * (1 - (1 - i / 64) ** 2), a = spiralAngleDeg(foot, r, v) * DEG;
      pts.push(at(env, mix(ax.x, Math.cos(lat) * Math.cos(a), ax.y, Math.cos(lat) * Math.sin(a), ax.z, Math.sin(lat)), r));
    }
    const { ctx } = env;
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (storm >= 1) {
      const s = sprite(RAD_RGB);
      for (const [wd, al] of [[10, 0.1], [4, 0.3], [1.5, 0.95]] as const) line(env, pts, rgba(RAD_RGB, al), wd * (0.7 + 0.2 * storm));
      for (let i = 0; i < pts.length; i += 2) { const p = pts[i]; if (p) ctx.drawImage(s, p.x - 6, p.y - 6, 12, 12); }
    } else {
      ctx.setLineDash([2, 5]);
      line(env, pts, rgba(RAD_RGB, 0.6), 1.2);
      ctx.setLineDash([]);
    }
    ctx.restore();
    drawn.radiationPath = true;
  }

  const around = (axis: Vec3): [Vec3, Vec3] => { const e1 = unit(cross(axis, Math.abs(axis.z) < 0.9 ? { x: 0, y: 0, z: 1 } : { x: 1, y: 0, z: 0 })); return [e1, cross(axis, e1)]; };

  /** the edge of the shell and two lines over its top */
  function drawShell(env: DrawEnv, f: Front): void {
    const [e1, e2] = around(f.axis), half = f.cme.halfAngle * DEG;
    const pt = (th: number, az: number): { x: number; y: number } | null => { const st = Math.sin(th); return at(env, mix(f.axis, Math.cos(th), e1, st * Math.cos(az), e2, st * Math.sin(az)), f.rM); };
    const style = rgba(speedColor(f.cme.speedKms), 0.42 * Math.max(0.25, 1 - f.rM / (FRONT_MAX_AU * AU_M)));
    line(env, Array.from({ length: 37 }, (_, i) => pt(half, (i * Math.PI) / 18)), style, 1);
    for (const az of [0, Math.PI / 2]) line(env, Array.from({ length: 17 }, (_, i) => pt((half * (i - 8)) / 8, az)), style, 1);
  }

  function drawFronts(env: DrawEnv): void {
    const clouds = cloudsOf(fronts);
    env.ctx.save();
    env.ctx.globalCompositeOperation = "lighter";
    for (const f of fronts) if (!clouds.includes(f)) drawShell(env, f);
    env.ctx.restore();
    drawn.fronts = fronts.length; drawn.clouds = clouds.length;
    if (clouds.length) drawClouds(env, clouds);
  }

  /** The clouds are painted small and scaled up: softer, and a quarter of the pixels. */
  function drawClouds(env: DrawEnv, clouds: readonly Front[]): void {
    cloud ??= makeCanvas();
    // close to the Sun the camera sits inside most clouds: thin them, so the Sun reads
    const sunDepth = env.project({ x: 0, y: 0, z: 0 })?.depth ?? 0;
    const inside = 0.25 + 0.75 * Math.min(1, sunDepth / env.compress(0.3 * AU_M));
    // three far points fix the view; the fronts move a pixel in minutes
    const key = [env.w, env.h, stride, Math.floor(env.timeMs / 60_000), env.compress(AU_M), ...clouds.map((f) => f.cme.id),
      ...[{ x: AU_M, y: 0, z: 0 }, { x: 0, y: AU_M, z: 0 }, { x: 0, y: 0, z: AU_M }].flatMap((p) => { const c = env.project(p); return c ? [Math.round(c.x * 4), Math.round(c.y * 4), c.depth.toPrecision(5)] : [0]; }), sunDepth.toPrecision(5)].join();
    if (key !== held) paintClouds(env, clouds, inside);
    held = key;
    const { ctx } = env;
    ctx.save();
    ctx.globalCompositeOperation = "screen"; ctx.imageSmoothingEnabled = true;
    ctx.drawImage(cloud, 0, 0, env.w, env.h);
    ctx.restore();
  }

  function paintClouds(env: DrawEnv, clouds: readonly Front[], inside: number): void {
    const t0 = performance.now(), cloudCanvas = cloud!;
    const q = 0.4, cw = Math.max(1, Math.round(env.w * q)), ch = Math.max(1, Math.round(env.h * q));
    if (cloudCanvas.width !== cw || cloudCanvas.height !== ch) { cloudCanvas.width = cw; cloudCanvas.height = ch; }
    const g = cloudCanvas.getContext("2d")!;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalCompositeOperation = "source-over"; g.globalAlpha = 1;
    g.clearRect(0, 0, cw, ch);
    // "screen", not "lighter": clouds that overlap get brighter without burning out to white
    g.globalCompositeOperation = "screen";
    for (const f of clouds) {
      let pf = puffCache.get(f.cme.id);
      if (!pf) { if (puffCache.size > 80) puffCache.clear(); pf = puffs(f.cme.id); puffCache.set(f.cme.id, pf); }
      const [e1, e2] = around(f.axis);
      const s = sprite(speedColor(f.cme.speedKms));
      // brighter when fast and when near the Sun: the cloud thins as it spreads
      const au = f.rM / AU_M;
      const strength = Math.min(1, 0.3 + f.cme.speedKms / 2200) * Math.max(0, 1 - Math.pow(au / FRONT_MAX_AU, 2));
      const spreadM = (Math.sin(f.cme.halfAngle * DEG) * env.compress(f.rM)) / 5.5;
      for (let i = 0; i < pf.length; i += 5 * stride) {
        const th = pf[i] * f.cme.halfAngle * DEG, st = Math.sin(th);
        const p = at(env, mix(f.axis, Math.cos(th), e1, st * Math.cos(pf[i + 1]), e2, st * Math.sin(pf[i + 1])), f.rM * pf[i + 2]);
        if (!p) continue;
        // a speck clamped up in size gives the same light over more pixels; one the
        // camera is nearly inside is thinned, so the view never turns to fog
        const raw = ((spreadM * env.k) / p.depth) * pf[i + 4], px = Math.min(110, Math.max(4, raw)), size = px * q;
        const x = p.x * q, y = p.y * q;
        if (x < -size || y < -size || x > cw + size || y > ch + size) continue;
        g.globalAlpha = Math.min(1, 0.26 * stride * inside * strength * pf[i + 3] * (raw < px ? (raw / px) ** 2 : (px / raw) ** 1.5));
        g.drawImage(s, x - size, y - size, size * 2, size * 2);
      }
    }
    const ms = performance.now() - t0;
    if (ms > 6 && stride < MAX_STRIDE) stride++;
    else if (ms < 1.2 && stride > 1) stride--;
  }

  function drawMagnetosphere(env: DrawEnv): void {
    const kp = kpAt(data!.kp, env.timeMs), c = kpColor(kp), e = env.earth;
    if (e.behind) return;
    const { ctx } = env, discPx = e.discPx;
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (discPx < 1.2) { // too small for a shape: a ring in the storm's colour
      ctx.strokeStyle = rgba(c, 0.85); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(e.x, e.y, 9, 0, Math.PI * 2); ctx.stroke();
      if (kp !== null && kp >= 5) { ctx.drawImage(sprite(c), e.x - 22, e.y - 22, 44, 44); }
    } else {
      const m = magnetopause(windFor(data!.windKms), data!.bzNt ?? 0);
      const toSun = unit({ x: -e.pos.x, y: -e.pos.y, z: -e.pos.z });
      const e1 = unit(cross(toSun, { x: 0, y: 0, z: 1 })), e2 = cross(toSun, e1);
      const pt = (th: number, az: number): { x: number; y: number } | null => {
        const r = m.r0 * Math.pow(2 / (1 + Math.cos(th)), m.alpha) * EARTH_R_M, st = Math.sin(th);
        const d = mix(toSun, Math.cos(th) * r, e1, st * Math.cos(az) * r, e2, st * Math.sin(az) * r);
        return env.project({ x: e.pos.x + d.x, y: e.pos.y + d.y, z: e.pos.z + d.z });
      };
      const thMax = 2.45, fade = Math.min(1, (discPx - 1.2) / 6) * Math.max(0.35, Math.min(1, 120 / discPx)), RINGS = 12, AZ = 20;
      const grid = Array.from({ length: RINGS + 1 }, (_, i) => Array.from({ length: AZ }, (_, a) => pt((thMax * i) / RINGS, (a / AZ) * Math.PI * 2)));
      const glowS = sprite(c), dull = (i: number): number => fade * Math.pow(1 - i / (RINGS + 1), 1.4); // fades down the tail
      for (let i = 0; i <= RINGS; i++) {
        const ring = grid[i];
        for (let a = 0; a < AZ; a++) {
          const p = ring[a], q = ring[(a + 1) % AZ];
          if (!p || !q || i === 0) continue;
          const s2 = Math.min(160, Math.max(5, Math.hypot(p.x - q.x, p.y - q.y) * 0.95));
          ctx.globalAlpha = 0.12 * dull(i);
          ctx.drawImage(glowS, p.x - s2, p.y - s2, s2 * 2, s2 * 2);
        }
        ctx.globalAlpha = 1;
        if (i) line(env, [...ring, ring[0]], rgba(c, 0.32 * dull(i)), 1);
        if (i < RINGS) {
          ctx.strokeStyle = rgba(c, 0.38 * dull(i)); ctx.lineWidth = 1; ctx.beginPath();
          for (let a = 0; a < AZ; a++) { const p = ring[a], q = grid[i + 1][a]; if (p && q) { ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); } }
          ctx.stroke();
        }
      }
      drawn.magnetosphere = true;
    }
    ctx.restore();
  }

  /** spots and flares on the face of the Sun that looks at the camera */
  function drawSunFace(env: DrawEnv): void {
    const { ctx, sun } = env;
    if (sun.behind) return;
    const R = sun.discPx / 2;
    const face = (d: Vec3): { x: number; y: number; toward: number } => ({ x: sun.x + R * dot(d, env.basis.r), y: sun.y - R * dot(d, env.basis.u), toward: -dot(d, env.basis.f) });
    ctx.save();
    const named: { x: number; y: number }[] = [];
    if (R >= 14) for (const r of regionsAt(data!.regions, env.timeMs)) {
      const p = face(carringtonDir(r.lat, r.carrLon, env.timeMs));
      if (p.toward < 0.08) continue;
      drawn.regions++;
      // area is in millionths of the half-sphere: the spot group's true radius is sqrt(2A) of the Sun's
      const rs = Math.max(2.2, R * Math.sqrt(2e-6 * (r.area ?? 10)));
      ctx.fillStyle = "rgba(45,18,6,0.9)";
      ctx.beginPath(); ctx.ellipse(p.x, p.y, rs, rs * Math.max(0.35, p.toward), 0, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(60,24,6,0.95)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(p.x, p.y, rs + 5, 0, Math.PI * 2); ctx.stroke();
      if (env.labels && R >= 110 && !named.some((n) => Math.abs(n.y - p.y) < 13 && Math.abs(n.x - p.x) < 105)) { named.push(p); ctx.fillStyle = "rgba(48,18,4,1)"; ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(`Spot group ${r.region}`, p.x + rs + 10, p.y); }
    }
    ctx.globalCompositeOperation = "lighter";
    for (const f of data!.flares) {
      const t0 = Date.parse(f.begin), peak = Date.parse(f.peak ?? f.begin), age = env.timeMs - t0;
      if (!(age >= 0) || age > 86_400_000) continue;
      const pl = parseSunPlace(f.source), mag = { A: 0.3, B: 0.5, C: 1, M: 1.8, X: 3 }[f.cls[0]] ?? 1;
      // brightest at the peak, then dims over the following day
      const heat = env.timeMs <= peak ? 1 : Math.max(0.15, Math.exp(-(env.timeMs - peak) / 7_200_000));
      let x = sun.x, y = sun.y;
      if (pl && R >= 14) {
        const at0 = stonyhurstDir(pl.lat, pl.lonWest, t0), z = unit(axisEclOfDate("sun", t0));
        const turn = rotationRateDegPerDay("sun") * (age / 86_400_000) * DEG;
        const p = face(mix(at0, Math.cos(turn), cross(z, at0), Math.sin(turn), z, dot(z, at0) * (1 - Math.cos(turn))));
        if (p.toward < 0) continue;
        x = p.x; y = p.y;
      }
      const len = (10 + 16 * mag) * heat;
      ctx.drawImage(sprite(FLARE_RGB), x - len, y - len, len * 2, len * 2);
      ctx.strokeStyle = rgba(FLARE_RGB, 0.9 * heat); ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let i = 0; i < 8; i++) { const a = (i * Math.PI) / 4, l = i % 2 ? len * 0.6 : len; ctx.moveTo(x + Math.cos(a) * 3, y + Math.sin(a) * 3); ctx.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); }
      ctx.stroke();
      drawn.flares++;
    }
    ctx.restore();
  }

  return {
    set(d: SpaceWeatherData | null): void { data = d; },
    data: (): SpaceWeatherData | null => data,
    /** under the bodies */
    drawUnder(env: DrawEnv): void {
      drawn = blank(); fronts = [];
      const on = getSpaceWeatherLayers();
      if (!data) return;
      if (on.wind) drawWind(env);
      if (on.radiation) drawRadiationPath(env);
      if (on.storms) { fronts = frontsAt(data.cmes, env.timeMs, data.windKms); drawFronts(env); drawMagnetosphere(env); }
    },
    /** over the Sun's disc */
    drawOver(env: DrawEnv): void { if (data && getSpaceWeatherLayers().flares) drawSunFace(env); },
    /** last: up to three eruptions named, never over a body's label */
    drawLabels(env: DrawEnv, taken: { x: number; y: number; w: number; h: number }[]): void {
      if (!data || !env.labels || !fronts.length) return;
      const { ctx } = env, rects = taken.slice();
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      for (const f of fronts) {
        if (drawn.labels.length >= 3) break;
        const p = at(env, f.axis, f.rM);
        if (!p) continue;
        const left = (Date.parse(f.cme.start) - env.timeMs);
        const a = `Eruption, ${kms(f.cme.speedKms)}`, b = `left ${hours(left)} ago · ${f.earthAtBy ? "may touch Earth" : f.offEarthDeg > 90 ? "far side, away from Earth" : "misses Earth"}`;
        const w = Math.max(ctx.measureText(a).width, ctx.measureText(b).width);
        if (p.x < 4 || p.x > env.w - 4) continue;
        const x = Math.min(env.w - w - 8, p.x + 10), sr = env.sun.discPx / 2;
        // the cloud headed for Earth sits where Earth and Venus have their names: a name moves up or down its cloud to a free line
        const free = (y: number): boolean => {
          if (y < 60 || y > env.h - 110 || x < 60) return false;
          // an eruption is behind or before the Sun's disc: its name would sit on the Sun's face
          if (!env.sun.behind && sr > 40 && Math.hypot(Math.max(x, Math.min(env.sun.x, x + w)) - env.sun.x, y - env.sun.y) < sr + 6) return false;
          return !rects.some((r) => x - 4 < r.x + r.w && x + w + 4 > r.x && y - 16 < r.y + r.h && y + 16 > r.y);
        };
        const y = [0, 34, -34, 68, -68].map((d) => p.y + d).find(free);
        if (y === undefined) continue;
        const box = { x: x - 4, y: y - 16, w: w + 8, h: 32 };
        rects.push(box);
        ctx.strokeStyle = "rgba(2,4,9,0.85)"; ctx.lineWidth = 3; ctx.lineJoin = "round"; // readable on its own cloud
        ctx.strokeText(a, x, y - 7); ctx.strokeText(b, x, y + 7);
        ctx.fillStyle = rgba(speedColor(f.cme.speedKms).map((v) => Math.round(v + (255 - v) * 0.45)) as unknown as RGB, 1); ctx.fillText(a, x, y - 7);
        ctx.fillStyle = "rgba(210,220,236,0.95)"; ctx.fillText(b, x, y + 7);
        drawn.labels.push(a);
      }
    },
    state: (): SpaceWeatherDrawn => drawn,
    dispose(): void {
      glow.clear(); puffCache.clear(); fronts = []; data = null; held = "";
      if (cloud) { cloud.width = cloud.height = 0; cloud = null; }
    },
  };
}
export type SpaceWeatherLayerHandle = ReturnType<typeof createSpaceWeatherLayer>;
