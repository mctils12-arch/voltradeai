// Pure data shaping: server answers in, plain values out. No DOM, no map.
import {
  buildTrackSamples, decimateForCap, distMeters, remapIndices, sampleAt, trimToCurrentFlight, trimToCurrentFlightWithAirborne,
  type RawTrackPoint, type TrackSample,
} from "@/lib/air/trackModel";
import { computeTzCrossings, offsetMinAt, zoneOf, type TzCrossing } from "@/lib/air/tzCrossings";
import { adaptGlobalPayload, type AdaptedAircraft } from "@/lib/air/globalFeed";
import { FT_MAX_FEATURES, type TrackGeomInput } from "@/lib/air/flightTrackLayer";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { KM_PER_NM, M_PER_FT, M_PER_NM } from "@/lib/units";
import { fmtClock, fmtClockDay, zoneAt } from "@/lib/timeDisplay";
import { list, record } from "./api";

export const KT_PER_MS = 3600 / M_PER_NM;
/** the track contract's own rule: nothing is known across a hole this long */
export const GAP_SEC = 300;

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

// ── one aircraft, live ──────────────────────────────────────────────────────
export interface LiveRow extends AdaptedAircraft { baroRateFpm: number | null; fixMs: number }
export interface LiveAnswer { row: LiveRow | null; intent: Record<string, unknown>; at: number }

export function decodeLive(raw: unknown): LiveAnswer {
  const d = record(raw), at = num(d.at) ?? Date.now();
  const a = adaptGlobalPayload(raw).aircraft[0];
  const f = list(d.fields), r0 = list(list(d.rows)[0]);
  return {
    at,
    intent: record(record(d.intent).values),
    row: a ? { ...a, baroRateFpm: num(r0[f.indexOf("baroRate")]), fixMs: at - (a.seen_pos ?? 0) * 1000 } : null,
  };
}

// ── the flown track ─────────────────────────────────────────────────────────
/** GET /api/data/aircraft/track/:hex → the track model's own fixes. One kind of
 *  altitude for the whole line: pressure altitude (what the live reading is)
 *  where the fix has it, because mixing it with GPS altitude draws steps that
 *  never happened. */
export function decodeTrack(raw: unknown): RawTrackPoint[] {
  const d = record(raw), f = list(d.fields);
  const ix = (k: string) => f.indexOf(k);
  const I = { t: ix("t"), lat: ix("lat"), lon: ix("lon"), alt: ix("alt_m"), baro: ix("alt_baro_m"), gnd: ix("on_ground") };
  const out: (RawTrackPoint & { g?: boolean })[] = [];
  for (const row of list(d.rows)) {
    const r = list(row), t = num(r[I.t]), la = num(r[I.lat]), lo = num(r[I.lon]);
    if (t == null || la == null || lo == null) continue;
    const gnd = r[I.gnd] === true || r[I.gnd] === 1;
    out.push({ ...(gnd ? { g: true } : {}), t, la, lo, al: gnd ? null : (I.baro >= 0 ? num(r[I.baro]) : null) ?? num(r[I.alt]) });
  }
  return out.sort((a, b) => (a.t as number) - (b.t as number));
}

/** archive fixes + the live fixes received since (newer than the archive's last). */
export function mergeFixes(archive: RawTrackPoint[], live: RawTrackPoint[]): RawTrackPoint[] {
  if (!archive.length) return live.slice();
  const last = archive[archive.length - 1].t as number;
  return archive.concat(live.filter((p) => (p.t as number) > last));
}

/** Another recording's fixes, only where the first has nothing within this long:
 *  two clocks side by side would draw a zigzag. */
const FILL_SEC = 90;
export function fillFixes(main: RawTrackPoint[], extra: RawTrackPoint[]): RawTrackPoint[] {
  if (!main.length) return extra.slice();
  let i = 0;
  const add = extra.filter((p) => {
    const t = p.t as number;
    while (i < main.length - 1 && Math.abs((main[i + 1].t as number) - t) <= Math.abs((main[i].t as number) - t)) i++;
    return Math.abs((main[i].t as number) - t) > FILL_SEC;
  });
  return main.concat(add).sort((a, b) => (a.t as number) - (b.t as number));
}

const CRUISE_M = 3000, SILENT_MAX_SEC = 10 * 3600;
const metresPerSec = (a: RawTrackPoint, b: RawTrackPoint): number => distMeters(a.la as number, a.lo as number, b.la as number, b.lo as number) / Math.max(1, Math.abs((b.t as number) - (a.t as number)));
/** Both sides of a silence are the same flight when the plane was high before and after it
 *  and covered the ground between at close to its own speed: an ocean without receivers.
 *  A landing in between costs at least half an hour, which shows. i: the first fix after. */
const sameFlight = (all: RawTrackPoint[], i: number): boolean => {
  const a = all[i - 1], b = all[i], dt = (b.t as number) - (a.t as number);
  if (!(dt > 0 && dt < SILENT_MAX_SEC) || (a.al ?? 0) < CRUISE_M || (b.al ?? 0) < CRUISE_M) return false;
  const fast = Math.max(all[i - 2] ? metresPerSec(all[i - 2], a) : 0, all[i + 1] ? metresPerSec(b, all[i + 1]) : 0);
  const v = metresPerSec(a, b);
  return v > Math.max(110, Math.min(fast, 300) * 0.82) && v < 350;
};
/** The newest flight from its first fix. The website's own cut ends a flight at any long
 *  silence; this one goes on past the silences that were in the middle of it. */
export function currentFlight(raw: RawTrackPoint[]): RawTrackPoint[] {
  const all = raw.filter((p) => Number.isFinite(p.t));
  let out = trimToCurrentFlightWithAirborne(all), i = all.indexOf(out[0]);
  while (i > 0 && sameFlight(all, i)) {
    const before = trimToCurrentFlight(all.slice(0, i)), k = all.indexOf(before[0]);
    if (k < 0 || k >= i) break;
    out = before.concat(out); i = k;
  }
  return out;
}

export interface Flight {
  samples: TrackSample[];
  /** index of the first sample of every stretch after a signal gap */
  breaks: number[];
  gaps: { from: number; to: number }[];
  altMin: number; altMax: number;
  crossings: TzCrossing[];
  t0: number; t1: number;
  /** when it was last heard on the ground before it flew, and first heard there after; null when it wasn't */
  off: number | null; on: number | null;
}

/** The website's crossing finder on every few samples, then the exact sample inside
 *  the step it names: the same answer for a tenth of the lookups. */
export function zoneCrossings(samples: TrackSample[]): TzCrossing[] {
  const step = Math.max(1, Math.floor(samples.length / 500));
  if (step === 1) return computeTzCrossings(samples);
  const keep: number[] = [];
  for (let i = 0; i < samples.length; i += step) keep.push(i);
  if (keep[keep.length - 1] !== samples.length - 1) keep.push(samples.length - 1);
  return computeTzCrossings(keep.map((i) => samples[i])).map((c) => {
    let i = keep[c.idx];
    for (let j = keep[c.idx - 1] + 1; j < i; j++) {
      const z = zoneOf(samples[j].lat, samples[j].lon);
      if (z && offsetMinAt(z, samples[j].t) === c.toOffsetMin) { i = j; break; }
    }
    return { ...c, idx: i, t: samples[i].t };
  });
}

export function buildFlight(raw: RawTrackPoint[], opts: { trim?: boolean } = {}): Flight | null {
  const fixes = (opts.trim === false ? raw : currentFlight(raw)).filter((p) => Number.isFinite(p.t));
  if (fixes.length < 2) return null;
  const segs: RawTrackPoint[][] = [[fixes[0]]];
  const gaps: Flight["gaps"] = [];
  for (let i = 1; i < fixes.length; i++) {
    const a = fixes[i - 1].t as number, b = fixes[i].t as number;
    if (b - a > GAP_SEC) { segs.push([]); gaps.push({ from: a, to: b }); }
    segs[segs.length - 1].push(fixes[i]);
  }
  const samples: TrackSample[] = [];
  const breaks: number[] = [];
  let altMin = Infinity, altMax = -Infinity;
  for (const s of segs) {
    const b = buildTrackSamples(s);
    if (!b.samples.length) continue;
    if (samples.length) breaks.push(samples.length);
    for (const x of b.samples) {
      samples.push(x);
      if (!x.gap) { altMin = Math.min(altMin, x.altM); altMax = Math.max(altMax, x.altM); }
    }
  }
  if (samples.length < 2) return null;
  if (!Number.isFinite(altMin)) { altMin = 0; altMax = 0; }
  const parked = (i: number) => (fixes[i] as { g?: boolean }).g === true, last = fixes.length - 1; let up = 0, down = last;
  while (up < last && parked(up + 1)) up++; while (down > 0 && parked(down - 1)) down--;
  return {
    samples, breaks, gaps, altMin, altMax, crossings: zoneCrossings(samples),
    t0: samples[0].t, t1: samples[samples.length - 1].t,
    off: parked(0) && up < last ? fixes[up].t as number : null, on: parked(last) && down > 0 ? fixes[down].t as number : null,
  };
}

/** Dashes at height across every stretch without signal, so that the pieces read as one
 *  flight: the straight way from the last fix to the next. Each dash has two ends, with an
 *  empty place after it. */
export function gapDashes(f: Flight, most = 600): ({ lat: number; lon: number; altM: number } | null)[] {
  const each = Math.min(20, Math.floor(most / (3 * Math.max(1, f.breaks.length))));
  return each < 1 ? [] : f.breaks.flatMap((b) => {
    const p = f.samples[b - 1], q = f.samples[b]; if (p.gap || q.gap) return []; // no height sent: the line on the ground has to do
    const way = arc(p, q), n = Math.min(each, Math.max(3, Math.round(distMeters(p.lat, p.lon, q.lat, q.lon) / 8000)));
    const at = (u: number) => { const x = u * (way.length - 1), i = Math.min(way.length - 2, Math.floor(x)), k = x - i, a = way[i], c = way[i + 1]; return { lon: a[0] + (c[0] - a[0]) * k, lat: a[1] + (c[1] - a[1]) * k, altM: p.altM + (q.altM - p.altM) * u }; };
    // a space at both ends, and one as long as a dash between each two
    return Array.from({ length: n }, (_, i) => [at((2 * i + 1) / (2 * n + 1)), at((2 * i + 2) / (2 * n + 1)), null]).flat();
  });
}

/** The 3D layer's input. Heights are height above sea level on a smooth globe.
 *  A signal gap becomes one empty vertex, which the layer never draws across; its dashes come after the track. */
export function trackGeometry(f: Flight, cap = FT_MAX_FEATURES): TrackGeomInput {
  const starts = [0, ...f.breaks], dashes = gapDashes(f, Math.min(600, cap >> 2));
  const idx: number[] = [];
  const room = Math.max(2, cap - f.breaks.length - dashes.length - 1);
  starts.forEach((s, k) => {
    const e = starts[k + 1] ?? f.samples.length;
    const part = f.samples.slice(s, e);
    if (k > 0) idx.push(-1);
    const share = Math.max(2, Math.floor((room * part.length) / f.samples.length));
    for (const j of decimateForCap(part, share)) idx.push(s + j);
  });
  const n = idx.length, all = n + (dashes.length ? dashes.length + 1 : 0);
  const merc = new Float32Array(all * 2).fill(NaN), altM = new Float32Array(all).fill(NaN), groundZ = new Float32Array(all);
  // a dash has no wall under it: its foot is as high as its line
  dashes.forEach((d, i) => { if (!d) return; const m = lonLatToMercator(d.lon, d.lat), k = n + 1 + i; merc[k * 2] = m.x; merc[k * 2 + 1] = m.y; altM[k] = groundZ[k] = d.altM; });
  idx.forEach((si, i) => {
    if (si < 0) return;
    const s = f.samples[si], m = lonLatToMercator(s.lon, s.lat);
    merc[i * 2] = m.x; merc[i * 2 + 1] = m.y; altM[i] = s.altM;
  });
  // marks: nearest kept sample (gap vertices carry the index before them)
  const kept = idx.map((v, i) => (v < 0 ? (idx[i - 1] ?? 0) : v));
  const tzMarkIdx = f.crossings.length ? remapIndices(f.crossings.map((c) => c.idx), kept).map((i) => (idx[i] < 0 ? i + 1 : i)) : undefined;
  return { merc, altM, groundZ, altMin: f.altMin, altMax: Math.max(f.altMax, f.altMin + 1), drapeBelowM: 0, tzMarkIdx };
}

interface Spot { lat: number; lon: number }
type Line = [number, number][];
/** the shortest way over the globe from one place to another, as a line */
export function arc(p: Spot, q: Spot): Line {
  const r = Math.PI / 180, unit = (s: Spot) => [Math.cos(s.lat * r) * Math.cos(s.lon * r), Math.cos(s.lat * r) * Math.sin(s.lon * r), Math.sin(s.lat * r)];
  const a = unit(p), c = unit(q), w = Math.acos(Math.min(1, Math.max(-1, a[0] * c[0] + a[1] * c[1] + a[2] * c[2]))), n = Math.max(1, Math.ceil(w / (1.5 * r)));
  const out: Line = [[p.lon, p.lat]];
  for (let i = 1; i <= n; i++) {
    const u = i / n, k1 = w > 1e-6 ? Math.sin((1 - u) * w) / Math.sin(w) : 1 - u, k2 = w > 1e-6 ? Math.sin(u * w) / Math.sin(w) : u, v = [0, 1, 2].map((j) => a[j] * k1 + c[j] * k2);
    const lon = Math.atan2(v[1], v[0]) / r, last = out[out.length - 1][0];
    out.push([lon - Math.round((lon - last) / 360) * 360, Math.atan2(v[2], Math.hypot(v[0], v[1])) / r]);
  }
  return out;
}
/** From one airport to the other in one clean curve, bowed to the north: a picture of the trip, not the way flown. */
export function bow(p: Spot, q: Spot): Line {
  const my = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)), dx = ((q.lon - p.lon - Math.round((q.lon - p.lon) / 360) * 360) * Math.PI) / 180, a = my(p.lat), dy = my(q.lat) - a, side = dx < 0 ? -0.2 : 0.2, n = 24;
  return Array.from({ length: n + 1 }, (_, i): [number, number] => { const u = i / n, k = 4 * u * (1 - u) * side, y = a + dy * u + dx * k; return [p.lon + ((dx * u - dy * k) * 180) / Math.PI, (2 * Math.atan(Math.exp(y)) * 180) / Math.PI - 90]; });
}
/** Every stretch without signal as a line: the shortest way between its two ends. */
export const gapLines = (f: Flight): Line[] => f.breaks.map((b) => arc(f.samples[b - 1], f.samples[b]));

const nearestOn = (route: readonly Spot[], s: Spot): { i: number; d: number } => {
  let i = -1, d = Infinity;
  route.forEach((p, k) => { const m = distMeters(p.lat, p.lon, s.lat, s.lon); if (m < d) { d = m; i = k; } });
  return { i, d };
};
/** the route still to fly, from the plane on */
export function ahead(route: readonly Spot[], at: Spot | null): { i: number; points: readonly Spot[] } {
  const { i } = at ? nearestOn(route, at) : { i: -1 };
  return at && i >= 0 ? { i, points: [at, ...route.slice(i + 1)] } : { i: -1, points: route };
}

/** The part before the first recorded fix: from the departure airport along the filed route
 *  to where the recording begins. Null when the recording shows the departure itself, or
 *  shows the plane leaving from somewhere else (then the route belongs to another flight). */
export function leadIn(f: Flight | null, origin: Spot | null, route: readonly Spot[]): Line | null {
  const s = f?.samples[0];
  if (!f || !s || !origin || s.gap) return null;
  const far = distMeters(origin.lat, origin.lon, s.lat, s.lon);
  if (far < 4000) return null;
  const later = f.samples.find((x) => x.t >= s.t + 180);
  if (far > 60_000 && s.altM < 1200 && later && !later.gap && later.altM > s.altM + 150) return null;
  // the route as far as the point nearest the plane, moved over a little more at every step so
  // that it ends at the plane: planes are cleared off their filed line, and a line that kept to
  // it would turn back at the end
  const at = nearestOn(route, s), via = at.d < 300_000 ? route.slice(0, at.i + 1).filter((p) => distMeters(origin.lat, origin.lon, p.lat, p.lon) > 2000) : [];
  const stops: Spot[] = [origin], turnTo = (lon: number, ref: number) => lon - Math.round((lon - ref) / 360) * 360;
  if (via.length > 1) {
    const end = via[via.length - 1], dLat = s.lat - end.lat, dLon = turnTo(s.lon, end.lon) - end.lon;
    const run = [0]; via.forEach((p, i) => { const q = i ? via[i - 1] : origin; run.push(run[i] + distMeters(q.lat, q.lon, p.lat, p.lon)); });
    via.slice(0, -1).forEach((p, i) => { const u = run[i + 1] / run[run.length - 1]; stops.push({ lat: p.lat + dLat * u, lon: p.lon + dLon * u }); });
  }
  stops.push(s);
  const out: Line = [];
  for (let i = 1; i < stops.length; i++) {
    const part = arc(stops[i - 1], stops[i]), turn = out.length ? Math.round((part[0][0] - out[out.length - 1][0]) / 360) * 360 : 0;
    out.push(...part.slice(out.length ? 1 : 0).map(([lon, lat]): [number, number] => [lon - turn, lat]));
  }
  return out;
}

/** The reading at a time on the track; null inside a signal gap. */
export function readingAt(f: Flight, t: number): TrackSample | null {
  if (f.gaps.some((g) => t > g.from && t < g.to)) return null;
  return sampleAt(f.samples, t);
}

/** Altitude profile as SVG paths (0..w by 0..h, altitude up). Breaks at gaps. */
export function profilePaths(f: Flight, w: number, h: number): { line: string; area: string; gap: string } {
  const span = Math.max(1, f.t1 - f.t0), top = Math.max(1000, f.altMax * 1.08);
  const step = Math.max(1, Math.floor(f.samples.length / 400));
  const brk = new Set(f.breaks);
  let line = "", area = "", gap = "", x0 = 0, lastX = 0, lastY = 0, open = false;
  // on the ground no height is sent: the chart's foot stands for it, and joins the first and the last height
  const foot = (t: number): string => `${(((t - f.t0) / span) * w).toFixed(1)} ${h}`;
  const close = () => { if (open) area += `L${lastX.toFixed(1)} ${h}L${x0.toFixed(1)} ${h}z`; open = false; };
  for (let i = 0; i < f.samples.length; i++) {
    const s = f.samples[i], edge = brk.has(i) || brk.has(i + 1) || i === f.samples.length - 1;
    const gapEdge = !!f.samples[i + 1] && f.samples[i + 1].gap !== s.gap;
    if (brk.has(i)) close();
    if (s.gap) { close(); continue; }
    if (open && i % step && !edge && !gapEdge) continue;
    const x = ((s.t - f.t0) / span) * w, y = h - (s.altM / top) * h;
    if (!line && f.off != null) gap += `M0 ${h}L${foot(f.off)}L${x.toFixed(1)} ${y.toFixed(1)}`;
    if (!open && line) gap += `M${lastX.toFixed(1)} ${lastY.toFixed(1)}L${x.toFixed(1)} ${y.toFixed(1)}`;
    if (!open) { x0 = x; line += `M${x.toFixed(1)} ${y.toFixed(1)}`; area += `M${x.toFixed(1)} ${y.toFixed(1)}`; open = true; }
    else { line += `L${x.toFixed(1)} ${y.toFixed(1)}`; area += `L${x.toFixed(1)} ${y.toFixed(1)}`; }
    lastX = x; lastY = y;
  }
  close();
  if (line && f.on != null) gap += `M${lastX.toFixed(1)} ${lastY.toFixed(1)}L${foot(f.on)}L${w} ${h}`;
  return { line, area, gap };
}

/** Notes drawn along the track in the 3D view, most useful first. */
export interface TrackNote { t: number; lon: number; lat: number; altM: number; text: string; kind: "start" | "zone" | "hour" }
export function trackNotes(f: Flight): TrackNote[] {
  const out: TrackNote[] = [];
  const at = (t: number, text: string, kind: TrackNote["kind"]) => {
    const s = readingAt(f, t);
    if (s) out.push({ t, lon: s.lon, lat: s.lat, altM: s.gap ? 0 : s.altM, text, kind });
  };
  const up = f.samples.find((s) => !s.gap);
  if (up) at(up.t, placeClock(up.t * 1000, up.lat, up.lon), "start");
  for (const c of f.crossings) at(c.t, c.label, "zone");
  const span = f.t1 - f.t0;
  const every = span > 6 * 3600 ? 7200 : span > 2.5 * 3600 ? 3600 : 1800;
  for (let t = Math.ceil((f.t0 + 600) / every) * every; t < f.t1 - 600; t += every) {
    const s = readingAt(f, t);
    if (s && !s.gap) at(t, `${placeClock(t * 1000, s.lat, s.lon)}, ${feet(s.altM)}`, "hour");
  }
  return out;
}

// ── route ───────────────────────────────────────────────────────────────────
/** how far along: distance from the origin against distance still to fly */
export function progress(origin: { lat: number; lon: number } | null, at: { lat: number; lon: number } | null, remainingKm: number | null): number | null {
  if (!origin || !at || remainingKm == null) return null;
  const done = distMeters(origin.lat, origin.lon, at.lat, at.lon) / 1000;
  return done + remainingKm > 0 ? done / (done + remainingKm) : null;
}
/** When the track shows the departure itself (first airborne fix low and near the
 *  origin), its time; otherwise null: a track that starts at cruise says nothing. */
export function departedAt(f: Flight | null, origin: { lat: number; lon: number } | null): number | null {
  const s = f?.samples.find((x) => !x.gap);
  if (!f || !s || !origin) return null;
  return distMeters(s.lat, s.lon, origin.lat, origin.lon) < 40_000 && s.altM < 3500 ? s.t * 1000 : null;
}

// ── words ───────────────────────────────────────────────────────────────────
export const feet = (m: number | null | undefined): string =>
  m == null || !Number.isFinite(m) ? "–" : `${(Math.round(m / M_PER_FT / 25) * 25).toLocaleString("en-US")} ft`;
export const knots = (ms: number | null | undefined): string =>
  ms == null || !Number.isFinite(ms) ? "–" : `${Math.round(ms * KT_PER_MS)} kt`;
export const nm = (km: number | null | undefined): string =>
  km == null || !Number.isFinite(km) ? "–" : `${Math.round(km / KM_PER_NM).toLocaleString("en-US")} nm`;
export function ago(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 90) return `${s} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 48 * 3600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
/** clock time in the zone of a place */
export function placeClock(ms: number, lat: number, lon: number): string {
  return fmtClock(ms, { mode: "local", localZone: zoneAt(lat, lon) ?? undefined });
}
export function placeClockDay(ms: number, now: number, lat: number, lon: number): string {
  return fmtClockDay(ms, now, { mode: "local", localZone: zoneAt(lat, lon) ?? undefined });
}
export function duration(sec: number): string {
  const m = Math.max(0, Math.round(sec / 60));
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

/** why a card has no route: the server's own note says whether a plan is held back */
export const noRoute = (note: string): string => /LADD/.test(note) ? "Its owner keeps the filed route private."
  : /privacy list/.test(note) ? "Filed routes are shown for airline flights only for now." : "No filed route or known route for this plane right now.";
