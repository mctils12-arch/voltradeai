// A SHIP'S TRACK STAYS ON THE WATER (the owner, 2026-12-29, about a ferry at Drøbak: "Why is the boat track over land").
//
// WHY IT DID: a ship's place is saved every 10 minutes in open water (server/datacoreArchive.ts vesselIntervalMs). At
// 12 knots that is 3.7 km, and the card joined the saved places with straight lines: round a headland or up a winding
// sound, across the land.
//
// WHAT IS DRAWN NOW, between two saved places:
//   heard       the straight line stays on water and the ship was not silent for long: a full line, as before;
//   estimated   the straight line crosses land, or the ship was silent for long. Where there is a way by water that a
//               ship could have sailed in that time, that shortest way is drawn dim, and the card says it is not
//               recorded;
//   nothing     no such way is known: the line stops at one place and goes on at the next.
// Nothing here says where the ship was. It says where it was heard, and how it may have got from one to the other.
//
// LAND is the map's own height model (lib/elevation): ground more than LAND_M above the water the two places lie on, so
// a river or a lake up in the country counts as water too. What it cannot see: land as low as the water beside it (a
// polder, a mud flat), and a strip narrower than about 100 m.
//
// Pure but for the ground it is handed. `npx tsx --test client/src/lib/shipTrack.test.ts`.

import { M_PER_NM } from "./units";

export interface TrackFix { t: number; la: number; lo: number }
/** Ground height in metres, null while it is not known yet. `fine`: about 40 m a pixel, otherwise about 150 m. */
export type Ground = (lon: number, lat: number, fine: boolean) => number | null;
export type Coord = [number, number];
export interface ShipLeg { estimated: boolean; coords: Coord[] }
export interface ShipTrack {
  legs: ShipLeg[];
  /** stretches drawn as an estimate, and stretches left open */
  estimated: number;
  gaps: number;
  /** stretches whose ground is still on its way: not drawn yet, build again shortly. After `settle`: joined straight,
   *  as an estimate, because the ground did not come */
  waiting: number;
}

/** ground this much above the water is land; the height model's own noise over water is under it */
export const LAND_M = 4;
/** a ship at its berth is often on a pixel of quay: this much of the line is the shore's own */
const SHORE_M = 150;
/** a run of land this long is land, not a bridge or a pier */
const LAND_RUN_M = 110;
/** up to this long a line is read on the fine ground from end to end, once the coarse one rises at all */
const FINE_ALL_M = 12_000;
/** silent for longer than this, a ship may have sailed anywhere (at anchor it is saved every 30 minutes) */
export const SILENT_SEC = 40 * 60;
/** nearer than this is a ship at its berth or at anchor, however long it was silent */
const STILL_M = 1500;
/** a way by water is looked for between places this near in time and distance, and at most this fast */
const WAY_MAX_SEC = 3 * 3600, WAY_MAX_M = 40_000, WAY_MAX_KN = 45;
/** a place recorded late, or sent a little after it was taken */
const TIME_SLACK_SEC = 300;
/** ways looked for in one go: each takes some milliseconds */
const WAYS_A_GO = 2;

const R = 6_371_008.8, D2R = Math.PI / 180;
export function metresBetween(aLo: number, aLa: number, bLo: number, bLa: number): number {
  const dLa = (bLa - aLa) * D2R, dLo = (bLo - aLo) * D2R;
  const h = Math.sin(dLa / 2) ** 2 + Math.cos(aLa * D2R) * Math.cos(bLa * D2R) * Math.sin(dLo / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** the water the two places lie on: a berth's pixel is partly quay, so the lower of the two, never under the sea */
const waterLevel = (a: number, b: number): number => Math.max(0, Math.min(a, b));

/** Does the straight line cross land? null while the ground is not known. */
export function crossesLand(a: TrackFix, b: TrackFix, ground: Ground): boolean | null {
  const m = metresBetween(a.lo, a.la, b.lo, b.la);
  if (m < LAND_RUN_M) return false;
  const at = (k: number): Coord => [a.lo + (b.lo - a.lo) * k, a.la + (b.la - a.la) * k];
  // first the coarse ground, which is nearly always enough: the sea is flat
  const n = Math.min(400, Math.max(2, Math.ceil(m / 120))), coarse: number[] = [];
  let low = Infinity, high = -Infinity;
  for (let i = 0; i <= n; i++) {
    const p = at(i / n), g = ground(p[0], p[1], false);
    if (g == null) return null;
    coarse.push(g);
    low = Math.min(low, Math.max(0, g)); high = Math.max(high, g);
  }
  if (high <= low + LAND_M) return false;
  // then the fine one: all of the line, or, on a long one, where the coarse one rose. (Under a steep shore the coarse
  // ground at the ship itself is half mountain, so it cannot say where the water is.)
  const f0 = ground(a.lo, a.la, true), f1 = ground(b.lo, b.la, true);
  if (f0 == null || f1 == null) return null;
  const over = Math.min(waterLevel(f0, f1), low) + LAND_M, all = m < FINE_ALL_M;
  const step = Math.max(35, m / 2000), lo = f0 > over ? SHORE_M : 0, hi = m - (f1 > over ? SHORE_M : 0);
  let run = 0, unknown = false;
  for (let d = lo; d <= hi; d += step) {
    const c = (d / m) * n;
    if (!all && coarse[Math.floor(c)] <= over && coarse[Math.ceil(c)] <= over) { run = 0; continue; }
    const p = at(d / m), g = ground(p[0], p[1], true);
    if (g == null) { unknown = true; run = 0; continue; }
    run = g > over ? run + step : 0;
    if (run >= LAND_RUN_M) return true;
  }
  return unknown ? null : false;
}

/** The shortest way by water from one place to the other, kept off the shore where there is room; "none" when there is
 *  none a ship could have sailed in the time; null while the ground is not known. */
export function wayByWater(a: TrackFix, b: TrackFix, ground: Ground): Coord[] | "none" | null {
  const m = metresBetween(a.lo, a.la, b.lo, b.la), sec = b.t - a.t;
  if (m > WAY_MAX_M || sec > WAY_MAX_SEC || sec < 0) return "none";
  const latMid = (a.la + b.la) / 2, mLo = 111_320 * Math.cos(latMid * D2R), mLa = 111_132;
  if (mLo < 5000) return "none"; // beside the pole
  const pad = Math.max(1500, m * 0.6);
  const w = Math.abs(b.lo - a.lo) * mLo + 2 * pad, h = Math.abs(b.la - a.la) * mLa + 2 * pad;
  const cell = Math.max(45, Math.max(w, h) / 150), fine = cell <= 120;
  const nx = Math.ceil(w / cell), ny = Math.ceil(h / cell);
  const lo0 = Math.min(a.lo, b.lo) - pad / mLo, la0 = Math.min(a.la, b.la) - pad / mLa;
  const lonOf = (x: number) => lo0 + ((x + 0.5) * cell) / mLo, latOf = (y: number) => la0 + ((y + 0.5) * cell) / mLa;
  const ga = ground(a.lo, a.la, fine), gb = ground(b.lo, b.la, fine);
  if (ga == null || gb == null) return null;
  const over = waterLevel(ga, gb) + LAND_M;
  const cellOf = (lo: number, la: number) => Math.min(nx - 1, Math.max(0, Math.floor(((lo - lo0) * mLo) / cell))) + nx * Math.min(ny - 1, Math.max(0, Math.floor(((la - la0) * mLa) / cell)));
  const from = cellOf(a.lo, a.la), to = cellOf(b.lo, b.la);
  const water = new Uint8Array(nx * ny);
  let unknown = false;
  // a berth's own pixels are open to its ship, and to nobody passing
  const bA = ga > over ? (SHORE_M * 1.4) / cell : 0, bB = gb > over ? (SHORE_M * 1.4) / cell : 0;
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const i = y * nx + x, g = ground(lonOf(x), latOf(y), fine);
    if (g == null) { unknown = true; continue; }
    if (g <= over || Math.hypot(x - (from % nx), y - Math.floor(from / nx)) <= bA || Math.hypot(x - (to % nx), y - Math.floor(to / nx)) <= bB) water[i] = 1;
  }
  if (unknown) return null;
  // water beside land costs more, so the way keeps to the middle of a sound where there is one
  const cost = new Float32Array(nx * ny).fill(1);
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    let shore = 3;
    for (let r = 1; r <= 2 && shore === 3; r++) for (const [dx, dy] of [[r, 0], [-r, 0], [0, r], [0, -r]] as const) {
      const X = x + dx, Y = y + dy;
      if (X >= 0 && Y >= 0 && X < nx && Y < ny && !water[Y * nx + X]) { shore = r; break; }
    }
    if (shore < 3) cost[y * nx + x] = shore === 1 ? 2.5 : 1.5;
  }
  const maxM = (WAY_MAX_KN * M_PER_NM * (sec + TIME_SLACK_SEC)) / 3600;
  const prev = search(water, cost, nx, ny, from, to);
  if (!prev) return "none";
  const cells: number[] = [];
  for (let c = to; c !== -1; c = prev[c]) cells.push(c);
  cells.reverse();
  // pull the staircase straight wherever the straight line stays on water
  const clear = (p: number, q: number): boolean => {
    const x0 = p % nx, y0 = Math.floor(p / nx), x1 = q % nx, y1 = Math.floor(q / nx), k = Math.max(1, Math.ceil(2 * Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
    for (let i = 0; i <= k; i++) {
      const c = Math.round(y0 + ((y1 - y0) * i) / k) * nx + Math.round(x0 + ((x1 - x0) * i) / k);
      if (!water[c] || (cost[c] > 2 && i > 2 && i < k - 2)) return false;
    }
    return true;
  };
  const kept: number[] = [cells[0]];
  for (let i = 0; i < cells.length - 1;) {
    let j = Math.min(cells.length - 1, i + 40);
    while (j > i + 1 && !clear(cells[i], cells[j])) j--;
    kept.push(cells[j]); i = j;
  }
  const way: Coord[] = [[a.lo, a.la], ...kept.slice(1, -1).map((c): Coord => [lonOf(c % nx), latOf(Math.floor(c / nx))]), [b.lo, b.la]];
  let len = 0;
  for (let i = 1; i < way.length; i++) len += metresBetween(way[i - 1][0], way[i - 1][1], way[i][0], way[i][1]);
  return len > maxM ? "none" : way;
}

/** A* over the water cells; the way back from `to`, or null */
function search(water: Uint8Array, cost: Float32Array, nx: number, ny: number, from: number, to: number): Int32Array | null {
  const N = nx * ny, g = new Float32Array(N).fill(Infinity), prev = new Int32Array(N).fill(-1), done = new Uint8Array(N);
  const tx = to % nx, ty = Math.floor(to / nx);
  const guess = (c: number) => Math.hypot((c % nx) - tx, Math.floor(c / nx) - ty);
  const heap: number[] = [], key: number[] = [];
  const push = (c: number, k: number) => {
    let i = heap.length; heap.push(c); key.push(k);
    while (i > 0) { const p = (i - 1) >> 1; if (key[p] <= k) break; heap[i] = heap[p]; key[i] = key[p]; i = p; }
    heap[i] = c; key[i] = k;
  };
  const pop = (): number => {
    const top = heap[0], c = heap.pop()!, k = key.pop()!;
    if (heap.length) {
      let i = 0;
      for (;;) {
        let s = 2 * i + 1; if (s >= heap.length) break;
        if (s + 1 < heap.length && key[s + 1] < key[s]) s++;
        if (key[s] >= k) break;
        heap[i] = heap[s]; key[i] = key[s]; i = s;
      }
      heap[i] = c; key[i] = k;
    }
    return top;
  };
  g[from] = 0; push(from, guess(from));
  while (heap.length) {
    const c = pop();
    if (c === to) return prev;
    if (done[c]) continue;
    done[c] = 1;
    const x = c % nx, y = Math.floor(c / nx);
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const X = x + dx, Y = y + dy;
      if (X < 0 || Y < 0 || X >= nx || Y >= ny) continue;
      const d = Y * nx + X;
      if (!water[d] || done[d] || (dx && dy && (!water[y * nx + X] || !water[Y * nx + x]))) continue; // never between two corners of land
      const v = g[c] + (dx && dy ? Math.SQRT2 : 1) * (cost[c] + cost[d]) / 2;
      if (v < g[d]) { g[d] = v; prev[d] = c; push(d, v + guess(d)); }
    }
  }
  return null;
}

type Answer = { kind: "heard" } | { kind: "way"; coords: Coord[] } | { kind: "gap" };

/** Builds a ship's track, and keeps what it worked out: a new place adds one stretch, not all of them again. */
export class ShipTrackBuilder {
  private readonly known = new Map<string, Answer>();
  constructor(private readonly ground: Ground) {}

  /** `settle`: the ground will not come (a failed read): what is not known by now is drawn as an estimate. */
  build(fixes: readonly TrackFix[], settle = false): ShipTrack {
    const out: ShipTrack = { legs: [], estimated: 0, gaps: 0, waiting: 0 };
    const answers: (Answer | null)[] = [];
    let ways = 0;
    // the newest first: that is what is on the screen
    for (let i = fixes.length - 1; i > 0; i--) {
      const a = fixes[i - 1], b = near(a, fixes[i]), k = `${a.t},${a.lo},${a.la}>${b.t},${b.lo},${b.la}`;
      let r = this.known.get(k) ?? null;
      if (!r) {
        r = this.answer(a, b, () => ways++ < WAYS_A_GO);
        if (r) this.known.set(k, r);
      }
      answers[i] = r;
    }
    let cur: ShipLeg | null = null, shift = 0;
    for (let i = 1; i < fixes.length; i++) {
      const a = fixes[i - 1], b = near(a, fixes[i]);
      let r = answers[i];
      if (!r) { out.waiting++; if (settle) r = { kind: "way", coords: [[a.lo, a.la], [b.lo, b.la]] }; }
      const est = r?.kind === "way", unread = !answers[i];
      const pts: Coord[] = est ? (r as { coords: Coord[] }).coords : [[a.lo, a.la], [b.lo, b.la]];
      if (!r || r.kind === "gap") { if (r) out.gaps++; cur = null; }
      else {
        if (est && !unread) out.estimated++;
        if (!cur || cur.estimated !== est) { cur = { estimated: est, coords: [[pts[0][0] + shift, pts[0][1]]] }; out.legs.push(cur); }
        for (let j = 1; j < pts.length; j++) cur.coords.push([pts[j][0] + shift, pts[j][1]]);
      }
      shift += b.lo - fixes[i].lo; // over the date line the line goes on, not back round the world
    }
    return out;
  }

  private answer(a: TrackFix, b: TrackFix, mayLook: () => boolean): Answer | null {
    const m = metresBetween(a.lo, a.la, b.lo, b.la), silent = b.t - a.t > SILENT_SEC && m > STILL_M;
    const land = crossesLand(a, b, this.ground);
    if (land == null) return null;
    if (!land) return silent ? { kind: "way", coords: [[a.lo, a.la], [b.lo, b.la]] } : { kind: "heard" };
    if (!mayLook()) return null;
    const way = wayByWater(a, b, this.ground);
    return way == null ? null : way === "none" ? { kind: "gap" } : { kind: "way", coords: way };
  }
}

/** the second place on the first one's side of the date line */
function near<T extends TrackFix>(a: TrackFix, b: T): T {
  const d = b.lo - a.lo;
  return d > 180 ? { ...b, lo: b.lo - 360 } : d < -180 ? { ...b, lo: b.lo + 360 } : b;
}

/** a ship's newest report joins its saved track only when this ship could be there: two ships can send one number */
export function reachable(a: TrackFix, b: TrackFix, capKn = 60): boolean {
  const m = metresBetween(a.lo, a.la, b.lo, b.la);
  return m <= 500 || m / M_PER_NM / ((Math.max(0, b.t - a.t) + TIME_SLACK_SEC) / 3600) <= capKn;
}

/** what the card says about the parts that are not recorded; null when all of it is */
export function trackNote(t: Pick<ShipTrack, "estimated" | "gaps">): string | null {
  const s: string[] = [];
  if (t.estimated) s.push("Thin line: no position was recorded there. It is the shortest way by water, an estimate.");
  if (t.gaps) s.push("Where the line stops, the way the ship took is not known.");
  return s.length ? s.join(" ") : null;
}
