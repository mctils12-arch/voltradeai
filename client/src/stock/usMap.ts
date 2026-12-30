// usMap: puts a latitude and longitude on the outline in usOutline.ts, and picks the part of the
// map to show. The projection is the usual Albers USA one (the lower 48 states on one cone, Alaska
// and Hawaii in their own corners), at the scale the outline was drawn with.

export const MAP_W = 975;
export const MAP_H = 610;
const SCALE = 1300, TX = 487.5, TY = 305;
const RAD = Math.PI / 180;

interface Cone { n: number; c: number; r0: number; lon0: number; k: number; x: number; y: number }

/** An equal-area cone between two parallels, with `centre` (degrees, after the turn by lon0) at x, y. */
function cone(p1: number, p2: number, lon0: number, centre: [number, number], k: number, x: number, y: number): Cone {
  const s1 = Math.sin(p1 * RAD), n = (s1 + Math.sin(p2 * RAD)) / 2, c = 1 + s1 * (2 * n - s1), r0 = Math.sqrt(c) / n;
  const out: Cone = { n, c, r0, lon0, k, x: 0, y: 0 };
  const [cx, cy] = raw(out, centre[0] * RAD, centre[1] * RAD);
  return { ...out, x: x - k * cx, y: y + k * cy };
}
function raw(o: Cone, lam: number, phi: number): [number, number] {
  const r = Math.sqrt(o.c - 2 * o.n * Math.sin(phi)) / o.n;
  return [r * Math.sin(lam * o.n), o.r0 - r * Math.cos(lam * o.n)];
}
function at(o: Cone, lon: number, lat: number): [number, number] {
  let d = lon - o.lon0;
  if (d > 180) d -= 360;
  if (d < -180) d += 360;
  const [x, y] = raw(o, d * RAD, lat * RAD);
  return [o.x + o.k * x, o.y - o.k * y];
}

const LOWER48 = cone(29.5, 45.5, -96, [-0.6, 38.7], SCALE, TX, TY);
const ALASKA = cone(55, 65, -154, [-2, 58.5], SCALE * 0.35, TX - 0.307 * SCALE, TY + 0.201 * SCALE);
const HAWAII = cone(8, 18, -157, [-3, 19.9], SCALE, TX - 0.205 * SCALE, TY + 0.212 * SCALE);

/** Where a place falls on the outline, or null when it is outside the United States' own frame. */
export function project(lat: number, lon: number): [number, number] | null {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (lat >= 51 && lat <= 72 && (lon <= -129 || lon >= 172)) return at(ALASKA, lon, lat);
  if (lat >= 18 && lat <= 23 && lon >= -161 && lon <= -154) return at(HAWAII, lon, lat);
  if (lat >= 24 && lat <= 49.6 && lon >= -125.2 && lon <= -66.5) return at(LOWER48, lon, lat);
  return null;
}

export interface Box { x: number; y: number; w: number; h: number }

/** The part of the map that holds every point, with room for their names, in the frame's own shape. */
export function frameOf(points: ReadonlyArray<readonly [number, number]>, aspect: number, room = 46): Box {
  if (!points.length) return { x: 0, y: 0, w: MAP_W, h: MAP_H };
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs) - room, x1 = Math.max(...xs) + room, y0 = Math.min(...ys) - room, y1 = Math.max(...ys) + room;
  let w = Math.max(x1 - x0, 240), h = Math.max(y1 - y0, 240 / aspect);
  if (w / h < aspect) w = h * aspect; else h = w / aspect;
  if (w > MAP_W) { w = MAP_W; h = w / aspect; }
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const hold = (v: number, size: number, max: number) => (size >= max ? (max - size) / 2 : Math.min(Math.max(v, 0), max - size));
  return { x: hold(mx - w / 2, w, MAP_W), y: hold(my - h / 2, h, MAP_H), w, h };
}

export interface Label { id: string; x: number; y: number; dx: number; dy: number; anchor: "start" | "end" | "middle" }

/** Names beside their dots: each takes the first free side, and a name with no free side is left out
 *  (the dot is still there, and the list under the map names it).
 *  A strong dot's name may lie over a plain dot, never over another strong one or another name. `k` is map units per screen pixel. */
export function placeLabels(dots: ReadonlyArray<{ id: string; name: string; x: number; y: number; strong?: boolean }>, box: Box, k: number, px = 13): Label[] {
  const taken: Array<Box & { plain?: boolean }> = dots.map((d) => ({ plain: !d.strong, x: d.x - 7 * k, y: d.y - 7 * k, w: 14 * k, h: 14 * k }));
  const hits = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  const out: Label[] = [];
  dots.forEach((d, i) => {
    const w = d.name.length * px * 0.56 * k, h = px * 1.25 * k, gap = 11 * k;
    const sides: Array<[number, number, Label["anchor"], Box]> = [
      [gap, px * 0.35 * k, "start", { x: d.x + gap, y: d.y - h / 2, w, h }],
      [-gap, px * 0.35 * k, "end", { x: d.x - gap - w, y: d.y - h / 2, w, h }],
      [0, -gap, "middle", { x: d.x - w / 2, y: d.y - gap - h * 0.8, w, h }],
      [0, gap + px * 0.8 * k, "middle", { x: d.x - w / 2, y: d.y + gap - h * 0.1, w, h }],
    ];
    const free = sides.find(([, , , b]) => b.x >= box.x && b.y >= box.y && b.x + b.w <= box.x + box.w && b.y + b.h <= box.y + box.h
      && !taken.some((t, j) => j !== i && !(d.strong && t.plain) && hits(b, t)));
    if (!free) return;
    taken.push(free[3]);
    out.push({ id: d.id, x: d.x, y: d.y, dx: free[0], dy: free[1], anchor: free[2] });
  });
  return out;
}
