/**
 * marketsEarth.ts: the moving Earth behind the landing page's stocks section
 * (2026-12-28, owner-asked: the old front page's world map with information
 * moving between cities, brought up to date).
 *
 * WHAT IS REAL AND WHAT IS NOT. The coastlines, the cities and the lit side are
 * real: the light is where the sun is up now. The streaks along the lines are a
 * picture of markets being joined up. They carry no figure and stand for no
 * trade, and the page says so.
 *
 * ANTARCTICA. The old map drew it, and a flat map smears that one continent
 * into a strip along the whole bottom edge. This one ends at 57 south.
 *
 * COST. The land, borders, lines and names are drawn once, into a picture the
 * browser then only slides along; a frame draws the streaks and nothing else.
 * (Copying the whole map every frame made a laptop with built-in graphics drop
 * frames.) Nothing runs while the section is off screen or
 * the tab is hidden, and with reduced motion the map stands still, no streaks.
 */
import { frameCore } from "../render/frameCore";
import { surfacePixelRatio } from "../lib/deviceTier";

export const NORTH = 78, SOUTH = -57;
/** width of the whole world over its height; east-west is drawn at the scale of 37 degrees, so Europe and the US keep their shape */
export const ASPECT = (360 * 0.8) / (NORTH - SOUTH);
/** one full turn of the map */
export const TURN_MS = 260_000;
/** the lit side is redrawn this often (the sun moves about 1 degree in it) */
export const LIGHT_MS = 5 * 60_000;

export interface WorldFile { land: number[][]; borders: number[][] }
export type City = [name: string, lat: number, lon: number, label: "right" | "left" | "none"];

export const CITIES: Record<string, City> = {
  NYC: ["New York", 40.71, -74.01, "right"], CHI: ["Chicago", 41.88, -87.63, "none"],
  SFO: ["San Francisco", 37.77, -122.42, "left"], TOR: ["Toronto", 43.65, -79.38, "none"],
  LDN: ["London", 51.51, -0.13, "left"], FRA: ["Frankfurt", 50.11, 8.68, "none"],
  PAR: ["Paris", 48.86, 2.35, "none"], ZUR: ["Zurich", 47.37, 8.55, "none"],
  DXB: ["Dubai", 25.2, 55.27, "none"], MUM: ["Mumbai", 19.08, 72.88, "left"],
  SIN: ["Singapore", 1.35, 103.82, "right"], HKG: ["Hong Kong", 22.32, 114.17, "right"],
  SHA: ["Shanghai", 31.23, 121.47, "none"], TKY: ["Tokyo", 35.68, 139.65, "right"],
  SEO: ["Seoul", 37.57, 126.98, "none"], SYD: ["Sydney", -33.87, 151.21, "right"],
  SAO: ["São Paulo", -23.55, -46.63, "right"], JNB: ["Johannesburg", -26.2, 28.04, "right"],
};

export const LINES: [string, string][] = [
  ["NYC", "LDN"], ["NYC", "FRA"], ["NYC", "PAR"], ["LDN", "SAO"], ["SFO", "TKY"], ["SFO", "HKG"], ["SFO", "SHA"],
  ["HKG", "SYD"], ["SHA", "TKY"], ["SIN", "HKG"], ["MUM", "SIN"], ["LDN", "HKG"], ["FRA", "MUM"], ["LDN", "DXB"],
  ["ZUR", "SHA"], ["NYC", "TOR"], ["CHI", "NYC"], ["NYC", "SAO"], ["SFO", "CHI"], ["DXB", "SIN"], ["LDN", "JNB"],
  ["DXB", "MUM"], ["JNB", "SAO"], ["SEO", "TKY"], ["SYD", "SFO"],
];

/** the old map's five colors, in its order */
export const COLORS = ["124,196,255", "74,222,128", "255,90,110", "192,132,252", "251,178,76"];

// ── geometry (pure) ─────────────────────────────────────────────────────────
type Pt = [number, number];
/** lon/lat to world units: x 0..1 once round, y 0..1 top to bottom */
export const toWorld = (lon: number, lat: number): Pt => [(lon + 180) / 360, (NORTH - lat) / (NORTH - SOUTH)];

/** Things near the date line show at both ends of the map, so they are drawn again one world to either side. */
const COPIES = [-1, 0, 1];

/** stored steps (tenths of a degree) back to world points */
export function unpack(steps: number[]): Pt[] {
  const out: Pt[] = []; let x = 0, y = 0;
  for (let i = 0; i + 1 < steps.length; i += 2) { x += steps[i]; y += steps[i + 1]; out.push(toWorld(x / 10, y / 10)); }
  return out;
}

export interface Line { a: Pt; c: Pt; b: Pt; len: number }
/** A curve between two cities, the short way round: San Francisco to Tokyo
 *  crosses the Pacific, so its far end may lie past the map's edge. */
export function lineBetween(from: City, to: City, i: number): Line {
  const a = toWorld(from[2], from[1]), b = toWorld(to[2], to[1]);
  if (b[0] - a[0] > 0.5) b[0] -= 1; else if (a[0] - b[0] > 0.5) b[0] += 1;
  const dx = b[0] - a[0], len = Math.hypot(dx, (b[1] - a[1]) / ASPECT);
  const lift = Math.min(len * [0.42, 0.32, 0.5][i % 3] * ASPECT, 0.3);
  const along = [0.5, 0.36, 0.64][i % 3];
  return { a, b, c: [a[0] + dx * along, Math.max(-0.05, (a[1] + b[1]) / 2 - lift)], len };
}
export const pointOn = (l: Line, t: number): Pt => {
  const u = 1 - t;
  return [u * u * l.a[0] + 2 * u * t * l.c[0] + t * t * l.b[0], u * u * l.a[1] + 2 * u * t * l.c[1] + t * t * l.b[1]];
};

/** Where the sun is overhead (degrees), good to about half a degree. */
export function sunOver(ms: number): { lat: number; lon: number } {
  const d = ms / 86_400_000 - 10957.5, rad = Math.PI / 180; // days from 2000-01-01 12:00 UTC
  const g = (357.529 + 0.98560028 * d) * rad, q = 280.459 + 0.98564736 * d;
  const L = (q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * rad, e = 23.439 * rad;
  const ra = Math.atan2(Math.cos(e) * Math.sin(L), Math.cos(L)) / rad;
  const lon = (((ra - (280.46062 + 360.98564737 * d)) % 360) + 540) % 360 - 180;
  return { lat: Math.asin(Math.sin(e) * Math.sin(L)) / rad, lon };
}
/** 0 at night, 1 in full day, soft in between */
export function daylight(lon: number, lat: number, sun: { lat: number; lon: number }): number {
  const r = Math.PI / 180;
  const s = Math.sin(lat * r) * Math.sin(sun.lat * r) + Math.cos(lat * r) * Math.cos(sun.lat * r) * Math.cos((lon - sun.lon) * r);
  const t = Math.min(1, Math.max(0, (s + 0.12) / 0.4));
  return t * t * (3 - 2 * t);
}

// ── drawing ─────────────────────────────────────────────────────────────────
type Ctx = CanvasRenderingContext2D;
type MakeCanvas = (w: number, h: number) => HTMLCanvasElement;
export interface World { land: Pt[][]; borders: Pt[][]; lines: Line[] }

/** a shape, and its copy at the other end if it reaches over the map's edge */
const withCopies = (shape: Pt[]): Pt[][] => {
  const xs = shape.map((p) => p[0]), lo = Math.min(...xs), hi = Math.max(...xs), near = 0.01; // room for the glow
  return COPIES.filter((o) => hi + o > -near && lo + o < 1 + near).map((o) => (o ? shape.map(([x, y]): Pt => [x + o, y]) : shape));
};

export const buildWorld = (f: WorldFile): World => ({
  land: f.land.map(unpack).flatMap(withCopies), borders: f.borders.map(unpack).flatMap(withCopies),
  lines: LINES.map(([a, b], i) => lineBetween(CITIES[a], CITIES[b], i)),
});

function trace(ctx: Ctx, shapes: Pt[][], w: number, h: number, close: boolean) {
  ctx.beginPath();
  for (const s of shapes) {
    s.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    if (close) ctx.closePath();
  }
}

function drawLand(ctx: Ctx, world: World, w: number, h: number, k: number, day: boolean) {
  trace(ctx, world.land, w, h, true);
  const fill = ctx.createLinearGradient(0, 0, 0, h);
  fill.addColorStop(0, day ? "#3278c4" : "#1b4677"); fill.addColorStop(1, day ? "#235a9c" : "#133458");
  ctx.fillStyle = fill; ctx.fill("evenodd");
  ctx.strokeStyle = day ? "rgba(150,208,255,0.75)" : "rgba(100,175,255,0.5)"; ctx.lineWidth = 0.9 * k; ctx.stroke();
  trace(ctx, world.borders, w, h, false);
  ctx.strokeStyle = day ? "rgba(150,208,255,0.26)" : "rgba(110,180,255,0.2)"; ctx.lineWidth = 0.6 * k; ctx.stroke();
}

/** Everything that holds still: grid, land lit by the sun at `ms`, lines, cities. `k` is device pixels per CSS pixel. */
export function drawStill(out: HTMLCanvasElement, world: World, k: number, ms: number, make: MakeCanvas): void {
  const w = out.width, h = out.height, ctx = out.getContext("2d")!;
  ctx.clearRect(0, 0, w, h); ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(77,159,255,0.09)"; ctx.lineWidth = 0.6 * k; ctx.beginPath();
  for (let lon = 0; lon < 360; lon += 15) { ctx.moveTo((lon / 360) * w, 0); ctx.lineTo((lon / 360) * w, h); }
  for (let lat = 75; lat > SOUTH; lat -= 15) { const y = toWorld(0, lat)[1] * h; ctx.moveTo(0, y); ctx.lineTo(w, y); }
  ctx.stroke();
  drawLand(ctx, world, w, h, k, false);

  // the lit half: the bright land, kept only where the sun is up
  const lit = make(w, h), lc = lit.getContext("2d")!; lc.lineJoin = "round";
  // its glow, blurred on a quarter-size canvas: soft either way, at a sixteenth of the work
  const gw = Math.ceil(w / 4), gh = Math.ceil(h / 4), glow = make(gw, gh), gc = glow.getContext("2d")!;
  trace(gc, world.land, gw, gh, true);
  gc.shadowColor = "rgba(77,159,255,0.6)"; gc.shadowBlur = 3.5 * k; gc.fillStyle = "#3278c4"; gc.fill("evenodd");
  lc.drawImage(glow, 0, 0, w, h);
  drawLand(lc, world, w, h, k, true);
  const mw = 180, mh = 68, mask = make(mw, mh), mc = mask.getContext("2d")!, px = mc.createImageData(mw, mh), sun = sunOver(ms);
  for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
    px.data[(y * mw + x) * 4 + 3] = 255 * daylight(((x + 0.5) / mw) * 360 - 180, NORTH - ((y + 0.5) / mh) * (NORTH - SOUTH), sun);
  }
  mc.putImageData(px, 0, 0);
  lc.globalCompositeOperation = "destination-in"; lc.imageSmoothingEnabled = true; lc.drawImage(mask, 0, 0, w, h);
  ctx.drawImage(lit, 0, 0);
  lit.width = lit.height = glow.width = glow.height = 0; // give the memory back now, not at the next collection

  for (const off of COPIES) {
    world.lines.forEach((l, i) => {
      ctx.strokeStyle = `rgba(124,196,255,${i % 2 ? 0.22 : 0.34})`; ctx.lineWidth = 0.9 * k; ctx.beginPath();
      ctx.moveTo((l.a[0] + off) * w, l.a[1] * h);
      ctx.quadraticCurveTo((l.c[0] + off) * w, l.c[1] * h, (l.b[0] + off) * w, l.b[1] * h); ctx.stroke();
    });
    for (const [name, lat, lon, label] of Object.values(CITIES)) {
      const [ux, uy] = toWorld(lon, lat), x = (ux + off) * w, y = uy * h, r = (label === "none" ? 1.7 : 2.4) * k;
      if (x < -160 * k || x > w + 160 * k) continue;
      const halo = ctx.createRadialGradient(x, y, 0, x, y, r * 5);
      halo.addColorStop(0, "rgba(124,196,255,0.6)"); halo.addColorStop(1, "rgba(124,196,255,0)");
      ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(x, y, r * 5, 0, 7); ctx.fill();
      ctx.fillStyle = "#dff0ff"; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
      if (label === "none") continue;
      ctx.font = `500 ${11 * k}px Geist, system-ui, sans-serif`; ctx.textAlign = label === "left" ? "right" : "left"; ctx.textBaseline = "middle";
      const tx = x + (label === "left" ? -9 : 9) * k;
      ctx.lineWidth = 3 * k; ctx.strokeStyle = "rgba(5,10,19,0.75)"; ctx.strokeText(name, tx, y + 0.5 * k);
      ctx.fillStyle = "rgba(214,232,252,0.92)"; ctx.fillText(name, tx, y + 0.5 * k);
    }
  }
}

export interface Streak { line: number; t: number; ms: number }
export const TAIL = 0.2, RING_MS = 900;

/** Move the streaks on by `dt`, and send a new one down any line whose wait is over. */
export function stepStreaks(streaks: Streak[], waits: number[], world: World, dt: number, rnd: () => number = Math.random): Streak[] {
  world.lines.forEach((l, i) => {
    waits[i] -= dt;
    if (waits[i] > 0) return;
    streaks.push({ line: i, t: 0, ms: (1500 + l.len * 6500) * (0.85 + rnd() * 0.3) });
    waits[i] = 2200 + rnd() * 3800;
  });
  for (const s of streaks) s.t += dt / s.ms;
  // kept past the end while the tail lands and the ring opens
  return streaks.filter((s) => s.t < 1 + TAIL + RING_MS / s.ms);
}

/** Where the map's left edge falls, in the same units as `ww`: 0 or a little to the left of the box. */
export const leftEdge = (shift: number, ww: number) => -(((shift % 1) + 1) % 1) * ww;

/** The streaks alone, on a clear canvas laid over the still map. All sizes in device pixels. */
export function drawStreaks(ctx: Ctx, world: World, streaks: Streak[], shift: number, view: { w: number; h: number; ww: number; wh: number; k: number }): void {
  const { w, h, ww, wh, k } = view, left = leftEdge(shift, ww), top = (h - wh) / 2;
  ctx.clearRect(0, 0, w, h);
  ctx.lineCap = "round";
  for (let x0 = left - ww; x0 < w + ww; x0 += ww) for (const s of streaks) {
    const l = world.lines[s.line], lo = x0 + Math.min(l.a[0], l.b[0]) * ww, hi = x0 + Math.max(l.a[0], l.b[0]) * ww;
    if (hi < 0 || lo > w) continue;
    const rgb = COLORS[s.line % COLORS.length], head = Math.min(1, s.t), tail = Math.max(0, s.t - TAIL), N = 14;
    const at = (t: number): Pt => { const p = pointOn(l, t); return [x0 + p[0] * ww, top + p[1] * wh]; };
    if (head > tail) {
      const from = at(tail), to = at(head), fade = ctx.createLinearGradient(from[0], from[1], to[0], to[1]);
      fade.addColorStop(0, `rgba(${rgb},0)`); fade.addColorStop(0.6, `rgba(${rgb},0.35)`); fade.addColorStop(1, `rgba(${rgb},1)`);
      ctx.strokeStyle = fade; ctx.lineWidth = 2 * k; ctx.beginPath(); ctx.moveTo(from[0], from[1]);
      for (let i = 1; i <= N; i++) { const p = at(tail + ((head - tail) * i) / N); ctx.lineTo(p[0], p[1]); }
      ctx.stroke();
    }
    const [x, y] = at(head);
    if (s.t < 1) {
      ctx.fillStyle = `rgba(${rgb},0.28)`; ctx.beginPath(); ctx.arc(x, y, 5.5 * k, 0, 7); ctx.fill();
      ctx.fillStyle = `rgba(${rgb},1)`; ctx.beginPath(); ctx.arc(x, y, 1.9 * k, 0, 7); ctx.fill();
    } else {
      const p = Math.min(1, ((s.t - 1) * s.ms) / RING_MS);
      ctx.strokeStyle = `rgba(${rgb},${(0.7 * (1 - p)).toFixed(3)})`; ctx.lineWidth = 1.3 * k;
      ctx.beginPath(); ctx.arc(x, y, (3 + 13 * p) * k, 0, 7); ctx.stroke();
    }
  }
}

/** The world's size in a box: as tall as the box, and never narrower than it. */
export const worldSize = (w: number, h: number) => { const ww = Math.max(w, h * ASPECT); return { ww: Math.round(ww), wh: Math.round(ww / ASPECT) }; };

/** Where the map starts. Wide screens put open Pacific under the words on the left, with New York and London to
 *  their right; narrow ones, where the words sit above the map, center on the Atlantic. `cssWidth` is in CSS pixels. */
export const startShift = (w: number, ww: number, cssWidth: number) => (180 + (cssWidth > 900 ? -88 : -38)) / 360 - w / ww / 2;

/** Sharpness of each layer, in device pixels per CSS pixel. The map is capped by memory (two copies, about 17 MB each at
 *  most); the soft streaks need less, and are the only part redrawn every frame. */
export const sharpness = (dpr: number, cw: number, ch: number) => {
  const most = Math.min(dpr || 1, 2); // the caller passes the site's own cap for the device
  return { map: Math.min(most, 3000 / worldSize(cw, ch).ww), streaks: Math.min(most, Math.max(1, Math.sqrt(900_000 / (cw * ch)))) };
};

export async function startMarketsEarth(canvas: HTMLCanvasElement): Promise<() => void> {
  const res = await fetch("/landing/world.json");
  if (!res.ok) throw new Error(`world outline: HTTP ${res.status}`);
  const world = buildWorld(await res.json() as WorldFile);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2D canvas");
  const make: MakeCanvas = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });
  // the map twice, side by side, so there is always a next one coming in from the right
  const belt = document.createElement("div"), maps = [make(1, 1), make(1, 1)];
  belt.className = "markets-belt"; belt.append(...maps); canvas.before(belt);
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  const waits = world.lines.map(() => Math.random() * 4000);
  let streaks: Streak[] = [], shift: number | null = null, litAt = 0, stop: (() => void) | null = null, seen = false;
  let view = { w: 0, h: 0, ww: 0, wh: 0, k: 1 }, css = { w: 0, h: 0, ww: 0 };

  const paint = () => {
    belt.style.transform = `translate3d(${leftEdge(shift ?? 0, css.ww).toFixed(2)}px,0,0)`;
    drawStreaks(ctx, world, calm.matches ? [] : streaks, shift ?? 0, view);
  };
  const light = () => {
    drawStill(maps[0], world, maps[0].width / css.ww, Date.now(), make);
    maps[1].getContext("2d")!.clearRect(0, 0, maps[1].width, maps[1].height);
    maps[1].getContext("2d")!.drawImage(maps[0], 0, 0);
    litAt = Date.now();
  };
  const size = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || (w === css.w && h === css.h)) return;
    const world1 = worldSize(w, h), k = sharpness(surfacePixelRatio(), w, h);
    css = { w, h, ww: world1.ww };
    view = { w: Math.round(w * k.streaks), h: Math.round(h * k.streaks), ww: world1.ww * k.streaks, wh: world1.wh * k.streaks, k: k.streaks };
    canvas.width = view.w; canvas.height = view.h;
    for (const m of maps) {
      m.width = Math.round(world1.ww * k.map); m.height = Math.round(world1.wh * k.map);
      m.style.width = `${world1.ww}px`; m.style.height = `${world1.wh}px`;
    }
    belt.style.top = `${(h - world1.wh) / 2}px`;
    shift ??= startShift(w, world1.ww, w);
    light(); paint();
  };
  const run = () => {
    stop?.(); stop = null;
    if (!seen || !css.w) return;
    if (Date.now() - litAt > LIGHT_MS) light();
    if (calm.matches) { paint(); return; }
    stop = frameCore().register((dt) => {
      shift = (shift ?? 0) + dt / TURN_MS;
      streaks = stepStreaks(streaks, waits, world, dt);
      if (Date.now() - litAt > LIGHT_MS) light();
      paint();
    });
  };
  const ro = new ResizeObserver(() => { const first = !css.w; size(); if (first) run(); });
  const io = new IntersectionObserver((es) => { seen = es[es.length - 1].isIntersecting; run(); });
  let gone = false;
  size(); ro.observe(canvas); io.observe(canvas); calm.addEventListener("change", run);
  // city names are drawn, so they are redrawn once the page's own typeface is in
  if (document.fonts?.status === "loading") document.fonts.ready.then(() => { if (css.w && !gone) { light(); paint(); } }).catch(() => { /* names stay in the fallback font */ });
  return () => { gone = true; stop?.(); stop = null; ro.disconnect(); io.disconnect(); calm.removeEventListener("change", run); belt.remove(); };
}
