/**
 * mapIcons.ts — runtime-generated SDF marker icons + type classification for
 * the /data map. All shapes are drawn once to small canvases and registered
 * with maplibre as SDF images, so per-feature `icon-color` and `icon-rotate`
 * work on the GPU (symbol layers = WebGL, viewport-culled — the DESIGN.md
 * performance budget's rendering path).
 *
 * Classification is honest-best-effort from free feed fields:
 *  - aircraft: ADS-B emitter category (A1..A7) + ICAO type designator
 *    prefixes (e.g. B738 -> jet, C172 -> piston, AT76 -> turboprop,
 *    EC35 -> helicopter). Unknown stays "unknown" with a generic mark.
 *  - vessels: AIS ship-type code ranges (60s passenger, 70s cargo,
 *    80s tanker, 30 fishing, 31/32/52 tug/pilot).
 */
import { kilotonnesWords } from "./units.ts";
import { tokenColor } from "./designTokens.ts";
import { surfacePixelRatio } from "./deviceTier.ts";
import { STATUS_MARK, statusIconName, type StatusMark } from "./assetStatus.ts";

export type AircraftClass = "jet" | "turboprop" | "piston" | "helicopter" | "unknown";
export type VesselClass = "tanker" | "cargo" | "passenger" | "fishing" | "tug" | "other";

const JET_PREFIX = /^(B7|A3|A2|A1[0-9]|E1|E2|CRJ|GLF|G[2-6]|C25|C5[0-9]|C68|FA|F2TH|F900|LJ|H25|BD|CL3|CL6|MD8|MD9|DC9|B73|B74|B75|B76|B77|B78)/;
const TURBOPROP_PREFIX = /^(AT4|AT7|DH8|PC12|TBM|B350|BE20|BE30|BE9|C208|D228|D328|E110|F50|SF34|SW[34]|C130|P180)/;
const PISTON_PREFIX = /^(C1[0-9]{2}|C2[0-9]{2}|P28|PA[0-9]|BE3[0-6]|BE5[0-9]|BE76|DA4|DA6|DV20|M20|SR2|RV[0-9]|GLST|LNC)/;
const HELI_PREFIX = /^(R22|R44|R66|EC[0-9]|H4[0-9]|H60|H64|H47|UH|AS[0-9]|AW[0-9]|B06|B407|B412|B429|S76|S92|MI[0-9]|KA[0-9])/;

/** Types the prefixes above get wrong or miss, by their exact code. Without this a missed type falls to its weight
 *  category, where every small jet is a "turboprop" (a Phenom 300 was, Chrome 2026-12-28) and a Vision Jet a "piston". */
const EXACT: [AircraftClass, string][] = [
  ["jet", "E50P E55P E35L E545 E550 E45X E75L E75S E390 BE40 MU30 PRM1 PC24 SF50 EA50 HDJT C700 C750 S550 GLEX GL5T GL6T GL7T GL8T " +
    "GALX ASTR G150 GA5C GA6C GA7C GA8C HA4T WW24 SBR1 J328 BCS1 BCS3 B37M B38M B39M B3XM B461 B462 B463 RJ1H RJ70 RJ85 F28 F70 F100 " +
    "SU95 C919 AJ27 A148 A158 AN72 DC10 DC85 DC86 DC87 MD11 L101 IL62 IL76 IL96 T154 T204 C17 C141 C5 C5M E3CF E3TF E6 P8 K35A K35E K35R " +
    "B1 B2 B52 F4 F5 F14 F15 F16 F18 F18H F18S F22 F35 T38 HAWK L39 EUFI RFAL TOR U2"],
  ["turboprop", "A400 AC80 AC90 AC95 AN12 AN22 AN24 AN26 AN28 AN30 AN32 AT3T AT5T AT6T AT8T B190 BE10 BE99 C2 C212 C27J C295 C30J C425 C441 CN35 " +
    "D28T DC3T DH2T DH3T DHC6 DHC7 E120 E121 E2 E314 EPIC F27 G159 IL18 JS31 JS32 JS41 KODI L410 M600 MU2 P3 P46T PAY1 PAY2 PAY3 PAY4 " +
    "PC21 PC6T PC7 PC9 SB20 SC7 SH33 SH36 STAR SW2 TEX2 TUCA Y12"],
  ["piston", "AA1 AA5 AC11 AEST AN2 BE17 BE18 BE19 BE23 BE24 BE60 BE77 BL8 C310 C320 C335 C336 C337 C340 C402 C404 C411 C414 C421 C72R C77R C82R C82S C82T " +
    "CC11 CC18 CH7A CH7B COL3 COL4 DA20 DC3 DC4 DC6 DHC2 DHC3 GA7 GA8 HUSK J3 J5 L4 NAVI P210 P32R P32T S22T T206 T210 TB20 TB21 TOBA"],
  ["helicopter", "A109 A119 A129 A139 A149 A169 A189 ALO2 ALO3 B105 B212 B222 B230 B427 B430 B47G B505 BK17 EH10 EN28 EN48 EXPL G2CA GAZL H269 " +
    "H500 H53 H53S LYNX NH90 PUMA S61 S64 TIGR"],
];
const EXACT_CLASS = new Map<string, AircraftClass>(EXACT.flatMap(([cls, codes]) => codes.split(" ").map((c) => [c, cls] as [string, AircraftClass])));

export function classifyAircraft(type?: string | null, category?: string | null): AircraftClass {
  const cat = String(category || "").toUpperCase();
  if (cat === "A7") return "helicopter";
  const t = String(type || "").toUpperCase();
  if (t) {
    const exact = EXACT_CLASS.get(t);
    if (exact) return exact;
    if (HELI_PREFIX.test(t)) return "helicopter";
    if (TURBOPROP_PREFIX.test(t)) return "turboprop";
    if (PISTON_PREFIX.test(t)) return "piston";
    if (JET_PREFIX.test(t)) return "jet";
  }
  if (cat === "A1") return "piston";       // light (<15.5k lb)
  if (cat === "A3" || cat === "A4" || cat === "A5") return "jet";
  if (cat === "A2") return "turboprop";    // small (~ regional)
  return "unknown";
}

export function classifyVessel(shiptype?: number | null): VesselClass {
  const s = shiptype ?? -1;
  if (s >= 80 && s <= 89) return "tanker";
  if (s >= 70 && s <= 79) return "cargo";
  if (s >= 60 && s <= 69) return "passenger";
  if (s === 30) return "fishing";
  if (s === 31 || s === 32 || s === 52) return "tug";
  return "other";
}

export const VESSEL_CLASS_LABEL: Record<VesselClass, string> = {
  tanker: "Tanker", cargo: "Cargo", passenger: "Passenger",
  fishing: "Fishing", tug: "Tug/Pilot", other: "Vessel",
};

export const AIRCRAFT_CLASS_LABEL: Record<AircraftClass, string> = {
  jet: "Jet", turboprop: "Turboprop", piston: "Light piston",
  helicopter: "Helicopter", unknown: "Aircraft",
};

// ── SDF shape drawing ────────────────────────────────────────────────────────
// White shapes on transparent, registered with {sdf:true} so maplibre tints
// them per-feature via icon-color. All point "up" (north); icon-rotate turns
// them to heading.
//
// ICON_CANVAS_2D (map speed, 2026-11-19): every icon canvas exists only to be
// READ BACK (getImageData for maplibre, toDataURL for the legend). Chrome
// backs a default 2D canvas with the GPU, so each read-back is a synchronous
// round trip to the GPU process — one per shape, issued in the same frames in
// which the map is creating its WebGL context and compiling its shaders, so
// they queue behind that work. Measured on the load trace: registerIcons was
// one 1.0-1.2 s main-thread task and the open legend's first render another
// (150 canvases: 803 ms GPU-backed vs 8 ms CPU-backed on the same machine).
// `willReadFrequently` is the platform's switch for exactly this case: the
// canvas is rasterized in software and a read-back is a memory copy.
export const ICON_CANVAS_2D: CanvasRenderingContext2DSettings = { willReadFrequently: true };

// REAL DISTANCE FIELDS (symbols that look like what they are, 2026-12-28): a shape is
// drawn on the 40-unit grid at ICON_SCALE pixels per unit, then turned into a true signed
// distance field (toDistanceField). Before, the plain mask was registered as if it were
// one: maplibre read its antialiased rim as the whole field, so edges came out jagged on
// phones and the dark outline nearly every layer asks for (icon-halo-width) never drew.
/** pixels per grid unit; registerIcons passes it as maplibre's pixelRatio, so sizes on the map are unchanged */
export const ICON_SCALE = 1.5;
type Painter = (ctx: CanvasRenderingContext2D, s: number) => void;
function draw(size: number, fn: Painter, scale = ICON_SCALE): ImageData {
  const c = document.createElement("canvas");
  c.width = c.height = Math.round(size * scale);
  const ctx = c.getContext("2d", ICON_CANVAS_2D)!;
  ctx.scale(scale, scale);
  ctx.fillStyle = "#fff";
  ctx.strokeStyle = "#fff";
  fn(ctx, size);
  return ctx.getImageData(0, 0, c.width, c.height);
}

// The drawing words every shape below uses. A path is written like an SVG path on the
// 40-unit grid (absolute commands only): M L H V Q C Z (or z), plus O cx cy r (circle),
// E cx cy rx ry (ellipse) and R x y w h (rectangle).
const PATH_ARGS: Record<string, number> = { M: 2, L: 2, H: 1, V: 1, Q: 4, C: 6, Z: 0, z: 0, O: 3, E: 4, R: 4 };
export function tracePath(ctx: CanvasRenderingContext2D, d: string): void {
  let x = 0, y = 0;
  ctx.beginPath();
  for (const [, cmd, rest] of d.matchAll(/([A-Zz])([^A-Zz]*)/g)) {
    const n = (rest.match(/-?\d*\.?\d+/g) || []).map(Number), k = PATH_ARGS[cmd];
    if (k === undefined || (k ? !n.length || n.length % k : n.length)) throw new Error(`bad icon path: ${cmd}${rest}`);
    if (!k) ctx.closePath();
    for (let i = 0; i < n.length; i += k) {
      const a = n.slice(i, i + k);
      if (cmd === "M" && i === 0) ctx.moveTo(x = a[0], y = a[1]);
      else if (cmd === "M" || cmd === "L") ctx.lineTo(x = a[0], y = a[1]);
      else if (cmd === "H") ctx.lineTo(x = a[0], y);
      else if (cmd === "V") ctx.lineTo(x, y = a[0]);
      else if (cmd === "Q") ctx.quadraticCurveTo(a[0], a[1], x = a[2], y = a[3]);
      else if (cmd === "C") ctx.bezierCurveTo(a[0], a[1], a[2], a[3], x = a[4], y = a[5]);
      else if (cmd === "R") ctx.rect(a[0], a[1], a[2], a[3]);
      else { ctx.moveTo(a[0] + a[2], a[1]); ctx.ellipse(a[0], a[1], a[2], a[3] ?? a[2], 0, 0, Math.PI * 2); }
    }
  }
}
/** fill each path */
function fill(ctx: CanvasRenderingContext2D, ...paths: string[]): void {
  for (const d of paths) { tracePath(ctx, d); ctx.fill(); }
}
/** stroke each path, round ends and corners */
function line(ctx: CanvasRenderingContext2D, w: number, ...paths: string[]): void {
  ctx.lineWidth = w; ctx.lineCap = ctx.lineJoin = "round";
  for (const d of paths) { tracePath(ctx, d); ctx.stroke(); }
}
/** the same two, cutting out of what is drawn: the layer's dark outline fills a cut, so it reads as a drawn detail */
function erase(ctx: CanvasRenderingContext2D, fn: () => void): void {
  ctx.globalCompositeOperation = "destination-out"; fn(); ctx.globalCompositeOperation = "source-over";
}
function cut(ctx: CanvasRenderingContext2D, ...paths: string[]): void { erase(ctx, () => fill(ctx, ...paths)); }
function cutLine(ctx: CanvasRenderingContext2D, w: number, ...paths: string[]): void { erase(ctx, () => line(ctx, w, ...paths)); }
/** the family's water: a rolling line from x0 to x1 (crests every 11 units) */
function wave(ctx: CanvasRenderingContext2D, y: number, x0 = 3, x1 = 37, w = 3, amp = 2): void {
  let d = `M${x0} ${y}`;
  for (let x = x0 + 1; x <= x1; x++) d += `L${x} ${y - Math.sin(((x - x0) * 2 * Math.PI) / 11) * amp}`;
  line(ctx, w, d);
}

/** Coverage mask -> signed distance field in maplibre's encoding (alpha 0.75 on the edge,
 *  1/8 per icon pixel, solid inside), by the exact Euclidean distance transform; the
 *  antialiased rim places the edge between pixels. */
const FAR = 1e20;
export function toDistanceField(img: ImageData, scale = ICON_SCALE): ImageData {
  const w = img.width, h = img.height, d = img.data, n = w * h, m = Math.max(w, h);
  const out = new Float64Array(n), inn = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const a = d[i * 4 + 3] / 255, e = 0.5 - a;
    out[i] = a >= 1 ? 0 : a <= 0 ? FAR : e > 0 ? e * e : 0;
    inn[i] = a >= 1 ? FAR : a <= 0 ? 0 : e < 0 ? e * e : 0;
  }
  const f = new Float64Array(m), v = new Uint16Array(m), z = new Float64Array(m + 1);
  const pass = (g: Float64Array, off: number, step: number, len: number) => {
    let k = 0; v[0] = 0; z[0] = -FAR; z[1] = FAR; f[0] = g[off];
    for (let q = 1; q < len; q++) {
      f[q] = g[off + q * step];
      let s: number;
      do { const r = v[k]; s = (f[q] - f[r] + q * q - r * r) / (q - r) / 2; } while (s <= z[k] && --k > -1);
      v[++k] = q; z[k] = s; z[k + 1] = FAR;
    }
    for (let q = 0, j = 0; q < len; q++) {
      while (z[j + 1] < q) j++;
      const r = v[j]; g[off + q * step] = f[r] + (q - r) * (q - r);
    }
  };
  for (const g of [out, inn]) {
    for (let x = 0; x < w; x++) pass(g, x, w, h);
    for (let y = 0; y < h; y++) pass(g, y * w, 1, w);
  }
  for (let i = 0; i < n; i++) {
    const dist = (Math.sqrt(out[i]) - Math.sqrt(inn[i])) / scale; // grid units, + outside
    d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = 255;
    d[i * 4 + 3] = Math.round(255 * Math.max(0, Math.min(1, 0.75 - dist / 8)));
  }
  return img;
}

// ── cameras (2026-12-16, lib/cameras.ts): shared painters so the legend's
// combined glyph is the map's two shapes, pixel for pixel ──
function paintCamera(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "R9 19 22 18", "M14 20L10 8.6L30 8.6L26 20Z");
  cutLine(ctx, 1.9, "M13.6 17.4L26.4 17.4");
  cut(ctx, "O20 27.4 5.4");
  fill(ctx, "O20 27.4 2.8");
}
function paintCameraArrow(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "M20 0.4L25.6 6.6L14.4 6.6Z");
}

// ── license plate readers (2026-12-25, lib/plateReaders.ts): a plate with a line of characters cut out ──
function paintPlate(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "M4.6 14L35.4 14Q38 14 38 16.6L38 32.4Q38 35 35.4 35L4.6 35Q2 35 2 32.4L2 16.6Q2 14 4.6 14Z");
  cut(ctx, "M10.4 19.6L13 19.6L16.4 31L13.6 31L12.8 28.6L10.6 28.6L9.8 31L7 31Z", "R18 19.6 5.4 11.4", "R25.6 19.6 7 2.6", "M29.6 21L32.6 21L29.2 31L26.2 31Z");
  fill(ctx, "R20 24 1.6 2.4");
}

// ── motifs several shapes share, so the family stays one hand ──
/** draw fn's 40-unit picture scaled by k with its origin at (x, y) */
function at(ctx: CanvasRenderingContext2D, x: number, y: number, k: number, fn: () => void): void {
  ctx.save(); ctx.translate(x, y); ctx.scale(k, k); fn(); ctx.restore();
}
/** a flame, tongues leaning, with a hollow core */
function flame(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "M21 2C21.5 9 32 13.5 32 25C32 32.5 27 37 20 37C13 37 8 32.5 8 25.5C8 19.5 11.5 16.5 12 10.5C15 12.5 16.5 15 16.8 18C20 14 21.8 8 21 2Z");
  cut(ctx, "M20.5 33.5C17 33.5 14.8 31.2 14.8 28.4C14.8 25 18.6 23.6 19.4 19.5C22.8 21.8 26 25 26 28.6C26 31.6 23.8 33.5 20.5 33.5Z");
}
/** a cloud whose flat underside sits at y = 21 */
function cloud(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "O10.5 14.5 6.5", "O19.5 10.5 8", "O29 14 7", "R10 13 20 8");
}
/** the radiation trefoil: three blades round a hub */
function trefoil(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number): void {
  for (let i = 0; i < 3; i++) {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / 3 + Math.PI / 3;
    ctx.beginPath();
    ctx.arc(cx, cy, r, a - Math.PI / 6, a + Math.PI / 6);
    ctx.arc(cx, cy, r * 0.34, a + Math.PI / 6, a - Math.PI / 6, true);
    ctx.closePath(); ctx.fill();
  }
  fill(ctx, `O${cx} ${cy} ${r * 0.2}`);
}
/** a wind turbine: tapered tower from the hub (x, y) down to y1, three broad-rooted blades of length r */
function turbine(ctx: CanvasRenderingContext2D, x: number, y: number, y1: number, r: number, turn = 0.35): void {
  fill(ctx, `M${x - 1.3} ${y}L${x + 1.3} ${y}L${x + 2.4} ${y1}L${x - 2.4} ${y1}z`);
  for (let i = 0; i < 3; i++) {
    ctx.save(); ctx.translate(x, y); ctx.rotate(turn + (i * 2 * Math.PI) / 3);
    cut(ctx, `M-1.6 -3L3.6 -5L2 ${-r - 1}L-1.8 ${-r - 1}z`);
    fill(ctx, `M-1 0L-1 ${-r}L0.6 ${-r}L2.9 ${-r * 0.32}L1.6 0Z`);
    ctx.restore();
  }
  fill(ctx, `O${x} ${y} 2.6`);
}
/** a heap of broken coal or ore standing on y = 36, x from 5 to 35 */
function heap(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "M4 36L8 28L12 27L14 21L19 19.5L23 21.5L26 20.5L29 26L33 28.5L36 36Z");
  cutLine(ctx, 1.9, "M12.5 31.5L16 28L15 25.5", "M21 32L23.5 27.5L20.5 24.5", "M27 26.5L29 31");
}
/** a hull seen from above, bow up: half-width b, bow at y0, square stern at y1 */
function hull(ctx: CanvasRenderingContext2D, b: number, y0: number, y1: number, shoulder: number): void {
  fill(ctx, `M20 ${y0}Q${20 + b * 0.95} ${y0 + shoulder * 0.45} ${20 + b} ${y0 + shoulder}L${20 + b} ${y1 - 2}Q${20 + b} ${y1} ${20 + b - 2} ${y1}L${20 - b + 2} ${y1}Q${20 - b} ${y1} ${20 - b} ${y1 - 2}L${20 - b} ${y0 + shoulder}Q${20 - b * 0.95} ${y0 + shoulder * 0.45} 20 ${y0}z`);
}
/** the drilling derrick: a braced tower narrowing to its crown, feet on y1 */
function derrick(ctx: CanvasRenderingContext2D, y1: number, open = false): void {
  const h = y1 - 3;
  if (!open) fill(ctx, `M17.5 3L22.5 3L30 ${y1}L10 ${y1}z`);
  if (open) { line(ctx, 2.8, `M18.6 4.4L11.5 ${y1 - 1.4}L28.5 ${y1 - 1.4}L21.4 4.4Z`); return; }
  cut(ctx, `M20 ${3 + h * 0.2}L22 ${3 + h * 0.36}L18 ${3 + h * 0.36}z`, `M18 ${3 + h * 0.47}L22 ${3 + h * 0.47}L20 ${3 + h * 0.62}z`,
    `M20 ${3 + h * 0.67}L25.2 ${y1}L14.8 ${y1}z`);
}
/** radio waves leaving a mast top at (20, y) to both sides */
function radio(ctx: CanvasRenderingContext2D, y: number, r = 8, x = 20): void {
  for (const k of [r, r + 5.5]) for (const a of [0, Math.PI]) {
    ctx.lineWidth = 2.6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.arc(x, y, k, a - 0.62, a + 0.62); ctx.stroke();
  }
}
/** the mushroom cloud of a surface burst, stem foot at y = 33 */
function mushroom(ctx: CanvasRenderingContext2D): void {
  fill(ctx, "O11 13 6.5", "O20 9.5 7", "O29 13 6.5", "R10 11 20 8.5", "M16 18L24 18Q23 26 28.5 33L11.5 33Q17 26 16 18Z");
  cutLine(ctx, 1.9, "M13.5 20.8Q20 23.6 26.5 20.8");
}

// ── historic infrastructure events (2026-12-28, lib/infraEvents.ts) ──
function paintInfraBurst(ctx: CanvasRenderingContext2D, s: number, filled: boolean): void {
  const m = s / 2;
  ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath(); ctx.moveTo(2.5, m + 9); ctx.lineTo(m - 7, m + 9); ctx.stroke();      // the line, left piece
  ctx.beginPath(); ctx.moveTo(m + 7, m + 9); ctx.lineTo(s - 2.5, m + 9); ctx.stroke();  // right piece: severed
  ctx.beginPath();                                                                        // the burst above the gap
  for (let i = 0; i < 16; i++) {
    const r = i % 2 === 0 ? 15 : 9.4, a = -Math.PI / 2 + (i * Math.PI) / 8;
    const x = m + r * Math.cos(a), y = m - 3 + r * Math.sin(a);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  if (filled) ctx.fill(); else { ctx.lineWidth = 2.6; ctx.stroke(); }
  // an exclamation mark: "something happened here", told apart from the nuclear tests' bursts
  const mark = filled ? cutLine : line;
  mark(ctx, 3.2, "M20 10.4L20 17"); mark(ctx, 3.6, "M20 23L20 23.1");
}

const S = 40; // px canvas; rendered ~0.45 scale on map

// ── UNDERWATER SENSORS are badges (Mike, 2026-12-28: "the way they are displayed on the map it hard to distinguish"):
// a solid plate in the kind's colour with one dark picture cut out of it. Ships are hulls, buoys stand on the water and
// space junk is points, so a plate can only be a sensor. Round plates drift in the water, square ones stay in one place.
const ROUND = "O20 20 18", SQUARE = "M8 2L32 2Q38 2 38 8L38 32Q38 38 32 38L8 38Q2 38 2 32L2 8Q2 2 8 2Z";
function badge(plate: string, picture: (ctx: CanvasRenderingContext2D) => void): ImageData {
  return draw(S, (ctx) => { fill(ctx, plate); ctx.save(); erase(ctx, () => picture(ctx)); ctx.restore(); });
}

const shapes: Record<string, () => ImageData> = {
  // swept-wing jet silhouette
  "vt-jet": () => draw(S, (ctx) => {
    fill(ctx, "M20 2.5Q22.6 5.5 22.6 10L22.6 14.5L37 24L37 27.2L22.6 22.6L22 31L27 34.8L27 37.2L20 35.4L13 37.2L13 34.8L18 31L17.4 22.6L3 27.2L3 24L17.4 14.5L17.4 10Q17.4 5.5 20 2.5Z",
          "R27.6 15.6 3.2 5", "R9.2 15.6 3.2 5");
  }),
  // straight-wing prop
  "vt-prop": () => draw(S, (ctx) => {
    fill(ctx, "M20 5Q22.8 7 22.8 11L22.8 13.5L37 14.6L37 19.4L22.8 20.6L21.6 30L28 31.4L28 35.2L20 36.6L12 35.2L12 31.4L18.4 30L17.2 20.6L3 19.4L3 14.6L17.2 13.5L17.2 11Q17.2 7 20 5Z");
    line(ctx, 2.4, "M14 4.2L26 4.2");
  }),
  // helicopter: fuselage + rotor cross
  "vt-heli": () => draw(S, (ctx) => {
    line(ctx, 2.6, "M6 5L34 31", "M34 5L6 31");
    cut(ctx, "E20 18 7 10.5");
    fill(ctx, "E20 18 5.2 8.6", "M18.6 24L21.4 24L21 36L19 36Z", "R15 33.4 10 3");
  }),
  // generic aircraft (unknown)
  "vt-plane": () => draw(S, (ctx) => {
    fill(ctx, "M20 3.5Q23 6.5 23 11L23 14L36 19.5L36 24L23 22L22 30L27 33L27 36L20 34.8L13 36L13 33L18 30L17 22L4 24L4 19.5L17 14L17 11Q17 6.5 20 3.5Z");
  }),
  // vessels: pointed-bow hull silhouettes at different aspect ratios
  "vt-tanker": () => draw(S, (ctx) => {
    hull(ctx, 7.2, 2.5, 37.5, 9);
    cutLine(ctx, 2, "M20 11L20 26", "M16.2 18.5L23.8 18.5");
    cut(ctx, "R14.6 28.2 10.8 2.2");
  }),
  "vt-cargo": () => draw(S, (ctx) => {
    hull(ctx, 7.2, 2.5, 37.5, 9);
    cut(ctx, "R15 12 4.2 4.4", "R20.8 12 4.2 4.4", "R15 18.2 4.2 4.4", "R20.8 18.2 4.2 4.4", "R15 24.4 4.2 4.4", "R20.8 24.4 4.2 4.4");
  }),
  "vt-passenger": () => draw(S, (ctx) => {
    hull(ctx, 8, 2.5, 37.5, 11);
    cutLine(ctx, 2, "M15.2 33L15.2 15Q16 11.5 20 9.5Q24 11.5 24.8 15L24.8 33Z");
    cut(ctx, "O20 18 2.2", "O20 26 2.2");
  }),
  "vt-boat": () => draw(S, (ctx) => {
    hull(ctx, 6, 7, 33, 10);
    cut(ctx, "R16.6 19 6.8 6.6");
  }),
  // ── strategic-site category silhouettes (upright, never rotated) ──
  // port: anchor — ring, shank, stock, curved flukes
  "vt-port": () => draw(S, (ctx) => {
    line(ctx, 3.2, "O20 7 3.4", "M20 11L20 35", "M12.5 15.5L27.5 15.5");
    line(ctx, 4, "M6.5 25Q8 35.6 20 35.6Q32 35.6 33.5 25");
    fill(ctx, "M3 28.5L6.4 20.5L12 27Z", "M37 28.5L33.6 20.5L28 27Z");
  }),
  // tank farm: cylinder cluster — three tank tops seen from above
  "vt-tank": () => draw(S, (ctx) => {
    fill(ctx, "E27.5 9.5 8.5 3.6", "R19 9.5 17 22");
    cut(ctx, "E14 16.5 12.8 5.8", "R1.2 16.5 25.6 22");
    fill(ctx, "E14 17 11 4.4", "R3 17 22 18", "R25 31 11 4");
    cutLine(ctx, 2, "M3.4 18.6Q14 25.4 24.6 18.6");
  }),
  // steel mill: factory — building block, sawtooth roof, chimney
  "vt-mill": () => draw(S, (ctx) => {
    fill(ctx, "M3 36L3 22L11 16L11 22L19 16L19 22L27 16L27 22L37 22L37 36Z", "M29.5 4L35 4L36 23L28.5 23Z");
    cut(ctx, "M9 26L20 26L20 28.4L16 28.4L16 31L20 31L20 33.4L9 33.4L9 31L13 31L13 28.4L9 28.4Z", "R25 26 3 7.4", "R30.5 26 3 7.4");
    fill(ctx, "O25.5 6 3", "O20 4.8 2");
  }),
  // ── power-plant fuel silhouettes (upright) ──
  // nuclear: atom — nucleus + two crossed orbital ellipses
  "vt-nuclear": () => draw(S, (ctx) => {
    fill(ctx, "M9 14L31 14Q26.5 22.5 31.5 36.5L8.5 36.5Q13.5 22.5 9 14Z", "O14.5 8 4", "O20.5 6 4.4", "O26 8.4 3.4");
    cut(ctx, "R7 11.4 26 2.6");
    erase(ctx, () => trefoil(ctx, 20, 26.6, 7));
  }),
  // coal: mound of lumps
  "vt-coal": () => draw(S, (ctx) => {
    fill(ctx, "R3 25 34 11.5", "M8 12L13.6 12L14.6 26L7 26Z", "M20.4 12L26 12L27 26L19.4 26Z");
    fill(ctx, "O13.5 7 2.8", "O18 5 2.6", "O26.4 7 2.8", "O31.4 5 3.2");
    cut(ctx, "M7 34L10 29.5L13 31L15.5 28.5L19 31L22 29L25 31.2L28 28.8L33 34Z");
  }),
  // gas: flame
  "vt-gas": () => draw(S, (ctx) => {
    at(ctx, 4.4, -0.4, 0.78, () => flame(ctx));
    fill(ctx, "R6 31.4 28 5.6");
    cut(ctx, "R11 33.2 4 2", "R18 33.2 4 2", "R25 33.2 4 2");
  }),
  // oil: derrick — narrow A-frame tower
  "vt-oil": () => draw(S, (ctx) => {
    fill(ctx, "E20 7 12 4", "R8 7 24 26", "E20 33 12 4");
    cutLine(ctx, 1.9, "M8 9.5Q20 15 32 9.5", "M8 31Q20 36.5 32 31");
    cut(ctx, "M20 14.5C22 18.5 25.6 20.8 25.6 24.6C25.6 27.8 23.2 30 20 30C16.8 30 14.4 27.8 14.4 24.6C14.4 20.8 18 18.5 20 14.5Z");
  }),
  // hydro: water drop
  "vt-hydro": () => draw(S, (ctx) => {
    fill(ctx, "M20 2.5C23.5 9.5 33 15.5 33 24.6C33 32 27.4 37.2 20 37.2C12.6 37.2 7 32 7 24.6C7 15.5 16.5 9.5 20 2.5Z");
    cut(ctx, "M23.5 12.5L13.5 25.4L18.8 25.4L16.5 34L26.6 21.4L21.2 21.4Z");
  }),
  // wind: turbine — mast + three blades
  "vt-wind": () => draw(S, (ctx) => {
    turbine(ctx, 28.5, 16, 36, 10, 0.9);
    turbine(ctx, 13, 14, 36.5, 12, 0.2);
    fill(ctx, "R3 35 34 2.2");
  }),
  // ── individual wind turbines (2026-12-16, lib/windTurbines.ts; USWTDB). Distinct from the
  // wind PLANT glyph above: a slender tapered tower on a foundation pad, long thin blades,
  // hub high in the frame. One glyph per drawn kind. ──
  // onshore turbine, location confirmed in imagery
  "vt-wind-turbine": () => draw(S, (ctx) => {
    turbine(ctx, 20, 16, 35.5, 13.5, 0.35);
    fill(ctx, "R13 34.4 14 3");
  }),
  // offshore turbine: the same turbine standing on a monopile above two wave lines
  "vt-wind-turbine-offshore": () => draw(S, (ctx) => {
    turbine(ctx, 20, 13.5, 30, 11.8, 0.35);
    fill(ctx, "R14.5 26.5 11 3.2");
    wave(ctx, 34, 3, 37, 3.2, 2);
  }),
  // location NOT confirmed in imagery (USWTDB t_conf_loc 1-2): the turbine drawn in OUTLINE only,
  // so it never reads as a seen, standing machine
  "vt-wind-turbine-unconfirmed": () => draw(S, (ctx) => {
    line(ctx, 1.9, "M18.8 19L16.8 35.4L23.2 35.4L21.2 19");
    line(ctx, 1.9, "O20 15 2.6");
    ctx.setLineDash([2.6, 3.4]);
    for (let i = 0; i < 3; i++) { ctx.save(); ctx.translate(20, 15); ctx.rotate(0.35 + (i * 2 * Math.PI) / 3); line(ctx, 2.6, "M0 -4.5L0 -13"); ctx.restore(); }
    ctx.setLineDash([]);
  }),
  // solar: sun — disc + rays
  "vt-solar": () => draw(S, (ctx) => {
    fill(ctx, "O29.5 9 4.6");
    line(ctx, 2.4, "M29.5 2L29.5 1.8", "M36.6 9L36.8 9", "M22.4 9L22.2 9", "M24.4 3.9L24.2 3.7", "M34.6 3.9L34.8 3.7", "M34.8 14.2L35 14.4");
    cut(ctx, "M6 12.2L27.6 12.2L37 33.8L-1 33.8Z");
    fill(ctx, "M9 14.5L26 14.5L33.4 31.5L3 31.5Z", "R16 31 4.4 6", "R11 34.6 14.4 2.6");
    cutLine(ctx, 1.8, "M6.6 22.6L29.4 22.6", "M15 14.5L12.8 31.5", "M20.4 14.5L23.4 31.5");
  }),
  // other/unknown power: lightning bolt
  "vt-power": () => draw(S, (ctx) => {
    fill(ctx, "M24.5 2.5L7.5 22.5L17.5 22.5L14 37.5L32.5 15.5L21.8 15.5Z");
  }),
  // ── lightning (2026-12-16, lib/lightning.ts) ──
  // GLM lightning flash: a cloud with a bolt dropping out of it — reads as
  // weather lightning, distinct from vt-power's bare bolt (a power plant)
  "vt-lightning": () => draw(S, (ctx) => {
    cloud(ctx);
    cut(ctx, "M20.5 14L10.5 27.6L15.8 27.6L12 39L29.6 21.6L23.6 21.6L27 14Z");
    fill(ctx, "M22 16L13.6 26.4L18.8 26.4L15 37.6L27.6 22.6L21.8 22.6L25.4 16Z");
  }),
  // cable section end (submarine cables, 2026-12-07): a short cable stub that
  // stops at a bar, then three dots — "the mapped section ends here; the cable
  // continues, its route is not in our source". Deliberately not a terminus or
  // landing glyph: nothing about it says the cable itself ends.
  "vt-cable-break": () => draw(S, (ctx) => {
    fill(ctx, "R2.5 15.6 14 8.8");
    cutLine(ctx, 1.9, "M6 20L14 20");
    line(ctx, 3, "M19 10L19 30");
    fill(ctx, "O25 20 2.5", "O30.8 20 2.1", "O36 20 1.7");
  }),
  // historic infrastructure event (2026-12-28, lib/infraEvents.ts, map work order
  // Part 5): an eight-point burst over a severed line — a thing that was hit, not
  // a site that exists. Filled = a position an authority published; outlined
  // (-area) = the place or sea area the reports name, never the damage position.
  "vt-infra-event": () => draw(S, (ctx, s) => paintInfraBurst(ctx, s, true)),
  "vt-infra-event-area": () => draw(S, (ctx, s) => paintInfraBurst(ctx, s, false)),
  // cable landing station (submarine cables, 2026-12-15): a station house on the
  // shore line with the cable dropping from it into a wave — a place where cables
  // come ashore, never a cable end or a fault
  "vt-cable-landing": () => draw(S, (ctx) => {
    fill(ctx, "M2.5 15L12.5 5.5L22.5 15L19.8 15L19.8 25.5L5.2 25.5L5.2 15Z");
    cut(ctx, "R10.3 17.6 4.4 8");
    line(ctx, 3.2, "M19.8 21.8Q28.5 21.8 28.5 29L28.5 31");
    wave(ctx, 34, 3, 37, 3.2, 2);
  }),
  // ── ocean sensors (2026-12-15, lib/oceanSensors.ts): one glyph per instrument kind ──
  // Argo float: an upright cylinder with an antenna (the instrument as it surfaces)
  "vt-argo-float": () => badge(ROUND, (ctx) => {            // hangs under the surface, antenna out of the water
    wave(ctx, 13.4, 4.6, 35.4, 2.6, 1.5);
    line(ctx, 3, "M20 14L20 6.4");
    fill(ctx, "M15 20.4L25 20.4L25 29.6Q25 34.4 20 34.4Q15 34.4 15 29.6Z", "R17.6 16 4.8 5");
  }),
  "vt-glider": () => badge(ROUND, (ctx) => {                // a winged torpedo diving below the surface
    wave(ctx, 10.4, 6.6, 33.4, 2.6, 1.4);
    ctx.translate(20, 23.4); ctx.rotate(0.42); ctx.scale(0.92, 0.92);
    fill(ctx, "M-12 -3.2L8 -3.2Q14 -2.6 14 0Q14 2.6 8 3.2L-12 3.2Z", "M-3 -2L4 -2L-4.4 -9.4L-8.4 -9.4Z", "M-3 2L4 2L-4.4 9.4L-8.4 9.4Z");
  }),
  "vt-seafloor-pressure": () => badge(SQUARE, (ctx) => {    // tsunami station: the breaking wave it warns of
    fill(ctx, "M6 31.6Q10 13.6 23 8.4Q33 6.6 34 15.4Q30.4 12 26.4 14.4Q21.4 18 25.4 24.4Q28.4 28.6 34 28.6L34 31.6Z");
  }),
  "vt-hydrophone": () => badge(SQUARE, (ctx) => {           // an underwater microphone with sound on both sides
    fill(ctx, "M17 14.4Q17 11.4 20 11.4Q23 11.4 23 14.4L23 25.6Q23 28.6 20 28.6Q17 28.6 17 25.6Z");
    for (const r of [8.4, 14]) for (const a of [0, Math.PI]) { ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath(); ctx.arc(20, 20, r, a - 0.7, a + 0.7); ctx.stroke(); }
  }),
  "vt-observatory-node": () => badge(SQUARE, (ctx) => {     // an instrument frame on the sea floor and its cable
    line(ctx, 3.2, "M12.6 9L27.4 9L27.4 20L12.6 20Z", "M13 20.4L9 31.6", "M27 20.4L31 31.6", "M20 21L20 27.4Q20 31.6 24 31.6");
    fill(ctx, "O20 14.5 2.8");
  }),
  "vt-mooring": () => badge(SQUARE, (ctx) => line(ctx, 3, "O20 9.6 3", "M20 13L20 32", "M14 17.6L26 17.6", "M8.6 23.4Q9.8 32 20 32Q30.2 32 31.4 23.4")), // an anchor
  "vt-sosus-station": () => badge(SQUARE, (ctx) => {        // a shore house listening
    fill(ctx, "M6.4 21.4L14.6 13.4L22.8 21.4L20.6 21.4L20.6 31.4L8.6 31.4L8.6 21.4Z");
    for (const r of [6, 12]) { ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath(); ctx.arc(21, 14, r, -0.75, 0.75); ctx.stroke(); }
  }),
  "vt-cable-fault": () => draw(S, (ctx) => {
    line(ctx, 2.6, "O20 20 16.4");
    fill(ctx, "M4.6 17L13 17L15.6 19.4L12.4 21L14.6 23L4.6 23Z", "M35.4 17L27 17L24.4 19.4L27.6 21L25.4 23L35.4 23Z");
    line(ctx, 2.4, "M21.6 8.6L18 16.4L22 20L18 24L20.6 31.4");
  }),
  // a cable ship (2026-12-08, lib/cableShips.ts): a hull seen from above with a
  // cable drum amidships; points up (icon-rotate = course over ground)
  "vt-cable-ship": () => draw(S, (ctx) => {
    hull(ctx, 8.6, 2.5, 34, 10);
    cut(ctx, "O20 20.6 6.4");
    line(ctx, 2.2, "O20 20.6 3.4");
    line(ctx, 2.6, "M20 31L20 38.4");
  }),
  // offshore oil and gas installations (2026-12-07, lib/offshorePlatforms.ts):
  // one silhouette per STRUCTURE TYPE as the source codes it; colour carries status.
  // fixed platform: a deck on splayed jacket legs with a cross-brace
  "vt-plat-fixed": () => draw(S, (ctx) => {
    fill(ctx, "R5 14 30 5", "M10.6 3L14.6 3L18 14.4L7.2 14.4Z", "R22 9 10 5.4");
    line(ctx, 3, "M10 19L6.6 36", "M30 19L33.4 36");
    line(ctx, 2.2, "M10 21L32.6 33", "M30 21L7.4 33");
    line(ctx, 2.4, "M32 9L36 4");
    cut(ctx, "M12.6 6.6L14.2 11.6L11 11.6Z");
  }),
  // floating production unit: a hull riding a wave line, with a deckhouse
  "vt-plat-floating": () => draw(S, (ctx) => {
    fill(ctx, "M2.6 18.6L37.4 18.6L33 29.4L8 29.4Z", "R27.4 9 6 10", "M10.4 5L13.6 5L16.4 19L7.6 19Z", "R18.6 13 6.6 6");
    cut(ctx, "M12 8.6L13.6 15.6L10.4 15.6Z");
    wave(ctx, 34.4, 3, 37, 3, 1.9);
  }),
  // subsea template: a frame on the seabed line, two wellheads standing up from it
  "vt-plat-subsea": () => draw(S, (ctx) => {
    wave(ctx, 5.6, 3, 37, 2.6, 1.7);
    fill(ctx, "R3 33 34 3.6", "R16.8 13.6 6.4 20", "R10 18 20 4.6", "R12.6 26 14.8 4.6", "O10 20.3 3.4", "O30 20.3 3.4", "R14 11.8 12 3.6");
    cut(ctx, "O20 20.3 1.7", "O20 28.3 1.7");
  }),
  // loading buoy: a round buoy with a mast, on a wave line
  "vt-plat-loading": () => draw(S, (ctx) => {
    fill(ctx, "M9 21.6L31 21.6L28 30.4L12 30.4Z", "M17.4 8L22.6 8L25 22L15 22Z", "O20 6 3.4");
    cutLine(ctx, 1.9, "M16 15.6L24 15.6");
    wave(ctx, 34.8, 3, 37, 3, 1.9);
  }),
  // platform, structure type not stated: an outlined deck on one column (no legs, no hull claimed)
  "vt-plat-unstated": () => draw(S, (ctx) => {
    line(ctx, 2.6, "M5.6 9.4L34.4 9.4L34.4 17L5.6 17Z", "M11.6 17L11.6 31", "M28.4 17L28.4 31");
    wave(ctx, 34.4, 3, 37, 2.8, 1.8);
  }),
  // an AGGREGATE of many points in one grid cell (2026-12-08, wells z0-z5): a dashed square,
  // so it reads as "an area holding N", never as a site; the count is drawn as text over it
  "vt-agg-cell": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3; ctx.setLineDash([5, 3]);
    ctx.strokeRect(5, 5, s - 10, s - 10);
    ctx.setLineDash([]);
  }),
  // oil and gas wells (2026-12-08, lib/wells.ts): one mark per PURPOSE as the register
  // codes it, after the usual well-map convention (round marks); colour carries status.
  // exploration / appraisal: a ring with a centre dot
  "vt-well-exploration": () => draw(S, (ctx) => {
    derrick(ctx, 23);
    fill(ctx, "R4 23 32 3");
    line(ctx, 2.4, "M20 26L20 29");
    fill(ctx, "M14.6 28.6L25.4 28.6L20 37.6Z");
  }),
  // development / production: a solid disc
  "vt-well-development": () => draw(S, (ctx) => {
    derrick(ctx, 23);
    fill(ctx, "R4 23 32 3", "M20 27.6C21.4 30 24.8 31.6 24.8 34.2C24.8 36.6 22.8 38 20 38C17.2 38 15.2 36.6 15.2 34.2C15.2 31.6 18.6 30 20 27.6Z");
  }),
  // injection: a disc with a downward arrow cut out of it (fluid goes in)
  "vt-well-injection": () => draw(S, (ctx) => {
    fill(ctx, "R4 23 32 3", "R16.6 3 6.8 20", "M10.4 28L29.6 28L20 38Z", "R11 7.4 18 4.4");
  }),
  // other purposes (relief, core / strat test, observation, shallow gas ...): a diamond
  "vt-well-other": () => draw(S, (ctx) => {
    derrick(ctx, 33, true);
    fill(ctx, "R4 33 32 3.4", "O20 24.4 3.2");
  }),
  // purpose not stated: a plain ring (no purpose claimed)
  "vt-well-unstated": () => draw(S, (ctx) => {
    derrick(ctx, 33, true);
    fill(ctx, "R4 33 32 3.4");
  }),
  // events on oil and gas assets (2026-12-08, lib/assetEvents.ts). RAW records, so the marks
  // say "something was reported here", never a severity guess: colour carries the reported consequence.
  // liquid pipeline accident: a drop
  "vt-incident-liquid": () => draw(S, (ctx) => {
    fill(ctx, "R2.5 7 35 9", "R7 4.6 4.6 13.8", "R28.4 4.6 4.6 13.8");
    cut(ctx, "M18.6 5L21.8 9.6L18.4 11.6L21.6 18L17 18L14.6 11.6L17 9.6L15.4 5Z");
    fill(ctx, "M19 18.6C21.2 23 25.8 25.6 25.8 30.2C25.8 34.4 22.9 37.2 19 37.2C15.1 37.2 12.2 34.4 12.2 30.2C12.2 25.6 16.8 23 19 18.6Z", "M31 22C32.2 24.4 34.6 25.8 34.6 28.4C34.6 30.6 33 32 31 32C29 32 27.6 30.6 27.6 28.4C27.6 25.8 29.8 24.4 31 22Z");
  }),
  // gas pipeline incident: a flame
  "vt-incident-gas": () => draw(S, (ctx) => {
    fill(ctx, "R2.5 27.6 35 9", "R6 25.2 4.6 13", "R29.4 25.2 4.6 13");
    at(ctx, 6.4, -1, 0.68, () => flame(ctx));
    cut(ctx, "R17 24.8 6 3");
  }),
  // a status change between two of our builds: two arrows in a cycle
  "vt-status-change": () => draw(S, (ctx) => {
    ctx.lineWidth = 4.6; ctx.lineCap = "butt";
    ctx.beginPath(); ctx.arc(20, 20, 12.4, Math.PI * 1.06, Math.PI * 1.82); ctx.stroke();
    ctx.beginPath(); ctx.arc(20, 20, 12.4, Math.PI * 0.06, Math.PI * 0.82); ctx.stroke();
    fill(ctx, "M37.4 11L34.6 22L24.8 16.6Z", "M2.6 29L5.4 18L15.2 23.4Z");
  }),
  // ── communication towers (2026-12-16, lib/commTowers.ts): one mast glyph per FCC ASR structure class ──
  // lattice / free-standing tower: a tapering A-frame with cross bracing and an antenna tip
  "vt-tower-lattice": () => draw(S, (ctx) => {
    fill(ctx, "M18.2 10L21.8 10L29.4 37L10.6 37Z", "R18.9 5 2.2 6");
    cut(ctx, "M20 13L21.4 17.6L18.6 17.6Z", "M17.6 20.4L22.4 20.4L20 25Z", "M20 27.4L25 37.2L15 37.2Z");
    radio(ctx, 9, 7.4);
  }),
  // guyed tower: a thin mast held by guy wires to two anchors
  "vt-tower-guyed": () => draw(S, (ctx) => {
    fill(ctx, "R18.2 4 3.6 33");
    line(ctx, 1.9, "M20 9L4.4 35", "M20 9L35.6 35", "M20 20L10 35", "M20 20L30 35");
    fill(ctx, "R2 34.2 7 3", "R31 34.2 7 3", "R14.6 34.2 10.8 3", "O20 4.6 2.8");
  }),
  // monopole / pole / mast: one thick pole with a triangular antenna head
  "vt-tower-mono": () => draw(S, (ctx) => {
    fill(ctx, "R18 5 4 32", "R12.6 34.4 14.8 3", "R10.4 4 4.4 11.4", "R25.2 4 4.4 11.4", "R17 3 6 11.4", "R12 7.6 16 3");
  }),
  // building-mounted: a building block with a short mast on its roof
  "vt-tower-building": () => draw(S, (ctx) => {
    fill(ctx, "R6 19 22 18", "R16 6 2.8 14", "R28 25 7 12");
    cut(ctx, "R10 22.6 3.6 3.6", "R16 22.6 3.6 3.6", "R22 22.6 3.6 3.6", "R10 29 3.6 3.6", "R16 29 3.6 3.6", "R22 29 3.6 3.6");
    radio(ctx, 7.4, 5.8, 17.4);
  }),
  // AM antenna array: three masts in a row on one base line
  "vt-tower-array": () => draw(S, (ctx) => {
    for (const x of [7.5, 20, 32.5]) { fill(ctx, `M${x - 1.2} 8L${x + 1.2} 8L${x + 3} 34L${x - 3} 34Z`, `O${x} 6.4 2.8`); cutLine(ctx, 1.6, `M${x - 1.6} 20L${x + 1.6} 20`, `M${x - 2} 27L${x + 2} 27`); }
    fill(ctx, "R3 33.4 34 3.4");
  }),
  // tank / silo / stack carrying antennas: a tank on legs with a mast on top
  "vt-tower-tank": () => draw(S, (ctx) => {
    fill(ctx, "M9 15Q9 9.4 20 9.4Q31 9.4 31 15L31 19Q29 24.6 20 24.6Q11 24.6 9 19Z", "R18.7 2.6 2.6 8");
    line(ctx, 2.7, "M12.4 23L9 36.4", "M27.6 23L31 36.4", "M20 24L20 36.4", "M10.6 30.6L29.4 30.6");
    cutLine(ctx, 1.8, "M9 16.6Q20 21 31 16.6");
  }),
  // other or unstated structure carrying antennas: a hollow mast outline (the source says less)
  "vt-tower-other": () => draw(S, (ctx) => {
    line(ctx, 2.4, "M20 11L28.4 36L11.6 36Z", "M20 11L20 6");
    radio(ctx, 8, 7);
  }),
  // substation: bordered square (electrical facility) enclosing a small bolt —
  // reads distinctly from a bare plant bolt, matching the map convention of a
  // boxed switchyard/transformer station.
  "vt-substation": () => draw(S, (ctx) => {
    fill(ctx, "R5 17.6 30 16", "R8 33 5 4", "R27 33 5 4");
    for (const x of [10.5, 20, 29.5]) fill(ctx, `R${x - 1.2} 4.6 2.4 14`, `R${x - 3.4} 7 6.8 2.4`, `R${x - 3.4} 11 6.8 2.4`, `R${x - 3.4} 15 6.8 3`, `O${x} 4.6 2`);
    cut(ctx, "M22.6 19L14.6 26.6L19.2 26.6L17 33L25.6 24.6L20.8 24.6Z");
    cutLine(ctx, 1.7, "M9 21.4L9 30", "M31 21.4L31 30");
  }),
  // data center (2026-12-16, lib/dataCenters.ts): a server rack — a solid
  // cabinet with three server bays cut out, each with a status light; reads
  // apart from the substation's boxed bolt and the building/site glyphs.
  "vt-data-center": () => draw(S, (ctx) => {
    fill(ctx, "R7 3 26 10", "R7 15 26 10", "R7 27 26 10");
    for (const y of [8, 20, 32]) { cut(ctx, `O12.4 ${y} 1.9`, `O17.6 ${y} 1.9`); cutLine(ctx, 2, `M22.6 ${y}L28.6 ${y}`); }
  }),
  // biomass: leaf — two bezier lobes + midrib
  "vt-biomass": () => draw(S, (ctx) => {
    fill(ctx, "M35.6 4.4C36.6 20 31 32.4 18.4 32.4C10 32.4 6.4 26.6 7.4 20.4C9 10.4 20 6.4 35.6 4.4Z");
    cutLine(ctx, 2.1, "M29 11.4Q17.4 18 11 30", "M20.6 17.8L20.8 11.4", "M16.4 21.8L25.4 22");
    line(ctx, 3, "M11.4 29.6L6 36.6");
  }),
  // active-fire detection: teardrop flame, upright (never rotated) —
  // per-feature icon-color carries the confidence tint (see FIRE_COLOR)
  "vt-fire": () => draw(S, (ctx) => {
    flame(ctx);
  }),
  // ── wildfire perimeters (2026-12-16, lib/firePerimeters.ts) ──
  // fire perimeter: a small flame inside a dashed boundary ring — reads as
  // "mapped fire area", distinct from vt-fire's bare hotspot flame
  "vt-fire-perimeter": () => draw(S, (ctx) => {
    ctx.lineWidth = 2.8; ctx.setLineDash([5.4, 3.8]);
    ctx.beginPath(); ctx.arc(20, 20, 16.6, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    at(ctx, 7.4, 6, 0.64, () => fill(ctx, "M21 2C21.5 9 32 13.5 32 25C32 32.5 27 37 20 37C13 37 8 32.5 8 25.5C8 19.5 11.5 16.5 12 10.5C15 12.5 16.5 15 16.8 18C20 14 21.8 8 21 2Z"));
  }),
  // wind arrow: slim shaft + head, points "up"/north — icon-rotate turns it
  // to the wind bearing (direction wind blows TOWARD, so rotate = deg+180
  // from OWM's from-direction; the caller owns that conversion)
  "vt-wind-arrow": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);                 // tip
    ctx.lineTo(m + 6, 14);
    ctx.lineTo(m + 2, 12.5);
    ctx.lineTo(m + 2, s - 6);
    ctx.lineTo(m - 2, s - 6);
    ctx.lineTo(m - 2, 12.5);
    ctx.lineTo(m - 6, 14);
    ctx.closePath(); ctx.fill();
  }),
  // ── SPC storm reports (2026-12-16, lib/severeStorms.ts): one glyph per report kind ──
  // tornado: the funnel — wide cloud base narrowing to a touchdown point
  "vt-svr-tornado": () => draw(S, (ctx) => {
    line(ctx, 4.2, "M5.4 5.4L34.6 5.4", "M8.6 12.2L31 12.2", "M13.4 19L29.4 19", "M16.6 25.6L26.6 25.6", "M17.6 31.6L22.6 31.6", "M17 36.4L18.6 36.4");
  }),
  // damaging wind: three gust streaks, the top and bottom curling back
  "vt-svr-wind": () => draw(S, (ctx) => {
    line(ctx, 3.8, "M3.6 14.6L22 14.6Q28 14.6 28 9.6Q28 5 23.4 5Q20 5 19.2 8", "M3.6 21.8L31 21.8Q36.4 21.8 36.4 17Q36.4 12.6 32.4 12.6", "M3.6 29L20 29Q25.6 29 25.6 33Q25.6 36.6 21.8 36.6Q19 36.6 18.2 34.4");
  }),
  // hail: a cluster of three stones
  "vt-svr-hail": () => draw(S, (ctx) => {
    cloud(ctx);
    fill(ctx, "O10.4 27.4 3.5", "O20 29.6 3.5", "O29.6 27.4 3.5", "O14.6 35 2.7", "O25.4 35.4 2.7");
  }),
  // ── tropical cyclones (2026-12-16, lib/hurricanes.ts): the weather-map convention, one glyph per class ──
  // hurricane: solid eye with two spiral arms (counter-clockwise, as drawn on NHC maps)
  "vt-tc-hurricane": () => draw(S, (ctx) => {
    fill(ctx, "O20 20 10");
    fill(ctx, "M10 20Q9.4 5 31.6 3Q22 7.6 24 11.6Z", "M30 20Q30.6 35 8.4 37Q18 32.4 16 28.4Z");
    cut(ctx, "O20 20 3.2");
  }),
  // tropical / subtropical storm: the same arms around an OPEN eye
  "vt-tc-storm": () => draw(S, (ctx) => {
    fill(ctx, "O20 20 10");
    fill(ctx, "M10 20Q9.4 5 31.6 3Q22 7.6 24 11.6Z", "M30 20Q30.6 35 8.4 37Q18 32.4 16 28.4Z");
    cut(ctx, "O20 20 6.4");
  }),
  // depression: a ring with a centre dot, no arms
  "vt-tc-depression": () => draw(S, (ctx) => {
    line(ctx, 3.8, "M29.6 11Q24.6 5.4 17.4 6.6Q6.6 8.6 6.6 20Q6.6 32.6 19.4 33.4Q31.6 33.4 32.6 21.6Q32.4 12.6 22.8 12.6Q14 13.2 14 20.6Q14.4 26.4 20.4 26.4Q25.4 26 25 21.2");
  }),
  // post-tropical / potential cyclone / low / disturbance: an open diamond
  "vt-tc-other": () => draw(S, (ctx) => {
    cloud(ctx);
    line(ctx, 3, "M12 26L9.4 32.6", "M20.4 26L16.4 36", "M28.8 26L26.2 32.6");
  }),
  // ── snow stations (2026-12-16, lib/snotel.ts) ──
  // SNOTEL station: a graduated snow-depth stake standing in a snow mound, a
  // small snowflake beside it (distinct from vt-gauge's staff over a water
  // wave); tinted by snow-depth class
  "vt-snow-gauge": () => draw(S, (ctx) => {
    fill(ctx, "M3 37Q5 29.4 14 29.4Q21 29.4 25 31.4L25 37Z", "R26 3 10 34");
    cutLine(ctx, 1.9, "M30.4 8.4L36 8.4", "M28 14L36 14", "M30.4 19.6L36 19.6", "M28 25.2L36 25.2", "M30.4 30.8L36 30.8");
    for (let i = 0; i < 3; i++) { ctx.save(); ctx.translate(12.8, 14.6); ctx.rotate((i * Math.PI) / 3); line(ctx, 2.6, "M0 -10L0 10"); line(ctx, 1.9, "M-3 -9L0 -6L3 -9", "M-3 9L0 6L3 9"); ctx.restore(); }
  }),
  // the same station drawn hollow: it reports, but has no current snow-depth reading
  "vt-snow-gauge-none": () => draw(S, (ctx) => {
    line(ctx, 2.2, "M27.2 4.2L34.8 4.2L34.8 35.8L27.2 35.8Z", "M31.4 12L34.8 12", "M31.4 20L34.8 20", "M31.4 28L34.8 28", "M22 35.8L4.2 35.8Q6 30.4 14 30.4Q19 30.4 22 31.8");
    for (let i = 0; i < 3; i++) { ctx.save(); ctx.translate(12.8, 15); ctx.rotate((i * Math.PI) / 3); line(ctx, 1.8, "M0 -8.6L0 8.6"); ctx.restore(); }
  }),
  // meteor blast (CNEOS fireball): 4-point starburst — the terminal flash,
  // deliberately distinct from vt-quake's 8-ray epicenter. Upright, never
  // rotated; blast energy drives icon-color, flash energy icon-size; the
  // direction streak is its own line layer (never baked into the symbol).
  "vt-meteor": () => draw(S, (ctx) => {
    fill(ctx, "O20 26.6 10.4", "M10 24Q9.4 15 14 8.6Q14.6 13 17.2 14.6Q18.4 7.6 22.4 2.4Q22.4 9 25.6 13Q26.8 10.6 26.6 7.4Q31.6 15 30 24Z");
    cut(ctx, "O20 27.4 6.4");
    fill(ctx, "O20 27.4 4.4");
  }),
  // earthquake epicenter: center dot + 8-point radiating burst (upright,
  // never rotated — magnitude drives icon-size/icon-color via feature props)
  "vt-quake": () => draw(S, (ctx) => {
    line(ctx, 3.4, "M3 20L10 20L13.4 13L18 29L22.4 10L26.6 25.4L29.4 20L37 20");
    for (const a of [Math.PI / 2, -Math.PI / 2]) { ctx.lineWidth = 2.6; ctx.lineCap = "round"; ctx.beginPath(); ctx.arc(20, 20, 16.8, a - 1.02, a + 1.02); ctx.stroke(); }
  }),
  // airport ground facility (FAA NAS status): field-boundary ring + two
  // crossed runway bars — a fixed-facility mark, deliberately distinct from
  // vt-plane (a moving aircraft track).
  "vt-airport": () => draw(S, (ctx) => {
    fill(ctx, "M9 5.6L31 5.6L27.6 16L12.4 16Z", "R7.4 15.4 25.2 3.4", "M15.6 18L24.4 18L23.4 33L16.6 33Z", "R9 33 22 3.8", "R18.7 1.8 2.6 5");
    cut(ctx, "M12.6 8L18.8 8L18.8 13.4L14.4 13.4Z", "M21.2 8L27.4 8L25.6 13.4L21.2 13.4Z");
  }),
  // border checkpoint: raised gate arm + post + two hazard-stripe ticks —
  // a fixed land-crossing mark, deliberately distinct from vt-airport
  // (ring + runways) and vt-power (facility glyphs).
  "vt-bordercrossing": () => draw(S, (ctx) => {
    fill(ctx, "R4.6 15 11.4 21.6", "R3 11.4 14.6 4.4", "R3 34.2 34 2.8");
    cut(ctx, "R7.6 18.4 5.4 5.4");
    ctx.save(); ctx.translate(20.4, 28.4); ctx.rotate(-0.86);
    fill(ctx, "R-3 -3 29 6"); cut(ctx, "R4.4 -3.4 3 7", "R11.4 -3.4 3 7", "R18.4 -3.4 3 7");
    ctx.restore();
    fill(ctx, "R18 26 5 9");
  }),
  // flight restriction (FAA notice feed): an octagon outline with a bar
  // across it, the road "no entry" idea drawn as airspace. A notice mark,
  // deliberately distinct from vt-airport (round field + runways) and from
  // every aircraft glyph (nothing here moves).
  "vt-airspace": () => draw(S, (ctx) => {
    line(ctx, 3.4, "O20 20 16");
    at(ctx, 8.4, 8, 0.58, () => fill(ctx, "M20 2.5Q22.8 5.5 22.8 10L22.8 14.5L37 24L37 28L22.8 23L22 30.6L27 34.4L27 37.4L20 35.4L13 37.4L13 34.4L18 30.6L17.2 23L3 28L3 24L17.2 14.5L17.2 10Q17.2 5.5 20 2.5Z"));
    cutLine(ctx, 6, "M10.8 10.8L29.2 29.2");
    line(ctx, 3.2, "M8.8 8.8L31.2 31.2");
  }),
  // ── cameras (2026-12-16, lib/cameras.ts): published public cameras ──
  // camera, LENS POINTING UP (north) so icon-rotate turns it to the source's
  // published heading: a body with its lens ring, the hood flaring forward
  "vt-camera": () => draw(S, (ctx) => {
    paintCamera(ctx);
  }),
  // a camera whose source does not say where it points: a disc with a lens,
  // the same from every side, so the icon never suggests a direction
  "vt-camera-round": () => draw(S, (ctx) => {
    fill(ctx, "R5 6 30 7", "M8 15.4L32 15.4Q32 32.6 20 32.6Q8 32.6 8 15.4Z");
    cut(ctx, "O20 22 5.6");
    fill(ctx, "O20 22 3");
  }),
  // the direction arrow drawn AHEAD of the lens (top edge of the canvas) —
  // rotated with the camera, it points where the camera faces
  "vt-camera-arrow": () => draw(S, (ctx) => {
    paintCameraArrow(ctx);
  }),
  // LEGEND glyph for "facing a published heading": the two map layers
  // (vt-camera + vt-camera-arrow) drawn as one
  "vt-camera-facing": () => draw(S, (ctx) => {
    paintCamera(ctx); paintCameraArrow(ctx);
  }),
  // ── license plate readers (lib/plateReaders.ts) ──
  // one mapped facing: a plate with an arrow ahead of it, POINTING UP
  // (north) so icon-rotate turns it to the facing OpenStreetMap gives
  "vt-plate-reader": () => draw(S, (ctx) => {
    fill(ctx, "M20 0.8L27 11.4L13 11.4Z");
    paintPlate(ctx);
  }),
  // several mapped facings or an arc: the round plate with an arrow on every side
  "vt-plate-reader-several": () => draw(S, (ctx) => {
    at(ctx, 5.6, 5.6, 0.72, () => at(ctx, 0, -4.6, 1, () => paintPlate(ctx)));
    for (let i = 0; i < 4; i++) { ctx.save(); ctx.translate(20, 20); ctx.rotate((i * Math.PI) / 2); const r = i % 2 ? 19.4 : 17.4; fill(ctx, `M0 ${-r}L4.6 ${-r + 6}L-4.6 ${-r + 6}z`); ctx.restore(); }
  }),
  // facing not mapped: the round plate alone, the same from every side
  "vt-plate-reader-round": () => draw(S, (ctx) => {
    at(ctx, 0, -4.6, 1, () => paintPlate(ctx));
  }),
  // ── air-quality monitors (2026-12-16, lib/airMonitors.ts) ──
  // an air-monitoring shelter: a filled station box with a sampling inlet mast
  // and its rain cap on the roof (the PM inlet every AirNow site photo shows);
  // tinted by EPA AQI category
  "vt-aq-monitor": () => draw(S, (ctx) => {
    fill(ctx, "M17.6 11.6Q17 5.6 12.6 7.6Q4.6 13 3.4 26.4Q3 34.6 7.4 34.6Q12 34.6 16 30.6Q17.6 28.6 17.6 25Z", "M22.4 11.6Q23 5.6 27.4 7.6Q35.4 13 36.6 26.4Q37 34.6 32.6 34.6Q28 34.6 24 30.6Q22.4 28.6 22.4 25Z", "R18.6 2.6 2.8 13");
    cutLine(ctx, 2.6, "M20 14L11.4 21.6", "M20 14L28.6 21.6");
    line(ctx, 2.4, "M20 13.6L20 14.4");
  }),
  // the same station drawn hollow: it measures, but has no current reading
  "vt-aq-monitor-none": () => draw(S, (ctx) => {
    line(ctx, 2.2, "M16 12.4Q15.4 7.6 12.4 9Q5.6 14 4.6 26.4Q4.4 33.2 7.6 33.2Q11.6 32.8 14.6 29.6Q16 28 16 25Z", "M24 12.4Q24.6 7.6 27.6 9Q34.4 14 35.4 26.4Q35.6 33.2 32.4 33.2Q28.4 32.8 25.4 29.6Q24 28 24 25Z", "M20 4L20 15");
  }),
  // volcano: mountain triangle with a crater notch at the peak + a filled
  // vent dot and two rising ash puffs — deliberately distinct from
  // vt-mineinfra's flat-roof shed and vt-nukefacility's building+trefoil
  // (no straight roofline, no building silhouette at all).
  "vt-volcano": () => draw(S, (ctx) => {
    fill(ctx, "M14.4 17L25.6 17L38 36.8L2 36.8Z", "O20 6.6 4.6", "O13.4 8.6 3.6", "O26.8 8.4 3.8", "R17.8 8 4.4 7");
    cut(ctx, "M14 16.4L26 16.4L28.6 21L26 26.6L23.4 22.8L20.6 31L17.4 23.4L14.6 26L11.4 21.4Z");
    fill(ctx, "M17 17L23 17L24.4 20.4L22.6 20.6L20.4 26.4L18.6 20.8L15.8 21Z");
  }),
  // train: locomotive nose-up — rounded body, cab window notch, nose taper
  // (points "up"/north so icon-rotate can turn it to bearing when known)
  "vt-train": () => draw(S, (ctx) => {
    line(ctx, 2.6, "M7 9L33 9", "M7 16.6L33 16.6", "M7 24.2L33 24.2", "M7 31.8L33 31.8");
    cut(ctx, "M20 1Q30 2 30 13L30 39L10 39L10 13Q10 2 20 1Z");
    fill(ctx, "M20 2.6Q28 3.6 28 13L28 37.4L12 37.4L12 13Q12 3.6 20 2.6Z");
    cut(ctx, "M14.8 13.4Q15.4 8.4 20 7.6Q24.6 8.4 25.2 13.4Z", "R16 18.6 8 5", "R16 27 8 5");
  }),
  // nuclear fuel-cycle/production facility: industrial building + trefoil
  // over the door — a FACILITY (enrichment/reprocessing/weapons complex),
  // distinct from the monitor (bare trefoil), the accident (triangle) and
  // the power plant (atom)
  "vt-nukefacility": () => draw(S, (ctx) => {
    fill(ctx, "M9 17Q9 3.4 20 3.4Q31 3.4 31 17L31 36.6L9 36.6Z", "R2.6 24 8 12.6", "R29.4 24 8 12.6");
    erase(ctx, () => trefoil(ctx, 20, 17, 8.4));
    cut(ctx, "R17 29.6 6 7.4");
  }),
  // nuclear accident/incident: hazard triangle enclosing a trefoil — reads
  // instantly as "nuclear event" and distinctly from the plain-trefoil
  // monitor and the atom-symbol power plant (symbol directive 2026-07-12:
  // a meltdown must not look like a test or a plant)
  "vt-meltdown": () => draw(S, (ctx) => {
    line(ctx, 4, "M20 5L36 34L4 34Z");
    fill(ctx, "M20 5L36 34L4 34Z");
    erase(ctx, () => trefoil(ctx, 20, 24.6, 9));
  }),
  // radiation monitor: trefoil — three 60° wedges + hub (the international
  // ionizing-radiation symbol; per-feature icon-color carries the dose band)
  "vt-radiation": () => draw(S, (ctx) => {
    fill(ctx, "O20 20 17");
    erase(ctx, () => trefoil(ctx, 20, 20, 13.6));
  }),
  // ── nuclear-test emplacement silhouettes (symbol directive 2026-07-12:
  // symbols not dots, so airburst vs tower/surface vs water vs underground
  // shaft reads at a glance; per-feature icon-color carries the country tint) ──
  // airburst (airdrop/balloon/rocket/space/atmospheric): radiating starburst
  "vt-nuke-air": () => draw(S, (ctx) => {
    { let d = ""; for (let i = 0; i < 20; i++) { const a = (i * Math.PI) / 10 - Math.PI / 2, r = i % 2 ? 7.4 : i % 4 ? 11 : 13.6; d += `${i ? "L" : "M"}${(20 + r * Math.cos(a)).toFixed(2)} ${(15.6 + r * Math.sin(a)).toFixed(2)}`; } fill(ctx, d + "z"); }
    line(ctx, 2.6, "M8.4 28.6Q20 34 31.6 28.6");
    fill(ctx, "R3 34.4 34 3");
  }),
  // land surface / tower burst: mushroom cloud on a baseline
  "vt-nuke-ground": () => draw(S, (ctx) => {
    mushroom(ctx);
    fill(ctx, "R3 33 34 3.8");
  }),
  // water surface / barge / underwater: burst dome over waves
  "vt-nuke-water": () => draw(S, (ctx) => {
    at(ctx, 1.6, 0, 0.92, () => mushroom(ctx));
    cut(ctx, "M2 28.4Q8 25 14 28.4Q20 31.8 26 28.4Q32 25 38 28.4L38 34L2 34Z");
    wave(ctx, 31.4, 3, 37, 3, 2); wave(ctx, 36.4, 3, 37, 2.6, 1.6);
  }),
  // underground (shaft/tunnel/gallery/crater): ground line, shaft, contained burst below
  "vt-nuke-ug": () => draw(S, (ctx) => {
    fill(ctx, "R3 8.6 14 4", "R23 8.6 14 4", "R16 3 2.4 16", "R21.6 3 2.4 16");
    { let d = ""; for (let i = 0; i < 16; i++) { const a = (i * Math.PI) / 8 - Math.PI / 2, r = i % 2 ? 6.4 : 11.4; d += `${i ? "L" : "M"}${(20 + r * Math.cos(a)).toFixed(2)} ${(26.4 + r * Math.sin(a)).toFixed(2)}`; } fill(ctx, d + "z"); }
  }),
  // military installation (static reference geography, human-specced
  // 2026-07-17): heater shield enclosing crossed swords — reads "military
  // base" at a glance (symbols-not-dots directive). icon-color carries the
  // OPERATOR NATION from the muted palette; no red/threat styling. The
  // polygon fill/outline layers stay unchanged — this replaces only the
  // low-zoom centroid dot.
  "vt-military": () => draw(S, (ctx) => {
    fill(ctx, "M20 2.4Q27 6.4 35 6.4Q36.4 28.6 20 37.6Q3.6 28.6 5 6.4Q13 6.4 20 2.4Z");
    { let d = ""; for (let i = 0; i < 10; i++) { const a = (i * Math.PI) / 5 - Math.PI / 2, r = i % 2 ? 4.4 : 10.6; d += `${i ? "L" : "M"}${(20 + r * Math.cos(a)).toFixed(2)} ${(19 + r * Math.sin(a)).toFixed(2)}`; } cut(ctx, d + "z"); }
  }),
  // PFAS drinking-water detection (Location Context Engine hazard layer):
  // water droplet with a chemical-ring cutout — distinct from the radiation
  // trefoil and nuke-test/accident silhouettes. icon-color carries the
  // detected-analyte-COUNT bucket (a factual count), never a risk tier.
  "vt-pfas": () => draw(S, (ctx) => {
    fill(ctx, "R3 9 5 12.6", "M8 11.4L25 11.4Q33.4 11.4 33.4 20L33.4 23L26 23L26 20.4Q26 18.8 24.4 18.8L8 18.8Z", "R15.4 5 3.6 7.4", "R10.6 2.6 13.2 3.6");
    fill(ctx, "M29.7 25C31.4 28 34 29.8 34 32.8C34 35.4 32.2 37.4 29.7 37.4C27.2 37.4 25.4 35.4 25.4 32.8C25.4 29.8 28 28 29.7 25Z");
  }),
  // satellite-detected methane plume (GEM GMET, symbols-not-dots directive):
  // a rising billow narrowing to a point at its ground source, with wavy
  // dispersal cutouts — reads as "venting gas", distinct from the flame
  // (vt-fire), trefoil (vt-radiation), and water-droplet (vt-pfas) marks.
  // icon-color carries the nearest-asset match kind (oil/gas vs coal vs
  // unmatched), never a risk/severity claim (RAW proximity fact only).
  "vt-plume": () => draw(S, (ctx) => {
    line(ctx, 3.8, "M11 28Q6.4 23.4 11 18.6Q15.6 13.8 11 9", "M20 28Q15.4 22.4 20 16.4Q24.6 10.4 20 4", "M29 28Q24.4 23.4 29 18.6Q33.6 13.8 29 9");
    fill(ctx, "R4 33 32 4");
  }),
  // EPA Superfund NPL hazard site (symbols-not-dots debt closed —
  // research/location_context_engine.md's 2026-07-15 REMAINING DEBT note:
  // superfund/waterviolators predated the 2026-07-12 directive and still
  // rendered as bare "circle" layers): a waste drum with two band cutouts
  // — reads as "toxic-waste site", distinct from vt-meltdown's
  // triangle+trefoil and vt-nukefacility's building+trefoil. icon-color
  // carries the NPL status (unchanged from the prior circle-color logic).
  "vt-superfund": () => draw(S, (ctx) => {
    ctx.save(); ctx.translate(19, 17); ctx.rotate(0.42); ctx.translate(-19, -17);
    fill(ctx, "R9 3 20 27");
    cutLine(ctx, 1.9, "M9 11.4L29 11.4", "M9 21.6L29 21.6");
    ctx.restore();
    cut(ctx, "M16.4 32.4Q26 26.6 33 32.4L33 39L4 39Z");
    fill(ctx, "M4 37.4Q3 33.6 9 33.6Q12.6 30.4 18 32.6Q26 30 30 33.4Q37.4 33.4 36.6 37.4Z");
  }),
  // EPA ECHO Clean Water Act chronic violator (same symbols-not-dots
  // debt-closing pass as vt-superfund above): an outfall pipe dripping
  // discharge — reads as "effluent/discharge", distinct from vt-pfas's
  // closed teardrop and vt-plume's rising billow. icon-color carries the
  // violation-kind bucket (effluent/report/schedule/other, unchanged from
  // the prior circle-color logic).
  "vt-outfall": () => draw(S, (ctx) => {
    fill(ctx, "R2.6 6 15 13", "R16 3.6 5 17.8", "M21 8Q31.6 8.4 32.4 27L24.4 27Q24.4 16.6 21 16.6Z");
    cutLine(ctx, 1.8, "M23 12.4Q28.2 14.4 28.6 26");
    wave(ctx, 30.6, 3, 37, 3, 2); wave(ctx, 36, 3, 37, 2.8, 1.8);
  }),
  // ── GEM coal-mine catalogued infrastructure (symbols-not-dots directive):
  // one glyph per GEM "mine feature category" — a boundary/site glyph for
  // the low-zoom centroid of a mine-boundary polygon, plus three distinct
  // point-feature marks, so a ventilation shaft never reads as the same dot
  // as a degasification well or a boundary. icon-color carries catalogued
  // coal grade (never an output/production claim). ──
  // mine boundary (also the low-zoom centroid mark for the boundary polygon
  // layer, same declutter pattern as vt-military): terraced open-pit
  // cross-section — three narrowing benches down to a flat floor.
  "vt-minepit": () => draw(S, (ctx) => {
    fill(ctx, "M7 14L10.4 9L15 8.4L18 4.4L23.4 4.6L26 8.4L30.6 9.4L33 14Z", "M3 16L37 16L33 30L7 30Z", "O12.6 33 4", "O27.4 33 4");
    cut(ctx, "O12.6 33 1.6", "O27.4 33 1.6");
    cutLine(ctx, 1.7, "M15.4 13.8L18.4 9.8", "M23 8.6L25 13.6");
  }),
  // ventilation system: fan housing ring + three curved blades around a hub
  // — deliberately distinct from vt-radiation's flat trefoil wedges (open
  // ring + narrow teardrop blades vs. a filled three-sector disc).
  "vt-minevent": () => draw(S, (ctx) => {
    line(ctx, 3, "O20 20 16");
    for (let i = 0; i < 3; i++) { ctx.save(); ctx.translate(20, 20); ctx.rotate((i * 2 * Math.PI) / 3); fill(ctx, "M0 1.6L-1.6 0Q-4 -11 4 -12.4Q11 -11.6 8.6 -5.4Q5.4 -1.6 1.6 0Z"); ctx.restore(); }
    cut(ctx, "O20 20 3.4"); fill(ctx, "O20 20 1.9");
  }),
  // degasification system: wellhead (stem + cap valve + side offtake) with a
  // downward drainage arrow — distinct from vt-plume's rising billow and
  // vt-fire's flame.
  "vt-minegas": () => draw(S, (ctx) => {
    fill(ctx, "R16.8 16 6.4 18", "R12 13.6 16 4", "R4 33.4 32 3.6", "R22 22 11 4.6", "R31 19.6 4 9.4");
    line(ctx, 3, "M13.4 9.4Q10.6 6.6 13.4 3", "M20 9.4Q17.2 6.6 20 3", "M26.6 9.4Q23.8 6.6 26.6 3");
  }),
  // other catalogued mine infrastructure (prep plants, coal storage, CHP):
  // pitched-roof shed + chimney — a generic industrial-building glyph,
  // deliberately roofline-distinct from vt-nukefacility's flat industrial
  // roof + trefoil.
  "vt-mineinfra": () => draw(S, (ctx) => {
    line(ctx, 3, "O20 9 5.8");
    fill(ctx, "O20 9 1.8", "R3 33.4 34 3.6");
    line(ctx, 3, "M17 14L11 34", "M23 14L29 34", "M25.4 12.6L36 34");
    line(ctx, 2.3, "M14.6 22L25.4 22", "M13 28L27 28");
  }),
  // ── GEM coal terminals (symbols-not-dots directive): icon SHAPE encodes
  // GEM's own "Terminal Type" (exports/imports/domestic/mixed/unstated —
  // classifyTerminalType()); icon COLOR carries lifecycle Status. A stockpile
  // mound is the shared base glyph; a directional arrow (out/in/both) or its
  // absence (domestic, unstated) reads at a glance without a click. ──
  // domestic-only: a plain stockpile, no cross-border arrow at all.
  "vt-coalpile": () => draw(S, (ctx) => {
    heap(ctx);
    line(ctx, 3.2, "M4 17L27 6");
    fill(ctx, "O4.6 17 2.6", "O27 6.2 3", "O27.6 14 1.9", "O24 12.4 1.6");
  }),
  // exports: pile on the left, arrow loading OUT to the right (toward the ship).
  "vt-coalunstated": () => draw(S, (ctx) => {
    line(ctx, 2.6, "M5.4 34.6L9 28L13 27L15 19L20 16L25 18.4L27.6 25L32 28L34.6 34.6Z", "M16.4 31L18.6 26.4", "M24 30.4L22.4 26");
  }),
  "vt-coalexport": () => draw(S, (ctx) => {
    heap(ctx);
    cut(ctx, "M20 1L31 13L25.6 13L25.6 23L14.4 23L14.4 13L9 13Z");
    fill(ctx, "M20 2.4L28.4 11.6L23.4 11.6L23.4 20.6L16.6 20.6L16.6 11.6L11.6 11.6Z");
  }),
  // imports: pile on the right, arrow arriving IN from the left.
  "vt-coalimport": () => draw(S, (ctx) => {
    heap(ctx);
    cut(ctx, "M20 24.4L31 12.4L25.6 12.4L25.6 1.6L14.4 1.6L14.4 12.4L9 12.4Z");
    fill(ctx, "M20 22L28.4 13L23.4 13L23.4 2.8L16.6 2.8L16.6 13L11.6 13Z");
  }),
  // mixed (both roles at one terminal): centered pile, arrows both ways.
  "vt-coalmixed": () => draw(S, (ctx) => {
    heap(ctx);
    cut(ctx, "R6 1 28 21.6");
    fill(ctx, "M12 2.4L18.6 10L14.6 10L14.6 18.6L9.4 18.6L9.4 10L5.4 10Z", "M28 18.6L34.6 11L30.6 11L30.6 2.4L25.4 2.4L25.4 11L21.4 11Z");
  }),
  // ── GEM iron ore mines (server/gemIronOreMines.ts): one glyph for the
  // whole layer (a single catalogued "kind" — no per-row role field the
  // way coal terminals has); icon-color carries lifecycle Operating
  // status instead (symbols-not-dots directive still applies to color).
  // Same terraced open-pit cross-section as vt-minepit (both are real
  // open-pit mines) but with a filled ore nugget resting in the pit
  // floor — deliberately distinct silhouette so the two GEM mine layers
  // never read as the same dot at a glance. ──
  "vt-oremine": () => draw(S, (ctx) => {
    fill(ctx, "M3.4 11L22.6 11L25 24L6.4 24Z", "M5.4 9.6L9.4 5.4L13.4 6.6L16 3.6L20 5L21.6 9.6Z", "M26.6 12.6L33.4 12.6L37 20.4L37 29L4 29L4 25.6L26.6 25.6Z", "O11 31.4 5.6", "O29.6 31.4 5.6");
    cut(ctx, "M29 15L32.2 15L34.4 20L29 20Z", "O11 31.4 2.2", "O29.6 31.4 2.2");
  }),
  // ── USGS critical-mineral deposits (2026-12-16, lib/criticalMinerals.ts): one
  // silhouette per COMMODITY CLASS (presence-priority over the release's own
  // critical-mineral list); colour carries the release's production/resources
  // category. Same mine family as vt-oremine, never a bare dot. ──
  // copper / lead / zinc / silver: crossed pick and hammer (the classic mine mark)
  "vt-cm-base": () => draw(S, (ctx) => {
    line(ctx, 3.6, "M7 35L27 11", "M33 35L13 11");
    fill(ctx, "M17.4 5.4Q29.4 1.6 37 16.4Q28.6 9.6 22 10.6Z");
    ctx.save(); ctx.translate(11.4, 9.2); ctx.rotate(-0.7); fill(ctx, "R-9 -4 17 8.4"); ctx.restore();
  }),
  // battery metals: a battery outline with its terminal and a charge bar
  "vt-cm-battery": () => draw(S, (ctx) => {
    fill(ctx, "R8 6.6 24 30.6", "R14.4 2.6 11.2 5");
    cut(ctx, "M22.6 11L13 23.4L18.8 23.4L16.6 33L27 19.8L21 19.8Z");
  }),
  // rare earths: a hexagonal crystal with a centre dot
  "vt-cm-ree": () => draw(S, (ctx) => {
    fill(ctx, "M6.4 4L15.4 4L15.4 20Q15.4 25 20 25Q24.6 25 24.6 20L24.6 4L33.6 4L33.6 20Q33.6 36.6 20 36.6Q6.4 36.6 6.4 20Z");
    cutLine(ctx, 2.2, "M6 11.4L16 11.4", "M24 11.4L34 11.4");
  }),
  // platinum-group metals: a filled faceted gem (diamond)
  "vt-cm-pgm": () => draw(S, (ctx) => {
    fill(ctx, "M13.4 7L26.6 7L29.6 18.4L10.4 18.4Z", "M5.6 22L17 22L19.2 34L2.6 34Z", "M23 22L34.4 22L37.4 34L20.8 34Z");
    cutLine(ctx, 1.8, "M15.6 11L24.4 11", "M8 26L14.8 26", "M25.2 26L32 26");
  }),
  // uranium: an atom (two crossed orbits and a nucleus); deliberately not the radiation trefoil
  "vt-cm-uranium": () => draw(S, (ctx) => {
    for (const a of [0, Math.PI / 3, -Math.PI / 3]) { ctx.lineWidth = 2.5; ctx.beginPath(); ctx.ellipse(20, 20, 16.6, 6.4, a, 0, Math.PI * 2); ctx.stroke(); }
    cut(ctx, "O20 20 6"); fill(ctx, "O20 20 4");
  }),
  // alloy / tech metals: an anvil
  "vt-cm-alloy": () => draw(S, (ctx) => {
    fill(ctx, "M11 8L37 8L37 14Q28.6 15.4 26.6 21L28.4 28L33.4 30.4L33.4 35.6L10.6 35.6L10.6 30.4L15.6 28L17.4 21Q15.4 18.6 11 18Q3.6 16.4 2.6 10.4L11 10.4Z");
  }),
  // industrial minerals: a stockpile cone on a slab
  "vt-cm-industrial": () => draw(S, (ctx) => {
    fill(ctx, "M3 36.6L15 17.6Q17.6 14.4 20.4 17.6L33 36.6Z");
    cutLine(ctx, 6, "M24 26L33 6");
    line(ctx, 3, "M23 28L32.4 7", "M29.4 4.6L36 7.6");
    fill(ctx, "M19.4 24L28 28L22.6 35.4Q17.4 32.6 19.4 24Z");
    cut(ctx, "O12 31.6 1.4", "O16.6 26 1.4");
  }),
  // chemical plant: Erlenmeyer flask — neck, flared body, liquid fill line
  "vt-flask": () => draw(S, (ctx) => {
    fill(ctx, "R13 2.8 14 4", "M15.4 5L24.6 5L24.6 15L35 32.4Q37 37.2 31.6 37.2L8.4 37.2Q3 37.2 5 32.4L15.4 15Z");
    cut(ctx, "M18.2 6.8L21.8 6.8L21.8 15.8L25.8 22.4L14.2 22.4L18.2 15.8Z");
    cut(ctx, "O16 29.4 2", "O23.4 32 1.7", "O22.4 26.4 1.5");
  }),
  // ── US petroleum refineries (2026-12-16, lib/refineries.ts): one silhouette
  // per KIND as read from EIA's published unit list; colour carries the
  // published crude-distillation capacity class. Deliberately not vt-oil
  // (a power plant's fuel) nor vt-flask (a chemical plant). ──
  // refinery with cracking/coking units: a tall distillation column, a second
  // shorter (cracker) column joined by a pipe rack, and a flare stack
  "vt-refinery": () => draw(S, (ctx) => {
    fill(ctx, "R5 8 7 28", "R15 14.4 8 21.6", "R3 33.6 34 3.4", "R30 14 2.8 21", "E8.5 8 3.5 2.6", "E19 14.4 4 2.8");
    cut(ctx, "R4.6 14 7.8 1.9", "R4.6 20 7.8 1.9", "R4.6 26 7.8 1.9", "R14.6 21 8.8 1.9", "R14.6 27 8.8 1.9");
    line(ctx, 2.2, "M12 11L26.6 11L26.6 34");
    at(ctx, 24.6, 0.4, 0.34, () => fill(ctx, "M21 2C21.5 9 32 13.5 32 25C32 32.5 27 37 20 37C13 37 8 32.5 8 25.5C8 19.5 11.5 16.5 12 10.5C15 12.5 16.5 15 16.8 18C20 14 21.8 8 21 2Z"));
  }),
  // refinery, no cracking/coking published: a single distillation column with trays and a slab
  "vt-refinery-simple": () => draw(S, (ctx) => {
    fill(ctx, "R7.4 6 9 30", "E11.9 6 4.5 3.2", "R3 33.6 34 3.4", "R21 20 14 15", "E28 20 7 2.8");
    cut(ctx, "R7 12 9.8 1.9", "R7 18 9.8 1.9", "R7 24 9.8 1.9", "R20.6 25.6 14.8 1.9");
    line(ctx, 2.2, "M16 9L24 9L24 18");
  }),
  // plant without crude distillation (downstream units only): a squat drum on a slab, no column
  "vt-refinery-downstream": () => draw(S, (ctx) => {
    fill(ctx, "O13 16 9.6", "O29.4 21 7", "R3 33.6 34 3.4");
    line(ctx, 2.5, "M6 21L6 34", "M13 25L13 34", "M20 21L20 34", "M24.6 26L24.6 34", "M34.2 26L34.2 34");
    cutLine(ctx, 1.9, "M3.4 16L22.6 16", "M22.4 21L36.4 21");
  }),
  // LNG shipyard: gantry crane (two legs + boom, the real silhouette a
  // shipbuilding yard reads as from above) over a hull on the ways below —
  // deliberately NOT vt-tanker/vt-cargo (a BUILD site, not a vessel
  // position; per SYMBOLS NOT DOTS this must read as a different kind)
  "vt-shipyard": () => draw(S, (ctx) => {
    fill(ctx, "R3.4 3 33.2 5", "R4.6 7 3.8 30", "R31.6 7 3.8 30", "R18.8 7 2.4 6");
    fill(ctx, "M10.4 24.6L29.6 24.6L27.4 33.4L13.4 33.4Z", "R20.6 17.6 6.4 7.6", "R12.6 20.6 6 4.6", "R10.6 35 18.8 2.2");
  }),
  // ── instrument-procedure fixes (FAA chart symbology, components/
  //    FlightProcedures.tsx): the KIND of fix is the shape ──
  // RNAV waypoint / intersection: the four-point star of FAA plates
  "vt-fix-wpt": () => draw(S, (ctx, s) => {
    const m = s / 2, r = 12, w = 3.2;
    ctx.beginPath();
    ctx.moveTo(m, m - r); ctx.lineTo(m + w, m - w); ctx.lineTo(m + r, m); ctx.lineTo(m + w, m + w);
    ctx.lineTo(m, m + r); ctx.lineTo(m - w, m + w); ctx.lineTo(m - r, m); ctx.lineTo(m - w, m - w);
    ctx.closePath(); ctx.fill();
  }),
  // VHF/NDB navaid: VOR hexagon with its centre dot
  "vt-fix-nav": () => draw(S, (ctx, s) => {
    const m = s / 2, r = 11;
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let k = 0; k < 6; k++) {
      const a = Math.PI / 3 * k;
      const x = m + r * Math.cos(a), y = m + r * Math.sin(a);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, m, 2.6, 0, Math.PI * 2); ctx.fill();
  }),
  // final approach fix: the Maltese cross of the FAA profile view
  "vt-fix-faf": () => draw(S, (ctx, s) => {
    const m = s / 2, r = 12, n = 3.5;
    ctx.beginPath();
    for (let k = 0; k < 4; k++) {
      ctx.save(); ctx.translate(m, m); ctx.rotate(Math.PI / 2 * k);
      ctx.moveTo(0, 0); ctx.lineTo(-n * 1.6, -r); ctx.lineTo(n * 1.6, -r); ctx.closePath();
      ctx.restore();
    }
    ctx.fill();
  }),
};

// ── airport weather (2026-12-16, lib/airportWx.ts): station-model wind barbs ──
// Station circle at the canvas centre (the icon's rotation pivot), staff pointing
// up = north = INTO the wind; icon-rotate turns it to the reported direction.
// Feathers on the staff's right (northern-hemisphere station model): pennant 50 kt,
// barb 10 kt, half barb 5 kt; 0 = staff only (1-2 kt). One shape per 5-kt bucket.
function drawBarb(ctx: CanvasRenderingContext2D, s: number, kt: number): void {
  const m = s / 2, r = 4.8, top = 1.5, len = 9, gap = 2.9;
  ctx.beginPath(); ctx.arc(m, m, r, 0, Math.PI * 2); ctx.fill();
  ctx.lineWidth = 2.4; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(m, m - r); ctx.lineTo(m, top); ctx.stroke();
  let rest = kt, y = top;
  const pennants = Math.floor(rest / 50); rest -= pennants * 50;
  const barbs = Math.floor(rest / 10); rest -= barbs * 10;
  for (let i = 0; i < pennants; i++) {
    ctx.beginPath(); ctx.moveTo(m, y); ctx.lineTo(m + len, y + 1.6); ctx.lineTo(m, y + 3.6); ctx.closePath(); ctx.fill();
    y += 4.3;
  }
  for (let i = 0; i < barbs; i++) { ctx.beginPath(); ctx.moveTo(m, y); ctx.lineTo(m + len, y - 2.4); ctx.stroke(); y += gap; }
  if (rest >= 5) {
    if (pennants === 0 && barbs === 0) y += gap; // a lone half barb sits in from the tip, so it never reads as a full one
    ctx.beginPath(); ctx.moveTo(m, y); ctx.lineTo(m + len / 2, y - 1.2); ctx.stroke();
  }
}
for (let kt = 0; kt <= 95; kt += 5) shapes[`vt-wxbarb-${kt}`] = () => draw(S, (ctx, s) => drawBarb(ctx, s, kt));
// calm: the station model's double circle
shapes["vt-wxbarb-calm"] = () => draw(S, (ctx, s) => {
  const m = s / 2;
  ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(m, m, 8, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(m, m, 3.6, 0, Math.PI * 2); ctx.fill();
});
// variable (VRB): the station circle inside a ring with an arrowhead, no direction
shapes["vt-wxbarb-vrb"] = () => draw(S, (ctx, s) => {
  const m = s / 2;
  ctx.beginPath(); ctx.arc(m, m, 4.2, 0, Math.PI * 2); ctx.fill();
  ctx.lineWidth = 2; ctx.lineCap = "round";
  ctx.beginPath(); ctx.arc(m, m, 9, -Math.PI * 0.35, Math.PI * 1.35); ctx.stroke();
  const a = -Math.PI * 0.35, x = m + 9 * Math.cos(a), y = m + 9 * Math.sin(a);
  ctx.beginPath(); ctx.moveTo(x + 3.2, y + 1.2); ctx.lineTo(x - 0.6, y - 3); ctx.lineTo(x - 1.8, y + 2.6); ctx.closePath(); ctx.fill();
});
// no wind group in the report: the station circle alone
shapes["vt-wxbarb-nowind"] = () => draw(S, (ctx, s) => {
  const m = s / 2;
  ctx.beginPath(); ctx.arc(m, m, 4.6, 0, Math.PI * 2); ctx.fill();
});

// ── TWO-TONE symbols (2026-12-28: "it hard to tell like the dam"): the thing itself in the
// feature's colour, its WATER always in the family's water blue. One flat colour cannot
// show a wall holding water back. The map asks for "<name>~<colour>" (twoToneIcon) and
// answerMissing draws that picture the first time a tile needs it: a handful per layer, since
// these layers colour by class. The plain name is the same drawing as a one-colour field.
export const WATER_COLOR = "#86d4ff";
const twoTone: Record<string, { body: Painter; water: Painter }> = {
  // US dams (lib/dams.ts): the reservoir stands high on the left, the river runs low on the
  // right. The wall says which type the NID codes; its colour carries hazard potential.
  // embankment (earth / rockfill): a broad mound with long slopes
  "vt-dam-embankment": {
    body: (ctx) => fill(ctx, "M8 36.6L16.8 7L23 7L33.4 36.6Z"),
    water: (ctx) => {
      fill(ctx, "M2.4 12.6Q5 10 8 12.6Q10.4 14.6 12 13.4L5.2 36.6L2.4 36.6Z", "M34.6 33.4Q36 32.6 38 33.4L38 36.6L35.8 36.6Z");
      cutLine(ctx, 1.8, "M2 20Q4.6 17.6 7.4 20Q9 21 10.6 20.4");
      line(ctx, 3.4, "M30.6 20.6Q36 21 36 31");
    },
  },
  // concrete / masonry gravity: a vertical face to the water, a steep straight back
  "vt-dam-concrete": {
    body: (ctx) => fill(ctx, "M15.8 4.4L23 4.4L23 10.4L29 36.6L15.8 36.6Z"),
    water: (ctx) => {
      fill(ctx, "M2.4 11.4Q5 8.8 8 11.4Q11 14 13 11.8L13 36.6L2.4 36.6Z", "M30.6 33Q34 31 38 33L38 36.6L31.6 36.6Z");
      cutLine(ctx, 1.8, "M2 18.8Q5 16.2 8 18.8Q11 21.4 13.4 19.2");
      line(ctx, 3.6, "M27.6 17Q34.4 17.4 34.6 31");
    },
  },
  // arch: a thin shell bowed toward the reservoir
  "vt-dam-arch": {
    body: (ctx) => fill(ctx, "M18.6 4.4L25 4.4Q18 20.6 25 36.6L18 36.6Q11.6 20.6 18.6 4.4Z"),
    water: (ctx) => {
      fill(ctx, "M2.4 11.4Q5 8.8 8 11.4Q11 14 13.4 11.6Q10.4 24 14.8 36.6L2.4 36.6Z", "M27.4 33Q32 31 38 33L38 36.6L28.4 36.6Z");
      cutLine(ctx, 1.8, "M2 18.8Q5 16.2 8 18.8Q10.6 21 12.4 19.4");
      line(ctx, 3.6, "M24.4 15.6Q33.6 16 33.8 31");
    },
  },
  // other or type not stated: the wall in outline only
  "vt-dam-other": {
    body: (ctx) => line(ctx, 2.6, "M17.4 5.8L23.4 5.8L33 35.2L17.4 35.2Z"),
    water: (ctx) => {
      fill(ctx, "M2.4 11.4Q5 8.8 8 11.4Q11 14 13 11.8L13 36.6L2.4 36.6Z");
      cutLine(ctx, 1.8, "M2 18.8Q5 16.2 8 18.8Q11 21.4 13.4 19.2");
    },
  },
  // river gauge: a staff gauge's painted board standing in the river (never rotated)
  "vt-gauge": {
    body: (ctx) => {
      fill(ctx, "R12.6 2.6 14.8 27.4");
      cutLine(ctx, 2, "M20.6 7.4L27.4 7.4", "M17 12.6L27.4 12.6", "M20.6 17.8L27.4 17.8", "M17 23L27.4 23");
      cut(ctx, "M2 27.6Q8 23.6 14 27.6Q20 31.6 26 27.6Q32 23.6 38 27.6L38 31L2 31Z");
    },
    water: (ctx) => { wave(ctx, 30.4, 3, 37, 3, 2); wave(ctx, 36, 3, 37, 2.8, 1.8); },
  },
  // ocean buoy: a light on a braced mast over a float, leaning in the swell
  "vt-buoy": {
    body: (ctx) => {
      ctx.save(); ctx.translate(20, 30); ctx.rotate(0.14); ctx.translate(-20, -30);
      fill(ctx, "M7.4 24L32.6 24L29 32L11 32Z", "R17.6 2.4 4.8 6");
      line(ctx, 2.6, "M18.4 8.6L12 24", "M21.6 8.6L28 24", "M15 17L25 17", "M15.4 9.4L24.6 9.4");
      ctx.restore();
      cut(ctx, "M2 29.4Q8 26 14 29.4Q20 32.8 26 29.4Q32 26 38 29.4L38 34L2 34Z");
    },
    water: (ctx) => wave(ctx, 33.6, 3, 37, 3.2, 2),
  },
  // tide / water-level gauge (lib/tideGauges.ts): a rise-and-fall arrow between two marks over the sea
  "vt-tide-gauge": {
    body: (ctx) => {
      line(ctx, 3.2, "M20 8L20 18");
      fill(ctx, "M20 1.6L27 9.4L13 9.4Z", "M20 24.4L27 16.6L13 16.6Z");
      line(ctx, 2.6, "M3.6 5L9 5", "M3.6 21L9 21", "M31 5L36.4 5", "M31 21L36.4 21");
    },
    water: (ctx) => { wave(ctx, 29.6, 3, 37, 3.2, 2); wave(ctx, 36, 3, 37, 3, 1.8); },
  },
};
for (const [name, p] of Object.entries(twoTone)) shapes[name] = () => draw(S, (ctx, s) => { p.body(ctx, s); p.water(ctx, s); });
/** icon-image for a two-tone layer: `icon` and `color` are names/hex strings or expressions giving them. */
export function twoToneIcon(icon: unknown, color: unknown): unknown[] {
  return ["concat", icon, "~", color];
}

const OUTLINE_RGB = [11, 18, 32], OUTLINE_UNITS = 2.2;
const rgbOf = (hex: string): number[] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
/** The two-tone picture at `px` pixels: dark outline round everything, water blue, then the thing itself. */
function twoTonePicture(name: string, color: string, px: number): ImageData | null {
  const p = twoTone[name];
  if (!p || !/^#[0-9a-f]{6}$/i.test(color)) return null;
  const scale = px / S;
  const body = draw(S, p.body, scale).data, img = draw(S, p.water, scale), water = img.data.slice();
  for (let i = 3; i < body.length; i += 4) img.data[i] = Math.max(body[i], water[i]);
  toDistanceField(img, scale);
  const main = rgbOf(color), wet = rgbOf(WATER_COLOR), d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const b = body[i + 3] / 255, w = water[i + 3] / 255;
    const rim = Math.max(0, Math.min(1, (OUTLINE_UNITS - (0.75 - d[i + 3] / 255) * 8) * scale + 0.5));
    for (let c = 0; c < 3; c++) d[i + c] = (OUTLINE_RGB[c] * (1 - w) + wet[c] * w) * (1 - b) + main[c] * b;
    d[i + 3] = 255 * Math.max(rim, w, b);
  }
  return img;
}

/** A shape's coverage at any size, for the standing symbols of the tilted map (lib/standingSymbols.ts):
 *  one-colour shapes are cut from their distance field, two-tone ones are drawn, body and water apart. */
export interface SymbolCoverage { size: number; body: Uint8ClampedArray; water: Uint8ClampedArray | null }
export function symbolCoverage(name: string, scale: number): SymbolCoverage | null {
  const size = Math.round(S * scale), two = twoTone[name];
  if (two) return { size, body: draw(S, two.body, size / S).data, water: draw(S, two.water, size / S).data };
  const f = rasterOf(name);
  if (!f) return null;
  const body = new Uint8ClampedArray(size * size * 4), n = f.width, k = n / size, slope = 8 * (size / S);
  const at = (x: number, y: number) => f.data[(Math.max(0, Math.min(n - 1, y)) * n + Math.max(0, Math.min(n - 1, x))) * 4 + 3];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const u = (x + 0.5) * k - 0.5, v = (y + 0.5) * k - 0.5, i = Math.floor(u), j = Math.floor(v), p = u - i, q = v - j;
    const d = (at(i, j) * (1 - p) + at(i + 1, j) * p) * (1 - q) + (at(i, j + 1) * (1 - p) + at(i + 1, j + 1) * p) * q;
    body[(y * size + x) * 4 + 3] = 255 * Math.max(0, Math.min(1, (d / 255 - 0.75) * slope + 0.5));
  }
  return { size, body, water: null };
}

/** One raster per shape for the whole session: the map registration, the
 *  legend, a second map (the landing globe, the procedures panel) and a
 *  re-registration after a lost WebGL context all read the same pixels
 *  instead of drawing the shape again. Callers only read it: maplibre's
 *  addImage copies the bytes, iconDataURL putImageData's them. */
const rasterCache = new Map<string, ImageData>();
function rasterOf(name: string): ImageData | null {
  const hit = rasterCache.get(name);
  if (hit) return hit;
  const make = shapes[name];
  if (!make) return null;
  const img = toDistanceField(make());
  rasterCache.set(name, img);
  return img;
}

// ── status-marked variants of the asset point symbols (lib/assetStatus.ts STATUS_MARK) ──
// "<kind icon>--<status>": the kind's silhouette with a small mark in its top-right corner,
// cut free of the silhouette so it reads on every shape. One mark per status, so two
// statuses whose colours are close are still told apart by shape (lead's rule 2026-12-08).
function paintMark(ctx: CanvasRenderingContext2D, s: number, mark: StatusMark): void {
  if (mark === "none") return;
  const cx = s - 8, cy = 8, r = 6;
  ctx.save();
  ctx.globalCompositeOperation = "destination-out";            // clear a halo so the mark stands apart
  ctx.beginPath(); ctx.arc(cx, cy, r + 2.5, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
  ctx.lineWidth = 2.6; ctx.lineCap = "round";
  ctx.beginPath();
  if (mark === "disc") { ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill(); }
  else if (mark === "ring") { ctx.arc(cx, cy, r - 1.2, 0, Math.PI * 2); ctx.stroke(); }
  else if (mark === "triangle") { ctx.moveTo(cx, cy - r); ctx.lineTo(cx + r, cy + r - 1); ctx.lineTo(cx - r, cy + r - 1); ctx.closePath(); ctx.fill(); }
  else if (mark === "plus") { ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy + r); ctx.stroke(); }
  else if (mark === "bar") { ctx.lineWidth = 3.4; ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.stroke(); }
  else if (mark === "cross") { ctx.moveTo(cx - r + 1, cy - r + 1); ctx.lineTo(cx + r - 1, cy + r - 1); ctx.moveTo(cx + r - 1, cy - r + 1); ctx.lineTo(cx - r + 1, cy + r - 1); ctx.stroke(); }
}
for (const base of Object.keys(shapes).filter((n) => n.startsWith("vt-plat-") || n.startsWith("vt-well-"))) {
  let coverage: Uint8ClampedArray | null = null; // the kind's own drawing, kept for its marked variants (the raster cache holds the field)
  const drawBase = shapes[base];
  shapes[base] = () => { const img = drawBase(); coverage = img.data.slice(); return img; };
  for (const [status, mark] of Object.entries(STATUS_MARK)) {
    shapes[statusIconName(base, status)] = () => {
      if (!coverage) shapes[base]();
      return draw(S, (ctx) => {
        const img = ctx.getImageData(0, 0, S * ICON_SCALE, S * ICON_SCALE);
        img.data.set(coverage!);
        ctx.putImageData(img, 0, 0);
        paintMark(ctx, S, mark);
      });
    };
  }
}

/** Names of every registry shape (tests; the legend/map parity checks). */
export function iconNames(): string[] {
  return Object.keys(shapes);
}

/** the part of a maplibre map the registry needs */
interface IconMap {
  hasImage?(id: string): boolean;
  addImage?(id: string, img: ImageData, o: { sdf?: boolean; pixelRatio: number }): unknown;
  on?(type: string, fn: (e: { id: string }) => void): unknown;
}

/** Add the image a style asks for by name: a registry shape, or a two-tone picture. */
function addIcon(map: IconMap, id: string): void {
  if (!map.hasImage || !map.addImage || map.hasImage(id)) return;
  const [name, color] = id.split("~");
  if (color === undefined) {
    const field = rasterOf(name);
    if (field) map.addImage(id, field, { sdf: true, pixelRatio: ICON_SCALE });
    return;
  }
  // a plain picture is not redrawn per zoom: enough pixels for size 0.8 on this screen
  const px = Math.round(Math.max(32, Math.min(96, S * 0.8 * surfacePixelRatio())));
  const img = twoTonePicture(name, color, px);
  if (img) map.addImage(id, img, { pixelRatio: px / S });
}

const answering = new WeakSet<object>();
/** maplibre asks for an image it lacks while it lays a tile out, and takes one added in the
 *  handler: each symbol is drawn when the first tile needs it, two-tone ones in their colour. */
function answerMissing(map: IconMap): void {
  if (!map.on || answering.has(map)) return;
  answering.add(map);
  map.on("styleimagemissing", (e: { id: string }) => {
    if (e.id.startsWith("vt-") && !e.id.includes("^")) addIcon(map, e.id);   // "^": lib/standingSymbols.ts draws it
  });
}

/** Register all SDF icons on a maplibre map (idempotent). */
export function registerIcons(map: any) {
  answerMissing(map);
  for (const name of Object.keys(shapes)) addIcon(map, name);
}

/** registerIcons for the live map: symbols on demand at once, the rest of the registry in
 *  short idle slices, so the page never pays for the whole registry in one task. */
export function serveIcons(map: IconMap): void {
  answerMissing(map);
  const names = Object.keys(shapes);
  const later = (fn: () => void) => (typeof requestIdleCallback === "function" ? requestIdleCallback(fn, { timeout: 300 }) : setTimeout(fn, 50));
  const slice = () => {
    const end = performance.now() + 5;
    try { while (names.length && performance.now() < end) addIcon(map, names.pop()!); } catch { return; /* map removed */ }
    if (names.length) later(slice);
  };
  later(slice);
}

/** Render a registry shape to a tinted data-URL for the LEGEND, the Layers
 *  list, the tapped card and any other UI. Reads the SAME distance field the
 *  map registers, cut at the edge the way maplibre's shader cuts it, in
 *  icon-color — the page and the map are the same source of truth by
 *  construction and can never diverge (DESIGN.md legend rule). `out` is the
 *  size in CSS pixels; the picture carries LEGEND_SCALE times that, so it is
 *  sharp on a phone. Cached per (name,color): the legend re-renders freely. */
const LEGEND_SCALE = 3;
const iconUrlCache = new Map<string, string>();
export function iconDataURL(name: string, color: string, out = 18): string {
  const key = `${name}|${color}|${out}`;
  const hit = iconUrlCache.get(key);
  if (hit) return hit;
  const px = Math.round(out * LEGEND_SCALE);
  const toned = twoTonePicture(name, color, px);
  if (toned) {
    const t = document.createElement("canvas");
    t.width = t.height = px;
    t.getContext("2d", ICON_CANVAS_2D)!.putImageData(toned, 0, 0);
    const url = t.toDataURL();
    iconUrlCache.set(key, url);
    return url;
  }
  const field = rasterOf(name);
  if (!field) return "";
  const size = field.width;
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d", ICON_CANVAS_2D)!;
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, size, size);
  const img = ctx.getImageData(0, 0, size, size);
  // one output pixel of ramp across the edge (alpha 0.75; 1/8 per grid unit = ICON_SCALE pixels)
  const slope = 8 * ICON_SCALE * Math.min(1, px / size);
  for (let i = 3; i < img.data.length; i += 4) {
    img.data[i] = Math.round(img.data[i] * Math.max(0, Math.min(1, (field.data[i] / 255 - 0.75) * slope + 0.5)));
  }
  ctx.putImageData(img, 0, 0);
  const o = document.createElement("canvas");
  o.width = o.height = px;
  const octx = o.getContext("2d", ICON_CANVAS_2D)!;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(c, 0, 0, px, px);
  const url = o.toDataURL();
  iconUrlCache.set(key, url);
  return url;
}

export const AIRCRAFT_ICON: Record<AircraftClass, string> = {
  jet: "vt-jet", turboprop: "vt-prop", piston: "vt-prop",
  helicopter: "vt-heli", unknown: "vt-plane",
};

export const VESSEL_ICON: Record<VesselClass, string> = {
  tanker: "vt-tanker", cargo: "vt-cargo", passenger: "vt-passenger",
  fishing: "vt-boat", tug: "vt-boat", other: "vt-boat",
};

/** Strategic-site category (raw id from datacore/sites) -> silhouette. */
export const SITE_ICON: Record<string, string> = {
  port: "vt-port", tank_farm: "vt-tank", steel_mill: "vt-mill",
};

/** Power-plant fuel code (datacore/powerplants) -> silhouette + color. */
export const POWER_FUEL_ICON: Record<string, string> = {
  nuclear: "vt-nuclear", coal: "vt-coal", gas: "vt-gas", oil: "vt-oil",
  hydro: "vt-hydro", wind: "vt-wind", solar: "vt-solar", biomass: "vt-biomass",
  other: "vt-power",
};
export const POWER_FUEL_COLOR: Record<string, string> = {
  nuclear: tokenColor("--accent-purple"), coal: "#94a3b8", gas: tokenColor("--accent-orange"), oil: "#ff8a5c",
  hydro: "#4d9fff", wind: tokenColor("--accent-bright"), solar: "#fde047", biomass: "#4ade80",
  other: "#6680a0",
};
export const POWER_FUEL_LABEL: Record<string, string> = {
  nuclear: "Nuclear", coal: "Coal", gas: "Gas", oil: "Oil",
  hydro: "Hydro", wind: "Wind", solar: "Solar", biomass: "Biomass",
  other: "Other",
};

/** EIA-860 energy-source code (HIFLD PRIM_FUEL) -> canonical fuel key above.
 *  Anything not listed falls through to "other" (vt-power / gray). */
export const EIA_FUEL_TO_CANON: Record<string, string> = {
  SUN: "solar", WND: "wind", WAT: "hydro", NUC: "nuclear",
  NG: "gas", OG: "gas", BFG: "gas", RG: "gas", SGC: "gas",
  BIT: "coal", SUB: "coal", LIG: "coal", RC: "coal", WC: "coal", PC: "coal",
  DFO: "oil", RFO: "oil", KER: "oil", JF: "oil", WO: "oil",
  LFG: "biomass", WDS: "biomass", OBG: "biomass", MSW: "biomass", BLQ: "biomass",
  AB: "biomass", OBS: "biomass", OBL: "biomass", WDL: "biomass", SLW: "biomass", TDF: "biomass",
};
/** EIA-860 energy-source code -> precise human label (popup text). Covers the
 *  codes above plus the ones that fold to "other" for the icon but deserve an
 *  exact name in the detail card. */
export const EIA_FUEL_LABEL: Record<string, string> = {
  SUN: "Solar", WND: "Wind", WAT: "Hydro", NUC: "Nuclear",
  NG: "Natural gas", OG: "Other gas", BFG: "Blast-furnace gas", RG: "Refinery gas", SGC: "Coal-gas",
  BIT: "Bituminous coal", SUB: "Subbituminous coal", LIG: "Lignite coal", RC: "Refined coal",
  WC: "Waste coal", PC: "Petroleum coke",
  DFO: "Distillate fuel oil", RFO: "Residual fuel oil", KER: "Kerosene", JF: "Jet fuel", WO: "Waste oil",
  LFG: "Landfill gas", WDS: "Wood/wood waste", OBG: "Other biomass gas", MSW: "Municipal solid waste",
  BLQ: "Black liquor", AB: "Agricultural byproduct", OBS: "Other biomass solid", OBL: "Other biomass liquid",
  WDL: "Wood-waste liquid", SLW: "Sludge waste", TDF: "Tire-derived fuel",
  GEO: "Geothermal", MWH: "Battery storage", WH: "Waste heat", PUR: "Purchased steam",
};

/** FIRMS confidence (low/nominal/high) -> marker tint. */
export const FIRE_CONFIDENCE_COLOR: Record<string, string> = {
  low: "#fde047", nominal: "#fb923c", high: "#ff3b30",
};

// ── nuclear-test emplacement classification (catalog `t` codes from the
// "Nuclear Explosions 1945-1998" / SIPRI-Johnston dataset; every code that
// appears in datacore/nuclear_tests.json is mapped explicitly — the test
// suite asserts full coverage so a future data refresh can't silently fall
// through to the default) ──
export type NukeEmplacement = "air" | "ground" | "water" | "underground";

const NUKE_TYPE_TO_CLASS: Record<string, NukeEmplacement> = {
  // lofted / free-air bursts
  ATMOSPH: "air", AIRDROP: "air", BALLOON: "air", ROCKET: "air", SPACE: "air",
  // land-surface and tower shots (CRATER = detonated IN a crater, at the
  // surface — per the FOA key, not a buried emplacement)
  TOWER: "ground", SURFACE: "ground", CRATER: "ground",
  // at/under the water surface
  BARGE: "water", SHIP: "water", WATERSUR: "water", "WATER SU": "water", UW: "water",
  // buried emplacements (shaft/tunnel/gallery variants; MINE = Soviet KLIVAZH)
  SHAFT: "underground", "SHAFT/GR": "underground", "SHAFT/LG": "underground",
  TUNNEL: "underground", GALLERY: "underground", UG: "underground", MINE: "underground",
};

/** Catalog emplacement code -> symbol class ("ground" when unrecognized —
 *  visually neutral, and the coverage test keeps the table complete). */
export function classifyNukeTest(t?: string | null): NukeEmplacement {
  return NUKE_TYPE_TO_CLASS[String(t || "").toUpperCase().trim()] || "ground";
}

export const NUKE_CLASS_ICON: Record<NukeEmplacement, string> = {
  air: "vt-nuke-air", ground: "vt-nuke-ground",
  water: "vt-nuke-water", underground: "vt-nuke-ug",
};
export const NUKE_CLASS_LABEL: Record<NukeEmplacement, string> = {
  air: "Airburst test", ground: "Surface/tower test",
  water: "Water test", underground: "Underground test",
};
/** Testing-state palette (shared by the map layer and the legend chips). */
export const NUKE_COUNTRY_COLOR: Record<string, string> = {
  USA: "#60a5fa", USSR: "#f87171", FRANCE: "#c084fc", UK: "#4ade80",
  CHINA: "#fbbf24", INDIA: "#fb923c", PAKIST: "#2dd4bf",
};

// ── ambient-radiation display bands (DISPLAY BUCKETS of the measured gamma
// dose rate, µSv/h — band edges are presentation choices stated in the
// legend, not health thresholds; typical natural background is roughly
// 0.05-0.3 µSv/h varying with geology and altitude). CPM-only stations
// (some EPA RadNet monitors publish count rates, no dose) get a neutral
// tint — we never convert CPM to dose. ──
export const RADIATION_BANDS: Array<{ max: number; color: string; label: string }> = [
  { max: 0.15, color: "#4ade80", label: "< 0.15 µSv/h" },
  { max: 0.30, color: "#fde047", label: "0.15–0.30 µSv/h" },
  { max: 1.00, color: "#fb923c", label: "0.30–1.0 µSv/h" },
  { max: Infinity, color: "#f87171", label: "> 1.0 µSv/h" },
];
export const RADIATION_CPM_COLOR = "#94a3b8";

// PFAS (UCMR5) marker tint — bucketed by the COUNT of distinct PFAS analytes
// detected at a system (a FACT: "how many different compounds"), never a
// concentration/risk threshold (that would require ladder-gate-2
// validation this layer does not carry — see server/pfas.ts's caveat).
export const PFAS_COUNT_BANDS: Array<{ max: number; color: string; label: string }> = [
  { max: 1, color: "#fde047", label: "1 analyte detected" },
  { max: 3, color: "#fb923c", label: "2–3 analytes detected" },
  { max: Infinity, color: "#f87171", label: "4+ analytes detected" },
];

/** Nuclear fuel-cycle facility category (datacore/nuclear_facilities.json
 *  `cat` values, exactly) -> tint. Shared by layer + legend. */
export const NUKE_FACILITY_COLOR: Record<string, string> = {
  "Enrichment plant": "#fbbf24",
  "Reprocessing site": "#fb923c",
  "Waste repository": "#a78bfa",
  "Test site": "#f87171",
  "Weapons-complex site": "#ef4444",
  "Nuclear facility": "#94a3b8",
};

/** INES level -> tint. The IAEA's own division: 4-7 are "accidents",
 *  1-3 are "incidents"; events Wikidata carries no INES rating for
 *  render gray "unrated" — we never infer a level. */
export function inesColor(level: number | null | undefined): string {
  const l = Number(level);
  if (!Number.isFinite(l) || l < 1) return "#94a3b8";
  if (l >= 7) return "#dc2626";
  if (l >= 6) return "#ef4444";
  if (l >= 5) return "#f87171";
  if (l >= 4) return "#fb923c";
  if (l >= 3) return "#fbbf24";
  if (l >= 2) return "#fde047";
  return "#a3e635";
}
export function radiationBandColor(uSvH: number | null | undefined, unit: string): string {
  if (unit !== "uSv/h" || uSvH == null || !Number.isFinite(uSvH)) return RADIATION_CPM_COLOR;
  for (const b of RADIATION_BANDS) if (uSvH < b.max) return b.color;
  return RADIATION_BANDS[RADIATION_BANDS.length - 1].color;
}

// Methane plume nearestAsset.kind -> tint (server/gemMethaneProximity.ts).
// Color carries WHICH catalogued asset registry matched, never a severity
// or risk claim — "unmatched" is not lower-priority, just geometrically
// farther than MATCH_RADIUS_KM from anything in either registry.
export type MethaneMatchKind = "oil_gas_extraction" | "coal_mine" | "unmatched";
export const METHANE_MATCH_COLOR: Record<MethaneMatchKind, string> = {
  oil_gas_extraction: "#fb923c", // amber — gas/oil
  coal_mine: "#78716c",          // stone — coal
  unmatched: "#64748b",          // slate — no nearby catalogued asset
};
export const METHANE_MATCH_LABEL: Record<MethaneMatchKind, string> = {
  oil_gas_extraction: "Near oil/gas extraction asset",
  coal_mine: "Near coal mine",
  unmatched: "No nearby catalogued asset",
};

// GEM coal-mine features (server/gemCoalMineFeatures.ts): category ->
// symbol, exactly the four "mine feature category" strings the release
// itself uses (never inferred beyond them — an unrecognized category falls
// back to the generic "other" glyph, honestly, rather than guessed).
export const COAL_CATEGORY_ICON: Record<string, string> = {
  "mine boundary": "vt-minepit",
  "ventilation system": "vt-minevent",
  "degasification system": "vt-minegas",
  other: "vt-mineinfra",
};
export const COAL_CATEGORY_LABEL: Record<string, string> = {
  "mine boundary": "Mine boundary",
  "ventilation system": "Ventilation system",
  "degasification system": "Degasification system",
  other: "Other mine infrastructure",
};
// coal grade -> tint (GEM's own "Coal Grade" column: Met/Thermal/Thermal &
// Met/"-"). A FACT about the catalogued coal, never an output or
// production claim.
export const COAL_GRADE_COLOR: Record<string, string> = {
  Met: "#78716c",             // stone — metallurgical/coking coal
  Thermal: "#f59e0b",         // amber — thermal/steam coal
  "Thermal & Met": "#a78bfa", // violet — dual-market
};
export const COAL_GRADE_UNKNOWN_COLOR = "#64748b"; // slate — grade not stated ("-")
export function coalGradeColor(grade?: string | null): string {
  if (grade && grade in COAL_GRADE_COLOR) return COAL_GRADE_COLOR[grade];
  return COAL_GRADE_UNKNOWN_COLOR;
}

// GEM coal terminals (server/gemCoalTerminals.ts): terminal type class ->
// symbol (matches CoalTerminalTypeClass exactly — an unrecognized/blank
// source value already normalizes server-side to "unstated", never guessed
// here).
export const COAL_TERMINAL_TYPE_ICON: Record<string, string> = {
  exports: "vt-coalexport",
  imports: "vt-coalimport",
  domestic: "vt-coalpile",
  mixed: "vt-coalmixed",
  unstated: "vt-coalunstated",
};
export const COAL_TERMINAL_TYPE_LABEL: Record<string, string> = {
  exports: "Exports",
  imports: "Imports",
  domestic: "Domestic only",
  mixed: "Mixed (multiple roles)",
  unstated: "Role not stated",
};
// GEM's own lifecycle "Status" column (7 values, live-verified exhaustive
// across the release) -> tint. A FACT about the catalogued terminal's
// lifecycle stage, never a throughput or output claim.
export const COAL_TERMINAL_STATUS_COLOR: Record<string, string> = {
  Operating: tokenColor("--accent-green"),    // green — active
  Construction: "#38bdf8", // sky — being built
  Proposed: "#a78bfa",     // violet — not yet committed
  Shelved: "#fbbf24",      // amber — paused, not abandoned
  Mothballed: "#78716c",   // stone — dormant but still exists
  Retired: "#64748b",      // slate — permanently closed
  Cancelled: "#f87171",    // red — never built / abandoned
};
export const COAL_TERMINAL_STATUS_UNKNOWN_COLOR = "#94a3b8"; // gray — status not stated
export function coalTerminalStatusColor(status?: string | null): string {
  if (status && status in COAL_TERMINAL_STATUS_COLOR) return COAL_TERMINAL_STATUS_COLOR[status];
  return COAL_TERMINAL_STATUS_UNKNOWN_COLOR;
}

// GEM iron ore mines (server/gemIronOreMines.ts): lowercase "Operating
// status" bucket (matches classifyMineStatus/IronOreMineStatus exactly,
// including "unknown" as one of GEM's own catalogued values, not just a
// fallback) -> tint. Same green-active/red-abandoned convention as
// COAL_TERMINAL_STATUS_COLOR above — a FACT about the catalogued mine's
// lifecycle stage, never a production or output claim.
export const IRON_ORE_STATUS_COLOR: Record<string, string> = {
  operating: tokenColor("--accent-green"),  // green — active
  proposed: "#a78bfa",   // violet — not yet committed
  mothballed: "#78716c", // stone — dormant but still exists
  retired: "#64748b",    // slate — permanently closed
  shelved: "#fbbf24",    // amber — paused, not abandoned
  cancelled: "#f87171",  // red — never built / abandoned
};
export const IRON_ORE_STATUS_UNKNOWN_COLOR = "#94a3b8"; // gray — GEM's own "unknown" bucket
export function ironOreStatusColor(status?: string | null): string {
  if (status && status in IRON_ORE_STATUS_COLOR) return IRON_ORE_STATUS_COLOR[status];
  return IRON_ORE_STATUS_UNKNOWN_COLOR;
}
export const IRON_ORE_STATUS_LABEL: Record<string, string> = {
  operating: "Operating",
  proposed: "Proposed",
  mothballed: "Mothballed",
  retired: "Retired",
  shelved: "Shelved",
  cancelled: "Cancelled",
  unknown: "Status not stated",
};

// GEM iron & steel plants (server/gemIronSteelPlants.ts): primary
// production TECHNOLOGY bucket (matches classifyProductionTechnology/
// SteelProductionTechnology exactly) -> tint. This release has no
// lifecycle status column, unlike coal_terminals/iron_ore_mines, so the
// color dimension here is the catalogued steelmaking route instead — a
// FACT about which reduction technology the plant uses, never an
// output/activity claim. Cooler tones for the lower-emission/green-
// steel-adjacent routes (DRI, EAF), warmer for the integrated BF/BOF
// route, consistent with no other layer's color convention (this is its
// own dimension, not a lifecycle-stage reuse).
export const IRON_STEEL_TECH_COLOR: Record<string, string> = {
  bf_bof: "#f97316", // orange — integrated blast-furnace/basic-oxygen route
  dri: "#22d3ee",    // cyan — direct-reduced-iron route
  eaf: "#4ade80",    // green — electric-arc (scrap-based) route
  if: "#a78bfa",     // violet — induction furnace
  other: "#94a3b8",  // gray — technology not stated / unspecified
};
export function ironSteelTechColor(tech?: string | null): string {
  if (tech && tech in IRON_STEEL_TECH_COLOR) return IRON_STEEL_TECH_COLOR[tech];
  return IRON_STEEL_TECH_COLOR.other;
}
export const IRON_STEEL_TECH_LABEL: Record<string, string> = {
  bf_bof: "Blast furnace / basic oxygen",
  dri: "Direct reduced iron",
  eaf: "Electric arc furnace",
  if: "Induction furnace",
  other: "Technology not stated",
};

// GEM steel-unit furnace type (server/gemIronSteelPlants.ts's
// SteelFurnaceType, joined from datacore/gem/steel_units.json by plant
// id) -> display label, for the iron_steel_plants detail panel's
// per-plant furnace-unit summary below.
export const FURNACE_TYPE_LABEL: Record<string, string> = {
  eaf: "Electric arc furnace",
  bof: "Basic oxygen furnace",
  induction: "Induction furnace",
  open_hearth: "Open hearth furnace",
};

export interface SteelFurnaceUnitLike {
  furnaceType: string;
  status: string;
  capacityTtpa: number | null;
}

/** Groups a plant's joined furnace units (server/gemIronSteelPlants.ts's
 *  SteelFurnaceUnit[]) by furnace type into one summary line per type:
 *  unit count, a status breakdown (GEM's own 8-value catalogued set, as
 *  stated — never collapsed to a single "active" bucket), and the
 *  combined stated capacity. The capacity sum is marked "partial"
 *  whenever not every unit in that group states a capacity, so it is
 *  never presented as covering the whole group. Returns [] for no units
 *  — never fabricates a summary line for an empty list. */
export function summarizeFurnaceUnits(units: SteelFurnaceUnitLike[] | null | undefined): string[] {
  if (!units || units.length === 0) return [];
  const byType = new Map<string, SteelFurnaceUnitLike[]>();
  for (const u of units) {
    const arr = byType.get(u.furnaceType);
    if (arr) arr.push(u);
    else byType.set(u.furnaceType, [u]);
  }
  const lines: string[] = [];
  for (const [type, us] of byType) {
    const label = FURNACE_TYPE_LABEL[type] || type;
    const statusCounts = new Map<string, number>();
    let capSum = 0;
    let capKnown = 0;
    for (const u of us) {
      statusCounts.set(u.status, (statusCounts.get(u.status) || 0) + 1);
      if (u.capacityTtpa != null) {
        capSum += u.capacityTtpa;
        capKnown++;
      }
    }
    const statusStr = [...statusCounts.entries()].map(([s, n]) => `${n} ${s}`).join(", ");
    const capStr = capKnown > 0
      ? `, ${kilotonnesWords(capSum)}${capKnown < us.length ? ` (capacity known for ${capKnown}/${us.length})` : ""}`
      : "";
    lines.push(`${us.length}x ${label} (${statusStr})${capStr}`);
  }
  return lines;
}

// GEM chemical plants (server/gemChemicals.ts): primary FEEDSTOCK FAMILY
// bucket (matches classifyFeedstockFamily/ChemicalFeedstockFamily exactly).
// This release, like iron_steel_plants, has no lifecycle status column, and
// its "Primary products" field was screened and rejected as the color
// dimension (68 distinct free-text combinations, no clean small bucket
// set — research/open_questions.md's dated GEM-suite backlog entry) — so
// "Feedstock" is used instead, a FACT about the catalogued feedstock, never
// an output/activity claim. Warmer tones for the higher-carbon-intensity
// routes (coal, petroleum), cooler for the lower-carbon ones (low_carbon),
// consistent with no other layer's color convention (its own dimension,
// not a lifecycle-stage reuse).
export const CHEMICAL_FEEDSTOCK_COLOR: Record<string, string> = {
  coal: "#f87171",        // red — highest-carbon-intensity solid feedstock
  natural_gas: "#fbbf24", // amber — dominant gas feedstock
  petroleum: "#f97316",   // orange — liquid petroleum-derived feedstocks
  ngl: "#a78bfa",         // violet — natural gas liquids
  low_carbon: "#4ade80",  // green — green hydrogen/biomass/bioethanol/CO2
  other: "#94a3b8",       // gray — feedstock not stated / downstream chemical
};
export function chemicalFeedstockColor(family?: string | null): string {
  if (family && family in CHEMICAL_FEEDSTOCK_COLOR) return CHEMICAL_FEEDSTOCK_COLOR[family];
  return CHEMICAL_FEEDSTOCK_COLOR.other;
}
export const CHEMICAL_FEEDSTOCK_LABEL: Record<string, string> = {
  coal: "Coal",
  natural_gas: "Natural gas",
  petroleum: "Petroleum-liquid",
  ngl: "Natural gas liquids",
  low_carbon: "Low-carbon (H2/biomass/CO2)",
  other: "Feedstock not stated / downstream chemical",
};

// GEM LNG carrier shipyards (server/gemLngCarriers.ts): color dimension is
// the catalogued "Shipbuilder yard country/area" — a genuinely small,
// real bucket set here (live-verified this session: only 12 distinct
// countries build LNG carriers at all, and South Korea alone accounts for
// 831 of 1,125 located carriers across 6 of the 32 yards — a real, extreme
// concentration worth surfacing, not an artifact of the bucketing). The
// top 3 shipbuilding nations get their own color; every other country
// (Russia/France/Spain/US/Finland/Italy/Germany/Singapore/Norway — 9
// countries, 44 carriers combined) buckets to "other" rather than being
// split into 9 near-invisible single-color legend rows.
export type LngShipyardCountryTier = "south_korea" | "china" | "japan" | "other";
export const LNG_SHIPYARD_COUNTRY_COLOR: Record<LngShipyardCountryTier, string> = {
  south_korea: "#fbbf24", // amber — dominant shipbuilding nation (831 of 1,125 carriers)
  china: "#f87171",       // red
  japan: "#60a5fa",       // blue
  other: "#94a3b8",       // gray — every other shipbuilding nation, pooled
};
export function lngShipyardCountryTier(country?: string | null): LngShipyardCountryTier {
  if (country === "South Korea") return "south_korea";
  if (country === "China") return "china";
  if (country === "Japan") return "japan";
  return "other";
}
export const LNG_SHIPYARD_COUNTRY_LABEL: Record<LngShipyardCountryTier, string> = {
  south_korea: "South Korea",
  china: "China",
  japan: "Japan",
  other: "Other shipbuilding nation",
};

/** USGS-convention magnitude -> marker tint (M2.5 green through M6+ red).
 *  Bucket edges match USGS's own ShakeMap intensity palette; a null/missing
 *  magnitude (rare — automatic events pre-review) tints as the lowest band
 *  rather than guessing a value. */
export function quakeMagnitudeColor(mag: number | null | undefined): string {
  const m = typeof mag === "number" && Number.isFinite(mag) ? mag : 0;
  if (m >= 6) return "#ff3b3b";
  if (m >= 5) return "#ff8c42";
  if (m >= 4) return "#ffd23f";
  return "#8bc34a";
}

/** USGS Volcano Hazards Program alert-level color code — used AS REPORTED
 *  by the feed (server/usgsVolcanoes.ts's `colorCode` field), never
 *  re-derived from `alertLevel` client-side (one source of truth, matches
 *  the feed's own NORMAL=GREEN/ADVISORY=YELLOW/WATCH=ORANGE/WARNING=RED
 *  scheme). Falls back to a neutral gray for an unrecognized/missing code
 *  rather than guessing. */
export function volcanoAlertColor(colorCode: string | null | undefined): string {
  switch (String(colorCode || "").toUpperCase()) {
    case "RED": return "#ff3b3b";
    case "ORANGE": return "#ff8c42";
    case "YELLOW": return "#ffd23f";
    case "GREEN": return "#8bc34a";
    default: return "#9aa5b1";
  }
}

/** EPA CAMD CEMS ground-truth utilization (server/epaCamd.ts): fraction of
 *  possible unit-hours a facility actually operated in the archived quarter
 *  (sumOpTime / (unitCount x hours-in-quarter)). Pure calendar math, no
 *  network — the quarter's own hour count, accounting for real month
 *  lengths (not a fixed 91-day assumption). */
export function camdQuarterHours(year: number, quarter: number): number {
  const startMonth = (quarter - 1) * 3;
  const start = Date.UTC(year, startMonth, 1);
  const end = Date.UTC(year, startMonth + 3, 1);
  return ((end - start) / 86_400_000) * 24;
}

export function camdUtilizationPct(
  sumOpTime: number | null | undefined, unitCount: number | null | undefined,
  year: number, quarter: number,
): number | null {
  if (!unitCount || typeof sumOpTime !== "number" || !Number.isFinite(sumOpTime)) return null;
  const hours = camdQuarterHours(year, quarter) * unitCount;
  return hours > 0 ? sumOpTime / hours : null;
}

/** Utilization tier tint — same low-to-high, blue-to-red convention as
 *  quakeMagnitudeColor above. A null pct (missing sumOpTime/unitCount)
 *  tints as the lowest band rather than guessing a value. */
export function camdUtilizationColor(pct: number | null | undefined): string {
  const p = typeof pct === "number" && Number.isFinite(pct) ? pct : 0;
  if (p >= 0.75) return "#ff3b3b";
  if (p >= 0.5) return "#ffd23f";
  if (p >= 0.25) return "#8bc34a";
  return "#4d9fff";
}

/** NRC daily reactor-status tier tint (server/nrcReactorStatus.ts's
 *  PlantPowerStatus) — a DATA-DRIVEN operating-status dimension, not fuel
 *  type (unlike the static powerplants layer's fuelColor). Green = full
 *  power, amber = reduced, red = outage, gray = no reading reported today
 *  (never guessed as either full or down). */
export function nrcReactorStatusColor(status: string | null | undefined): string {
  if (status === "full") return tokenColor("--accent-green");
  if (status === "reduced") return tokenColor("--accent-orange");
  if (status === "outage") return "#ff3b3b";
  return "#94a3b8"; // "unknown" or unrecognized
}

/** Project a short velocity-vector endpoint from position/heading/speed.
 *  Length scales with speed (capped) — pure math, cheap for 10k features. */
export function velocityEndpoint(lat: number, lon: number, headingDeg: number,
                                 speedMs: number | null, scaleKmPerMs = 0.06): [number, number] {
  const speed = Math.min(speedMs || 0, 350);
  const km = Math.max(2, speed * scaleKmPerMs * 10);
  const rad = (headingDeg * Math.PI) / 180;
  const dLat = (km / 111.32) * Math.cos(rad);
  const dLon = (km / (111.32 * Math.max(0.1, Math.cos((lat * Math.PI) / 180)))) * Math.sin(rad);
  return [lon + dLon, lat + dLat];
}
