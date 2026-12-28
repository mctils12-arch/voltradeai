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
import { STATUS_MARK, statusIconName, type StatusMark } from "./assetStatus.ts";

export type AircraftClass = "jet" | "turboprop" | "piston" | "helicopter" | "unknown";
export type VesselClass = "tanker" | "cargo" | "passenger" | "fishing" | "tug" | "other";

const JET_PREFIX = /^(B7|A3|A2|A1[0-9]|E1|E2|CRJ|GLF|G[2-6]|C25|C5[0-9]|C68|FA|F2TH|F900|LJ|H25|BD|CL3|CL6|MD8|MD9|DC9|B73|B74|B75|B76|B77|B78)/;
const TURBOPROP_PREFIX = /^(AT4|AT7|DH8|PC12|PC24|TBM|B350|BE20|BE30|BE9|C208|D228|D328|E110|F50|SF34|SW[34]|C130|P180)/;
const PISTON_PREFIX = /^(C1[0-9]{2}|C2[0-9]{2}|P28|PA[0-9]|BE3[0-6]|BE5[0-9]|BE76|DA4|DA6|DV20|M20|SR2|RV[0-9]|GLST|LNC)/;
const HELI_PREFIX = /^(R22|R44|R66|EC[0-9]|H4[0-9]|H60|H64|H47|UH|AS[0-9]|AW[0-9]|B06|B407|B412|B429|S76|S92|MI[0-9]|KA[0-9])/;

export function classifyAircraft(type?: string | null, category?: string | null): AircraftClass {
  const cat = String(category || "").toUpperCase();
  if (cat === "A7") return "helicopter";
  const t = String(type || "").toUpperCase();
  if (t) {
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

function draw(size: number, fn: (ctx: CanvasRenderingContext2D, s: number) => void): ImageData {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d", ICON_CANVAS_2D)!;
  ctx.fillStyle = "#fff";
  ctx.strokeStyle = "#fff";
  fn(ctx, size);
  return ctx.getImageData(0, 0, size, size);
}

// ── cameras (2026-12-16, lib/cameras.ts): shared painters so the legend's
// combined glyph is the map's two shapes, pixel for pixel ──
function paintCamera(ctx: CanvasRenderingContext2D, s: number): void {
  const m = s / 2;
  ctx.fillRect(m - 10, 17, 20, 16);                       // body
  ctx.beginPath();                                         // lens hood, flaring forward
  ctx.moveTo(m - 5, 18); ctx.lineTo(m - 8, 8); ctx.lineTo(m + 8, 8); ctx.lineTo(m + 5, 18);
  ctx.closePath(); ctx.fill();
  ctx.save();                                              // the lens ring, cut out of the body
  ctx.globalCompositeOperation = "destination-out";
  ctx.beginPath(); ctx.arc(m, 25, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
  ctx.beginPath(); ctx.arc(m, 25, 2.2, 0, Math.PI * 2); ctx.fill();
}
function paintCameraArrow(ctx: CanvasRenderingContext2D, s: number): void {
  const m = s / 2;
  ctx.beginPath(); ctx.moveTo(m, 0.5); ctx.lineTo(m + 5, 6); ctx.lineTo(m - 5, 6); ctx.closePath(); ctx.fill();
}

// ── license plate readers (2026-12-25, lib/plateReaders.ts): a plate with a line of characters cut out ──
function paintPlate(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number): void {
  ctx.fillRect(x, y, w, h);
  ctx.save();
  ctx.globalCompositeOperation = "destination-out";
  for (let i = 0; i < 3; i++) ctx.fillRect(x + w * (0.18 + i * 0.24), y + h * 0.3, w * 0.15, h * 0.42);
  ctx.restore();
}
function paintPlateDisc(ctx: CanvasRenderingContext2D, s: number, r: number): void {
  const m = s / 2;
  ctx.beginPath(); ctx.arc(m, m, r, 0, Math.PI * 2); ctx.fill();
  ctx.save();
  ctx.globalCompositeOperation = "destination-out";
  ctx.fillRect(m - r * 0.72, m - r * 0.42, r * 1.44, r * 0.84);
  ctx.restore();
  for (let i = -1; i <= 1; i++) ctx.fillRect(m + i * r * 0.42 - r * 0.13, m - r * 0.2, r * 0.26, r * 0.4);
}

// ── historic infrastructure events (2026-12-28, lib/infraEvents.ts) ──
function paintInfraBurst(ctx: CanvasRenderingContext2D, s: number, filled: boolean): void {
  const m = s / 2;
  ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath(); ctx.moveTo(2.5, m + 9); ctx.lineTo(m - 7, m + 9); ctx.stroke();      // the line, left piece
  ctx.beginPath(); ctx.moveTo(m + 7, m + 9); ctx.lineTo(s - 2.5, m + 9); ctx.stroke();  // right piece: severed
  ctx.beginPath();                                                                        // the burst above the gap
  for (let i = 0; i < 16; i++) {
    const r = i % 2 === 0 ? 14 : 6.5, a = -Math.PI / 2 + (i * Math.PI) / 8;
    const x = m + r * Math.cos(a), y = m - 3 + r * Math.sin(a);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  if (filled) ctx.fill(); else { ctx.lineWidth = 2.6; ctx.stroke(); }
}

const S = 40; // px canvas; rendered ~0.45 scale on map

const shapes: Record<string, () => ImageData> = {
  // swept-wing jet silhouette
  "vt-jet": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 3);                 // nose
    ctx.lineTo(m + 3, m - 2);
    ctx.lineTo(s - 5, m + 6);         // right wing (swept back)
    ctx.lineTo(m + 3, m + 4);
    ctx.lineTo(m + 6, s - 7);         // right tail
    ctx.lineTo(m, s - 10);
    ctx.lineTo(m - 6, s - 7);         // left tail
    ctx.lineTo(m - 3, m + 4);
    ctx.lineTo(5, m + 6);             // left wing
    ctx.lineTo(m - 3, m - 2);
    ctx.closePath(); ctx.fill();
  }),
  // straight-wing prop
  "vt-prop": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);
    ctx.lineTo(m + 2.5, m - 4);
    ctx.lineTo(s - 4, m - 3);         // straight right wing
    ctx.lineTo(s - 4, m + 2);
    ctx.lineTo(m + 2.5, m + 2);
    ctx.lineTo(m + 4.5, s - 8);
    ctx.lineTo(m, s - 10);
    ctx.lineTo(m - 4.5, s - 8);
    ctx.lineTo(m - 2.5, m + 2);
    ctx.lineTo(4, m + 2);
    ctx.lineTo(4, m - 3);
    ctx.lineTo(m - 2.5, m - 4);
    ctx.closePath(); ctx.fill();
  }),
  // helicopter: fuselage + rotor cross
  "vt-heli": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(6, 6); ctx.lineTo(s - 6, s - 6); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s - 6, 6); ctx.lineTo(6, s - 6); ctx.stroke();
    ctx.beginPath(); ctx.ellipse(m, m + 2, 5, 9, 0, 0, Math.PI * 2); ctx.fill();
  }),
  // generic aircraft (unknown)
  "vt-plane": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);
    ctx.lineTo(m + 3, m);
    ctx.lineTo(s - 6, m + 4);
    ctx.lineTo(m + 3, m + 3);
    ctx.lineTo(m + 5, s - 8);
    ctx.lineTo(m, s - 11);
    ctx.lineTo(m - 5, s - 8);
    ctx.lineTo(m - 3, m + 3);
    ctx.lineTo(6, m + 4);
    ctx.lineTo(m - 3, m);
    ctx.closePath(); ctx.fill();
  }),
  // vessels: pointed-bow hull silhouettes at different aspect ratios
  "vt-tanker": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);                          // bow
    ctx.lineTo(m + 6, 12);
    ctx.lineTo(m + 6, s - 6);
    ctx.lineTo(m - 6, s - 6);
    ctx.lineTo(m - 6, 12);
    ctx.closePath(); ctx.fill();
  }),
  "vt-cargo": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 6);
    ctx.lineTo(m + 5, 14);
    ctx.lineTo(m + 5, s - 8);
    ctx.lineTo(m - 5, s - 8);
    ctx.lineTo(m - 5, 14);
    ctx.closePath(); ctx.fill();
    ctx.clearRect(m - 2.5, m - 2, 5, 5);       // hatch notch
  }),
  "vt-boat": () => draw(S, (ctx, s) => {       // small craft (fishing/tug/other)
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 10);
    ctx.lineTo(m + 5, s - 12);
    ctx.lineTo(m - 5, s - 12);
    ctx.closePath(); ctx.fill();
  }),
  // ── strategic-site category silhouettes (upright, never rotated) ──
  // port: anchor — ring, shank, stock, curved flukes
  "vt-port": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3.5;
    ctx.beginPath(); ctx.arc(m, 9, 3.5, 0, Math.PI * 2); ctx.stroke();   // ring
    ctx.beginPath(); ctx.moveTo(m, 12.5); ctx.lineTo(m, s - 8); ctx.stroke(); // shank
    ctx.beginPath(); ctx.moveTo(m - 8, 18); ctx.lineTo(m + 8, 18); ctx.stroke(); // stock
    ctx.beginPath(); ctx.arc(m, s - 16, 9.5, Math.PI * 0.15, Math.PI * 0.85); ctx.stroke(); // flukes
  }),
  // tank farm: cylinder cluster — three tank tops seen from above
  "vt-tank": () => draw(S, (ctx, s) => {
    const m = s / 2;
    for (const [cx, cy, r] of [[m - 7, m + 6, 6.5], [m + 7, m + 6, 6.5], [m, m - 7, 6.5]] as const) {
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
      // punch a small hole so clusters read as rings at map scale
      ctx.save(); ctx.globalCompositeOperation = "destination-out";
      ctx.beginPath(); ctx.arc(cx, cy, 2.4, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    }
  }),
  // steel mill: factory — building block, sawtooth roof, chimney
  "vt-mill": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(m - 12, m + 2, 24, 12);                    // main block
    ctx.beginPath();                                        // sawtooth roof
    ctx.moveTo(m - 12, m + 2);
    ctx.lineTo(m - 12, m - 5); ctx.lineTo(m - 4, m + 2);
    ctx.lineTo(m - 4, m - 5); ctx.lineTo(m + 4, m + 2);
    ctx.lineTo(m + 4, m - 5); ctx.lineTo(m + 12, m + 2);
    ctx.closePath(); ctx.fill();
    ctx.fillRect(m + 6, m - 14, 4.5, 12);                   // chimney
  }),
  // ── power-plant fuel silhouettes (upright) ──
  // nuclear: atom — nucleus + two crossed orbital ellipses
  "vt-nuclear": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(m, m, 3.8, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(m, m, 13, 5.5, Math.PI / 4, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.ellipse(m, m, 13, 5.5, -Math.PI / 4, 0, Math.PI * 2); ctx.stroke();
  }),
  // coal: mound of lumps
  "vt-coal": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m - 6.5, m + 6, 6, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(m + 6.5, m + 6, 6, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(m, m - 4, 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillRect(m - 10, m + 6, 20, 6);
  }),
  // gas: flame
  "vt-gas": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 5);
    ctx.bezierCurveTo(m + 12, m - 4, m + 9, s - 8, m, s - 6);
    ctx.bezierCurveTo(m - 9, s - 8, m - 12, m - 4, m, 5);
    ctx.closePath(); ctx.fill();
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.ellipse(m, s - 12, 3.5, 5, 0, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }),
  // oil: derrick — narrow A-frame tower
  "vt-oil": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(m - 9, s - 6); ctx.lineTo(m, 6); ctx.lineTo(m + 9, s - 6); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 6, m + 2); ctx.lineTo(m + 6, m + 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 9, s - 6); ctx.lineTo(m + 9, s - 6); ctx.stroke();
  }),
  // hydro: water drop
  "vt-hydro": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 5);
    ctx.bezierCurveTo(m + 11, m + 1, m + 9, s - 9, m, s - 7);
    ctx.bezierCurveTo(m - 9, s - 9, m - 11, m + 1, m, 5);
    ctx.closePath(); ctx.fill();
  }),
  // wind: turbine — mast + three blades
  "vt-wind": () => draw(S, (ctx, s) => {
    const m = s / 2;
    const hx = m, hy = m - 3;
    ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(hx, s - 5); ctx.stroke(); // mast
    for (const a of [-Math.PI / 2, Math.PI / 6, (5 * Math.PI) / 6]) {         // blades
      ctx.beginPath(); ctx.moveTo(hx, hy);
      ctx.lineTo(hx + 12 * Math.cos(a), hy + 12 * Math.sin(a)); ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(hx, hy, 3, 0, Math.PI * 2); ctx.fill();
  }),
  // ── individual wind turbines (2026-12-16, lib/windTurbines.ts; USWTDB). Distinct from the
  // wind PLANT glyph above: a slender tapered tower on a foundation pad, long thin blades,
  // hub high in the frame. One glyph per drawn kind. ──
  // onshore turbine, location confirmed in imagery
  "vt-wind-turbine": () => draw(S, (ctx, s) => {
    const m = s / 2, hy = 12;
    ctx.beginPath(); ctx.moveTo(m - 1.2, hy); ctx.lineTo(m + 1.2, hy); ctx.lineTo(m + 2.4, s - 6); ctx.lineTo(m - 2.4, s - 6); ctx.closePath(); ctx.fill(); // tapered tower
    ctx.fillRect(m - 6, s - 6, 12, 3);                                                         // foundation pad
    ctx.lineWidth = 2.4; ctx.lineCap = "round";
    for (const a of [-Math.PI / 2 + 0.3, Math.PI / 6 + 0.3, (5 * Math.PI) / 6 + 0.3]) {      // blades
      ctx.beginPath(); ctx.moveTo(m, hy); ctx.lineTo(m + 11 * Math.cos(a), hy + 11 * Math.sin(a)); ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(m, hy, 2.6, 0, Math.PI * 2); ctx.fill();
  }),
  // offshore turbine: the same turbine standing on a monopile above two wave lines
  "vt-wind-turbine-offshore": () => draw(S, (ctx, s) => {
    const m = s / 2, hy = 10;
    ctx.beginPath(); ctx.moveTo(m - 1.2, hy); ctx.lineTo(m + 1.2, hy); ctx.lineTo(m + 2.2, s - 13); ctx.lineTo(m - 2.2, s - 13); ctx.closePath(); ctx.fill();
    ctx.fillRect(m - 4, s - 14, 8, 3);                                                         // transition piece
    ctx.lineWidth = 2.2; ctx.lineCap = "round";
    for (const a of [-Math.PI / 2 + 0.3, Math.PI / 6 + 0.3, (5 * Math.PI) / 6 + 0.3]) {
      ctx.beginPath(); ctx.moveTo(m, hy); ctx.lineTo(m + 9.5 * Math.cos(a), hy + 9.5 * Math.sin(a)); ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(m, hy, 2.4, 0, Math.PI * 2); ctx.fill();
    for (const y of [s - 8, s - 3.5]) {                                                         // waves
      ctx.beginPath(); ctx.moveTo(4, y);
      for (let x = 4; x + 8 <= s - 4; x += 8) { ctx.quadraticCurveTo(x + 2, y - 3, x + 4, y); ctx.quadraticCurveTo(x + 6, y + 3, x + 8, y); }
      ctx.stroke();
    }
  }),
  // location NOT confirmed in imagery (USWTDB t_conf_loc 1-2): the turbine drawn in OUTLINE only,
  // so it never reads as a seen, standing machine
  "vt-wind-turbine-unconfirmed": () => draw(S, (ctx, s) => {
    const m = s / 2, hy = 12;
    ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m - 1.6, hy + 3); ctx.lineTo(m - 3, s - 6); ctx.lineTo(m + 3, s - 6); ctx.lineTo(m + 1.6, hy + 3); ctx.stroke();
    ctx.setLineDash([3, 2.5]);
    for (const a of [-Math.PI / 2 + 0.3, Math.PI / 6 + 0.3, (5 * Math.PI) / 6 + 0.3]) {
      ctx.beginPath(); ctx.moveTo(m + 3.4 * Math.cos(a), hy + 3.4 * Math.sin(a)); ctx.lineTo(m + 11 * Math.cos(a), hy + 11 * Math.sin(a)); ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(m, hy, 3, 0, Math.PI * 2); ctx.stroke();
  }),
  // solar: sun — disc + rays
  "vt-solar": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 3;
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      ctx.beginPath();
      ctx.moveTo(m + 10 * Math.cos(a), m + 10 * Math.sin(a));
      ctx.lineTo(m + 15 * Math.cos(a), m + 15 * Math.sin(a));
      ctx.stroke();
    }
  }),
  // other/unknown power: lightning bolt
  "vt-power": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m + 4, 5); ctx.lineTo(m - 8, m + 4); ctx.lineTo(m - 1, m + 4);
    ctx.lineTo(m - 4, s - 5); ctx.lineTo(m + 8, m - 2); ctx.lineTo(m + 1, m - 2);
    ctx.closePath(); ctx.fill();
  }),
  // ── lightning (2026-12-16, lib/lightning.ts) ──
  // GLM lightning flash: a cloud with a bolt dropping out of it — reads as
  // weather lightning, distinct from vt-power's bare bolt (a power plant)
  "vt-lightning": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();                                                     // the cloud
    ctx.arc(m - 7, 13, 6, Math.PI * 0.5, Math.PI * 1.5);
    ctx.arc(m - 1, 8, 7, Math.PI, Math.PI * 1.85);
    ctx.arc(m + 8, 12, 6, Math.PI * 1.3, Math.PI * 0.5);
    ctx.closePath(); ctx.fill();
    ctx.beginPath();                                                     // the bolt, below the cloud
    ctx.moveTo(m + 2, 18); ctx.lineTo(m - 7, s - 13); ctx.lineTo(m - 1, s - 13);
    ctx.lineTo(m - 5, s - 2); ctx.lineTo(m + 8, s - 17); ctx.lineTo(m + 2, s - 17);
    ctx.lineTo(m + 6, 18);
    ctx.closePath(); ctx.fill();
  }),
  // cable section end (submarine cables, 2026-12-07): a short cable stub that
  // stops at a bar, then three dots — "the mapped section ends here; the cable
  // continues, its route is not in our source". Deliberately not a terminus or
  // landing glyph: nothing about it says the cable itself ends.
  "vt-cable-break": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 4; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(4, m); ctx.lineTo(m - 4, m); ctx.stroke();       // the mapped stub
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(m - 2, m - 9); ctx.lineTo(m - 2, m + 9); ctx.stroke(); // where the source stops
    for (const x of [m + 6, m + 12, s - 3.5]) { ctx.beginPath(); ctx.arc(x, m, 2.4, 0, Math.PI * 2); ctx.fill(); }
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
  "vt-cable-landing": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, 4); ctx.lineTo(m + 9, 11); ctx.lineTo(m + 9, m + 2); ctx.lineTo(m - 9, m + 2); ctx.lineTo(m - 9, 11); ctx.closePath(); ctx.fill(); // house
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, m + 2); ctx.lineTo(m, s - 9); ctx.stroke();                    // cable going down
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(4, s - 6);
    for (let x = 4; x <= s - 4; x += 1) ctx.lineTo(x, s - 6 + Math.sin((x - 4) / 3.2) * 2.2);   // the sea surface
    ctx.stroke();
  }),
  // ── ocean sensors (2026-12-15, lib/oceanSensors.ts): one glyph per instrument kind ──
  // Argo float: an upright cylinder with an antenna (the instrument as it surfaces)
  "vt-argo-float": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.ellipse(m, 9, 5, 2.5, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillRect(m - 5, 9, 10, s - 18);
    ctx.beginPath(); ctx.ellipse(m, s - 9, 5, 2.5, 0, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 2.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, 9); ctx.lineTo(m, 2.5); ctx.stroke();
  }),
  // glider: a torpedo body with swept wings, seen from above
  "vt-glider": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.ellipse(m, m, 3.6, m - 3, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.moveTo(m, m - 2); ctx.lineTo(s - 3, m + 6); ctx.lineTo(s - 3, m + 9); ctx.lineTo(m, m + 4);
    ctx.lineTo(3, m + 9); ctx.lineTo(3, m + 6); ctx.closePath(); ctx.fill();
  }),
  // sea-floor pressure recorder: a dome on the sea bed with a pressure wave above it
  "vt-seafloor-pressure": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(3, s - 6, s - 6, 3);                                                  // sea bed
    ctx.beginPath(); ctx.arc(m, s - 6, 7, Math.PI, 0); ctx.fill();                     // the recorder
    ctx.lineWidth = 2.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(4, 10);
    for (let x = 4; x <= s - 4; x += 1) ctx.lineTo(x, 10 - Math.sin((x - 4) / 3) * 4);   // the wave
    ctx.stroke();
  }),
  // hydrophone: a microphone capsule with sound arcs
  "vt-hydrophone": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.ellipse(m - 4, m, 4.5, 7, 0, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 2.5; ctx.lineCap = "round";
    for (const r of [7, 12]) { ctx.beginPath(); ctx.arc(m - 4, m, r + 2, -Math.PI / 4, Math.PI / 4); ctx.stroke(); }
  }),
  // observatory node: a square junction box with cable stubs on two sides
  "vt-observatory-node": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(m - 6, m - 6, 12, 12);
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(3, m); ctx.lineTo(m - 6, m); ctx.moveTo(m + 6, m); ctx.lineTo(s - 3, m); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m, m + 6); ctx.lineTo(m, s - 3); ctx.stroke();
  }),
  // mooring: an anchor line from the sea bed to a sub-surface float
  "vt-mooring": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, 8, 5, 0, Math.PI * 2); ctx.fill();                     // float
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(m, 13); ctx.lineTo(m, s - 7); ctx.stroke();             // line
    ctx.fillRect(m - 6, s - 7, 12, 4);                                                  // anchor
    ctx.beginPath(); ctx.arc(m + 4, m + 2, 2.2, 0, Math.PI * 2); ctx.fill();           // instrument on the line
  }),
  // historical SOSUS shore station: a building with a cable running out to sea, drawn hollow (history, not live)
  "vt-sosus-station": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(4, m); ctx.lineTo(m - 2, 5); ctx.lineTo(m + 8, 5); ctx.lineTo(m + 8, m); ctx.closePath(); ctx.stroke();
    ctx.strokeRect(4, m, m + 4, m - 5);
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m + 8, s - 6); ctx.lineTo(s - 3, s - 6); ctx.stroke();
  }),
  // a REPORTED cable fault (2026-12-08, lib/cableFaults.ts): an outline ring (hollow:
  // the marker is the place the source names, not the fault position) around a
  // broken line with a spark gap. Outline only, so it never reads as a measured point.
  "vt-cable-fault": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(m, m, m - 3, 0, Math.PI * 2); ctx.stroke();          // hollow ring
    ctx.lineWidth = 3.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(8, m + 3); ctx.lineTo(m - 4, m + 3); ctx.stroke(); // cable, left end
    ctx.beginPath(); ctx.moveTo(m + 4, m - 3); ctx.lineTo(s - 8, m - 3); ctx.stroke(); // cable, right end (offset: broken)
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(m - 1, m - 8); ctx.lineTo(m + 2, m - 1); ctx.lineTo(m - 2, m + 1); ctx.lineTo(m + 1, m + 8); ctx.stroke(); // spark
  }),
  // a cable ship (2026-12-08, lib/cableShips.ts): a hull seen from above with a
  // cable drum amidships; points up (icon-rotate = course over ground)
  "vt-cable-ship": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, 3); ctx.lineTo(m + 8, 13); ctx.lineTo(m + 8, s - 5); ctx.lineTo(m - 8, s - 5); ctx.lineTo(m - 8, 13); ctx.closePath(); ctx.fill();
    ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m, m + 3, 5, 0, Math.PI * 2); ctx.fill();           // the drum, cut out
    ctx.globalCompositeOperation = "source-over";
    ctx.beginPath(); ctx.arc(m, m + 3, 2, 0, Math.PI * 2); ctx.fill();           // its hub
  }),
  // US dams (2026-12-16, lib/dams.ts): one silhouette per DAM TYPE as the NID codes it;
  // colour carries hazard potential. Each is drawn in cross-section with the reservoir on the left.
  // embankment (earth / rockfill): a wide trapezoid with gentle slopes
  "vt-dam-embankment": () => draw(S, (ctx, s) => {
    ctx.beginPath(); ctx.moveTo(3, s - 8); ctx.lineTo(15, 12); ctx.lineTo(23, 12); ctx.lineTo(s - 3, s - 8); ctx.closePath(); ctx.fill();
    ctx.fillRect(2, s - 7, s - 4, 3);                                                      // foundation
  }),
  // concrete / gravity: a vertical upstream face, a steep straight downstream face, water against it
  "vt-dam-concrete": () => draw(S, (ctx, s) => {
    ctx.beginPath(); ctx.moveTo(16, 5); ctx.lineTo(23, 5); ctx.lineTo(s - 6, s - 7); ctx.lineTo(16, s - 7); ctx.closePath(); ctx.fill();
    ctx.fillRect(2, s - 7, s - 4, 3);
    ctx.lineWidth = 2.4; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(3, 13); ctx.lineTo(12, 13); ctx.moveTo(5, 18); ctx.lineTo(12, 18); ctx.stroke();   // water level
  }),
  // arch: the plan view, a thick arc bowed toward the reservoir, with its two abutments
  "vt-dam-arch": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 6; ctx.lineCap = "butt";
    ctx.beginPath(); ctx.arc(m + 10, m, 15, Math.PI * 0.68, Math.PI * 1.32); ctx.stroke();
    ctx.fillRect(m + 1, 4, 9, 5); ctx.fillRect(m + 1, s - 9, 9, 5);                       // abutments
  }),
  // other or type not stated: a plain crest bar on three posts, drawn hollow (type not known)
  "vt-dam-other": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3;
    ctx.strokeRect(5, 9, s - 10, 9);
    ctx.fillRect(8, 18, 4, s - 26); ctx.fillRect(s / 2 - 2, 18, 4, s - 26); ctx.fillRect(s - 12, 18, 4, s - 26);
    ctx.fillRect(2, s - 8, s - 4, 3);
  }),
  // offshore oil and gas installations (2026-12-07, lib/offshorePlatforms.ts):
  // one silhouette per STRUCTURE TYPE as the source codes it; colour carries status.
  // fixed platform: a deck on splayed jacket legs with a cross-brace
  "vt-plat-fixed": () => draw(S, (ctx, s) => {
    ctx.fillRect(7, 8, s - 14, 6);                               // deck
    ctx.fillRect(s / 2 - 2, 3, 4, 6);                            // derrick / flare stub
    ctx.lineWidth = 3.2; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(12, 14); ctx.lineTo(7, s - 4); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s - 12, 14); ctx.lineTo(s - 7, s - 4); ctx.stroke();
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(11, 20); ctx.lineTo(s - 9, s - 9); ctx.moveTo(s - 11, 20); ctx.lineTo(9, s - 9); ctx.stroke();
  }),
  // floating production unit: a hull riding a wave line, with a deckhouse
  "vt-plat-floating": () => draw(S, (ctx, s) => {
    ctx.beginPath(); ctx.moveTo(4, 17); ctx.lineTo(s - 4, 17); ctx.lineTo(s - 9, 27); ctx.lineTo(9, 27); ctx.closePath(); ctx.fill();
    ctx.fillRect(s / 2 - 6, 8, 12, 8);                           // topsides
    ctx.lineWidth = 2.6; ctx.lineCap = "round";
    ctx.beginPath();                                             // the sea surface
    for (let x = 3; x <= s - 3; x += 1) { const y = s - 7 + Math.sin(x / 3.2) * 2.2; if (x === 3) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
    ctx.stroke();
  }),
  // subsea template: a frame on the seabed line, two wellheads standing up from it
  "vt-plat-subsea": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(3, s - 6); ctx.lineTo(s - 3, s - 6); ctx.stroke();   // seabed
    ctx.strokeRect(9, s - 19, s - 18, 13);                       // template frame
    ctx.fillRect(14, s - 27, 4, 9); ctx.fillRect(s - 18, s - 27, 4, 9);              // wellheads
    ctx.beginPath(); ctx.arc(16, s - 28, 3.5, 0, Math.PI * 2); ctx.arc(s - 16, s - 28, 3.5, 0, Math.PI * 2); ctx.fill();
  }),
  // loading buoy: a round buoy with a mast, on a wave line
  "vt-plat-loading": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, 22, 9, 0, Math.PI * 2); ctx.fill();
    ctx.fillRect(m - 1.5, 5, 3, 10);
    ctx.lineWidth = 2.6; ctx.lineCap = "round";
    ctx.beginPath();
    for (let x = 3; x <= s - 3; x += 1) { const y = s - 6 + Math.sin(x / 3.2) * 2.2; if (x === 3) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
    ctx.stroke();
  }),
  // platform, structure type not stated: an outlined deck on one column (no legs, no hull claimed)
  "vt-plat-unstated": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.strokeRect(7, 8, s - 14, 9);
    ctx.beginPath(); ctx.moveTo(s / 2, 17); ctx.lineTo(s / 2, s - 4); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s / 2 - 7, s - 4); ctx.lineTo(s / 2 + 7, s - 4); ctx.stroke();
  }),
  // an AGGREGATE of many points in one grid cell (2026-12-08, wells z0-z5): a dashed square,
  // so it reads as "an area holding N", never as a site; the count is drawn as text over it
  "vt-agg-cell": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3; ctx.setLineDash([5, 3]);
    ctx.strokeRect(5, 5, s - 10, s - 10);
    ctx.setLineDash([]);
    ctx.globalAlpha = 0.35; ctx.fillRect(8, 8, s - 16, s - 16); ctx.globalAlpha = 1;
  }),
  // oil and gas wells (2026-12-08, lib/wells.ts): one mark per PURPOSE as the register
  // codes it, after the usual well-map convention (round marks); colour carries status.
  // exploration / appraisal: a ring with a centre dot
  "vt-well-exploration": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(m, m, 12, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, m, 4.5, 0, Math.PI * 2); ctx.fill();
  }),
  // development / production: a solid disc
  "vt-well-development": () => draw(S, (ctx, s) => {
    ctx.beginPath(); ctx.arc(s / 2, s / 2, 12, 0, Math.PI * 2); ctx.fill();
  }),
  // injection: a disc with a downward arrow cut out of it (fluid goes in)
  "vt-well-injection": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 13, 0, Math.PI * 2); ctx.fill();
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillRect(m - 2, m - 9, 4, 11);
    ctx.beginPath(); ctx.moveTo(m - 7, m + 1); ctx.lineTo(m + 7, m + 1); ctx.lineTo(m, m + 9); ctx.closePath(); ctx.fill();
    ctx.globalCompositeOperation = "source-over";
  }),
  // other purposes (relief, core / strat test, observation, shallow gas ...): a diamond
  "vt-well-other": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, m - 13); ctx.lineTo(m + 13, m); ctx.lineTo(m, m + 13); ctx.lineTo(m - 13, m); ctx.closePath(); ctx.fill();
  }),
  // purpose not stated: a plain ring (no purpose claimed)
  "vt-well-unstated": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(s / 2, s / 2, 12, 0, Math.PI * 2); ctx.stroke();
  }),
  // events on oil and gas assets (2026-12-08, lib/assetEvents.ts). RAW records, so the marks
  // say "something was reported here", never a severity guess: colour carries the reported consequence.
  // liquid pipeline accident: a drop
  "vt-incident-liquid": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, 4); ctx.bezierCurveTo(m + 4, 13, m + 12, 18, m + 12, 25);
    ctx.arc(m, 25, 12, 0, Math.PI, false); ctx.bezierCurveTo(m - 12, 18, m - 4, 13, m, 4); ctx.fill();
  }),
  // gas pipeline incident: a flame
  "vt-incident-gas": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, 3); ctx.bezierCurveTo(m + 15, 14, m + 13, 26, m + 7, s - 4);
    ctx.quadraticCurveTo(m, s, m - 7, s - 4); ctx.bezierCurveTo(m - 13, 26, m - 9, 18, m - 3, 13);
    ctx.quadraticCurveTo(m - 2, 21, m + 1, 22); ctx.quadraticCurveTo(m + 3, 12, m, 3); ctx.fill();
  }),
  // a status change between two of our builds: two arrows in a cycle
  "vt-status-change": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 4; ctx.lineCap = "round";
    ctx.beginPath(); ctx.arc(m, m, 11, Math.PI * 1.1, Math.PI * 1.9); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, m, 11, Math.PI * 0.1, Math.PI * 0.9); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m + 13, m - 9); ctx.lineTo(m + 11, m - 1); ctx.lineTo(m + 3, m - 5); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(m - 13, m + 9); ctx.lineTo(m - 11, m + 1); ctx.lineTo(m - 3, m + 5); ctx.closePath(); ctx.fill();
  }),
  // ── communication towers (2026-12-16, lib/commTowers.ts): one mast glyph per FCC ASR structure class ──
  // lattice / free-standing tower: a tapering A-frame with cross bracing and an antenna tip
  "vt-tower-lattice": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(m - 10, s - 3); ctx.lineTo(m, 7); ctx.lineTo(m + 10, s - 3); ctx.stroke();
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(m - 7, s - 11); ctx.lineTo(m + 5, s - 19); ctx.moveTo(m + 7, s - 11); ctx.lineTo(m - 5, s - 19);
    ctx.moveTo(m - 6.5, s - 12); ctx.lineTo(m + 6.5, s - 12); ctx.stroke();
    ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(m, 7); ctx.lineTo(m, 2); ctx.stroke();
  }),
  // guyed tower: a thin mast held by guy wires to two anchors
  "vt-tower-guyed": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, 2); ctx.lineTo(m, s - 3); ctx.stroke();
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(m, 8); ctx.lineTo(4, s - 4); ctx.moveTo(m, 8); ctx.lineTo(s - 4, s - 4);
    ctx.moveTo(m, 19); ctx.lineTo(8, s - 4); ctx.moveTo(m, 19); ctx.lineTo(s - 8, s - 4); ctx.stroke();
    ctx.fillRect(2, s - 5, 5, 3); ctx.fillRect(s - 7, s - 5, 5, 3);
  }),
  // monopole / pole / mast: one thick pole with a triangular antenna head
  "vt-tower-mono": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(m - 2.5, 12, 5, s - 15);
    ctx.beginPath(); ctx.moveTo(m - 9, 5); ctx.lineTo(m + 9, 5); ctx.lineTo(m, 15); ctx.closePath(); ctx.fill();
    ctx.fillRect(m - 7, s - 4, 14, 3);
  }),
  // building-mounted: a building block with a short mast on its roof
  "vt-tower-building": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(m - 11, m + 1, 22, s / 2 - 3);
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m + 3, m + 1); ctx.lineTo(m + 3, 4); ctx.stroke();
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(m - 2, 9); ctx.lineTo(m + 8, 9); ctx.stroke();
  }),
  // AM antenna array: three masts in a row on one base line
  "vt-tower-array": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3; ctx.lineCap = "round";
    for (const x of [8, s / 2, s - 8]) { ctx.beginPath(); ctx.moveTo(x, 6); ctx.lineTo(x, s - 6); ctx.stroke(); }
    ctx.fillRect(3, s - 6, s - 6, 3);
  }),
  // tank / silo / stack carrying antennas: a tank on legs with a mast on top
  "vt-tower-tank": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.ellipse(m, m - 2, 10, 7, 0, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 2.5; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m - 7, m + 3); ctx.lineTo(m - 9, s - 3); ctx.moveTo(m + 7, m + 3); ctx.lineTo(m + 9, s - 3);
    ctx.moveTo(m, m + 4); ctx.lineTo(m, s - 3); ctx.moveTo(m, m - 9); ctx.lineTo(m, 2); ctx.stroke();
  }),
  // other or unstated structure carrying antennas: a hollow mast outline (the source says less)
  "vt-tower-other": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.5; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(m - 9, s - 3); ctx.lineTo(m, 5); ctx.lineTo(m + 9, s - 3); ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, 5, 2.5, 0, Math.PI * 2); ctx.fill();
  }),
  // substation: bordered square (electrical facility) enclosing a small bolt —
  // reads distinctly from a bare plant bolt, matching the map convention of a
  // boxed switchyard/transformer station.
  "vt-substation": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    const r = 4, x0 = 8, y0 = 8, x1 = s - 8, y1 = s - 8;      // rounded square outline
    ctx.beginPath();
    ctx.moveTo(x0 + r, y0);
    ctx.arcTo(x1, y0, x1, y1, r); ctx.arcTo(x1, y1, x0, y1, r);
    ctx.arcTo(x0, y1, x0, y0, r); ctx.arcTo(x0, y0, x1, y0, r);
    ctx.closePath(); ctx.stroke();
    ctx.beginPath();                                          // enclosed bolt
    ctx.moveTo(m + 3, m - 7); ctx.lineTo(m - 5, m + 1); ctx.lineTo(m - 1, m + 1);
    ctx.lineTo(m - 3, m + 7); ctx.lineTo(m + 5, m - 1); ctx.lineTo(m + 1, m - 1);
    ctx.closePath(); ctx.fill();
  }),
  // data center (2026-12-16, lib/dataCenters.ts): a server rack — a solid
  // cabinet with three server bays cut out, each with a status light; reads
  // apart from the substation's boxed bolt and the building/site glyphs.
  "vt-data-center": () => draw(S, (ctx, s) => {
    const x0 = 9, y0 = 5, x1 = s - 9, y1 = s - 5, r = 3;
    ctx.beginPath();
    ctx.moveTo(x0 + r, y0);
    ctx.arcTo(x1, y0, x1, y1, r); ctx.arcTo(x1, y1, x0, y1, r);
    ctx.arcTo(x0, y1, x0, y0, r); ctx.arcTo(x0, y0, x1, y0, r);
    ctx.closePath(); ctx.fill();
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    const bayH = 6.5, gap = 3.2;
    for (let i = 0; i < 3; i++) {
      const y = y0 + 4.5 + i * (bayH + gap);
      ctx.fillRect(x0 + 3.5, y, x1 - x0 - 7, bayH);
    }
    ctx.restore();
    for (let i = 0; i < 3; i++) {
      const y = y0 + 4.5 + i * (bayH + gap) + bayH / 2;
      ctx.beginPath(); ctx.arc(x1 - 7.5, y, 1.7, 0, Math.PI * 2); ctx.fill();
      ctx.fillRect(x0 + 6, y - 0.9, 9, 1.8);
    }
  }),
  // biomass: leaf — two bezier lobes + midrib
  "vt-biomass": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 6);
    ctx.bezierCurveTo(m + 12, m - 6, m + 11, m + 8, m, s - 6);
    ctx.bezierCurveTo(m - 11, m + 8, m - 12, m - 6, m, 6);
    ctx.closePath(); ctx.fill();
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(m, 10); ctx.lineTo(m, s - 9); ctx.stroke();   // midrib
    ctx.restore();
  }),
  // active-fire detection: teardrop flame, upright (never rotated) —
  // per-feature icon-color carries the confidence tint (see FIRE_COLOR)
  "vt-fire": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 3);
    ctx.bezierCurveTo(m + 10, m - 6, m + 8, m + 4, m + 4, m + 6);
    ctx.bezierCurveTo(m + 7, m - 2, m + 2, m - 4, m, m - 9);
    ctx.bezierCurveTo(m - 2, m - 4, m - 7, m - 2, m - 4, m + 6);
    ctx.bezierCurveTo(m - 8, m + 4, m - 10, m - 6, m, 3);
    ctx.closePath(); ctx.fill();
    ctx.beginPath();
    ctx.moveTo(m, m + 2);
    ctx.bezierCurveTo(m + 5, m + 5, m + 4, s - 6, m, s - 5);
    ctx.bezierCurveTo(m - 4, s - 6, m - 5, m + 5, m, m + 2);
    ctx.closePath(); ctx.fill();
  }),
  // ── wildfire perimeters (2026-12-16, lib/firePerimeters.ts) ──
  // fire perimeter: a small flame inside a dashed boundary ring — reads as
  // "mapped fire area", distinct from vt-fire's bare hotspot flame
  "vt-fire-perimeter": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3; ctx.setLineDash([5, 3.5]);
    ctx.beginPath(); ctx.arc(m, m, m - 3, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(m, m - 9);
    ctx.bezierCurveTo(m + 7, m - 3, m + 6, m + 6, m, m + 8);
    ctx.bezierCurveTo(m - 6, m + 6, m - 7, m - 3, m, m - 9);
    ctx.closePath(); ctx.fill();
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
  // river gauge: staff gauge — vertical post with level ticks over a
  // water wave (upright, never rotated)
  "vt-gauge": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.moveTo(m, 5); ctx.lineTo(m, s - 12); ctx.stroke();   // staff
    for (const y of [9, 15, 21]) {                                            // level ticks
      ctx.beginPath(); ctx.moveTo(m, y); ctx.lineTo(m + 7, y); ctx.stroke();
    }
    ctx.lineWidth = 3.4;                                                      // water wave
    ctx.beginPath();
    ctx.moveTo(6, s - 9);
    ctx.quadraticCurveTo(m - 7, s - 15, m, s - 9);
    ctx.quadraticCurveTo(m + 7, s - 3, s - 6, s - 9);
    ctx.stroke();
  }),
  // ── SPC storm reports (2026-12-16, lib/severeStorms.ts): one glyph per report kind ──
  // tornado: the funnel — wide cloud base narrowing to a touchdown point
  "vt-svr-tornado": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(4, 7); ctx.lineTo(s - 4, 7);
    ctx.quadraticCurveTo(m + 6, 16, m + 3, 24);
    ctx.quadraticCurveTo(m + 1, 30, m + 3, s - 4);
    ctx.lineTo(m - 1, s - 4);
    ctx.quadraticCurveTo(m - 3, 30, m - 4, 24);
    ctx.quadraticCurveTo(m - 7, 16, 4, 7);
    ctx.closePath(); ctx.fill();
  }),
  // damaging wind: three gust streaks, the top and bottom curling back
  "vt-svr-wind": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3.6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(4, 12); ctx.lineTo(26, 12); ctx.arc(26, 8, 4, Math.PI / 2, -Math.PI * 0.9, true); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(4, 20); ctx.lineTo(s - 5, 20); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(4, 28); ctx.lineTo(22, 28); ctx.arc(22, 32, 4, -Math.PI / 2, Math.PI * 0.9, false); ctx.stroke();
  }),
  // hail: a cluster of three stones
  "vt-svr-hail": () => draw(S, (ctx, s) => {
    const m = s / 2;
    for (const [x, y, r] of [[m - 7, m + 5, 6], [m + 7, m + 5, 6], [m, m - 7, 6]] as const) {
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    }
  }),
  // ── tropical cyclones (2026-12-16, lib/hurricanes.ts): the weather-map convention, one glyph per class ──
  // hurricane: solid eye with two spiral arms (counter-clockwise, as drawn on NHC maps)
  "vt-tc-hurricane": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 7, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 4; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m - 1, m - 6); ctx.quadraticCurveTo(m + 2, m - 15, m + 13, m - 13); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m + 1, m + 6); ctx.quadraticCurveTo(m - 2, m + 15, m - 13, m + 13); ctx.stroke();
  }),
  // tropical / subtropical storm: the same arms around an OPEN eye
  "vt-tc-storm": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3.4; ctx.lineCap = "round";
    ctx.beginPath(); ctx.arc(m, m, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(m - 1, m - 7); ctx.quadraticCurveTo(m + 2, m - 15, m + 13, m - 13); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m + 1, m + 7); ctx.quadraticCurveTo(m - 2, m + 15, m - 13, m + 13); ctx.stroke();
  }),
  // depression: a ring with a centre dot, no arms
  "vt-tc-depression": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(m, m, 10, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, m, 3.2, 0, Math.PI * 2); ctx.fill();
  }),
  // post-tropical / potential cyclone / low / disturbance: an open diamond
  "vt-tc-other": () => draw(S, (ctx, s) => {
    const m = s / 2, r = 11;
    ctx.lineWidth = 3.6; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(m, m - r); ctx.lineTo(m + r, m); ctx.lineTo(m, m + r); ctx.lineTo(m - r, m); ctx.closePath(); ctx.stroke();
  }),
  // ── snow stations (2026-12-16, lib/snotel.ts) ──
  // SNOTEL station: a graduated snow-depth stake standing in a snow mound, a
  // small snowflake beside it (distinct from vt-gauge's staff over a water
  // wave); tinted by snow-depth class
  "vt-snow-gauge": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.ellipse(m, s - 6, m - 4, 8, 0, Math.PI, 0); ctx.closePath(); ctx.fill();   // snow mound
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m + 3, s - 12); ctx.lineTo(m + 3, 4); ctx.stroke();                 // depth stake
    for (const y of [8, 13, 18]) { ctx.beginPath(); ctx.moveTo(m + 3, y); ctx.lineTo(m + 9, y); ctx.stroke(); }
    ctx.lineWidth = 2;                                                                                // snowflake
    const fx = 9, fy = 11, r = 5;
    for (let k = 0; k < 3; k++) {
      const a = (Math.PI / 3) * k;
      ctx.beginPath(); ctx.moveTo(fx - r * Math.cos(a), fy - r * Math.sin(a)); ctx.lineTo(fx + r * Math.cos(a), fy + r * Math.sin(a)); ctx.stroke();
    }
  }),
  // the same station drawn hollow: it reports, but has no current snow-depth reading
  "vt-snow-gauge-none": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.ellipse(m, s - 6, m - 5, 7, 0, Math.PI, 0); ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m + 3, s - 13); ctx.lineTo(m + 3, 5); ctx.stroke();
    for (const y of [9, 15]) { ctx.beginPath(); ctx.moveTo(m + 3, y); ctx.lineTo(m + 8, y); ctx.stroke(); }
  }),
  // meteor blast (CNEOS fireball): 4-point starburst — the terminal flash,
  // deliberately distinct from vt-quake's 8-ray epicenter. Upright, never
  // rotated; blast energy drives icon-color, flash energy icon-size; the
  // direction streak is its own line layer (never baked into the symbol).
  "vt-meteor": () => draw(S, (ctx, s) => {
    const m = s / 2;
    const rO = 14, rI = 4.2;
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = (Math.PI / 4) * i - Math.PI / 2;
      const r = i % 2 ? rI : rO;
      const x = m + r * Math.cos(a), y = m + r * Math.sin(a);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
  }),
  // earthquake epicenter: center dot + 8-point radiating burst (upright,
  // never rotated — magnitude drives icon-size/icon-color via feature props)
  "vt-quake": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    const rInner = 7, rOuter = 15;
    for (let i = 0; i < 8; i++) {
      const a = (Math.PI / 4) * i;
      ctx.beginPath();
      ctx.moveTo(m + rInner * Math.cos(a), m + rInner * Math.sin(a));
      ctx.lineTo(m + rOuter * Math.cos(a), m + rOuter * Math.sin(a));
      ctx.stroke();
    }
  }),
  // airport ground facility (FAA NAS status): field-boundary ring + two
  // crossed runway bars — a fixed-facility mark, deliberately distinct from
  // vt-plane (a moving aircraft track).
  "vt-airport": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.arc(m, m, 15, 0, Math.PI * 2); ctx.stroke();
    ctx.save();
    ctx.translate(m, m);
    ctx.rotate(-Math.PI / 5);
    ctx.fillRect(-11, -2.4, 22, 4.8);
    ctx.restore();
    ctx.save();
    ctx.translate(m, m);
    ctx.rotate(Math.PI / 3.2);
    ctx.fillRect(-8, -2, 16, 4);
    ctx.restore();
  }),
  // border checkpoint: raised gate arm + post + two hazard-stripe ticks —
  // a fixed land-crossing mark, deliberately distinct from vt-airport
  // (ring + runways) and vt-power (facility glyphs).
  "vt-bordercrossing": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(9, s - 6); ctx.lineTo(9, 9); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(9, 11); ctx.lineTo(s - 7, 17); ctx.stroke();
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(16, 12.5); ctx.lineTo(19, 8.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(23, 14); ctx.lineTo(26, 10); ctx.stroke();
    ctx.beginPath(); ctx.arc(9, s - 6, 2.6, 0, Math.PI * 2); ctx.fill();
  }),
  // flight restriction (FAA notice feed): an octagon outline with a bar
  // across it, the road "no entry" idea drawn as airspace. A notice mark,
  // deliberately distinct from vt-airport (round field + runways) and from
  // every aircraft glyph (nothing here moves).
  "vt-airspace": () => draw(S, (ctx, s) => {
    const m = s / 2, r = 15.5;
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = Math.PI / 8 + (i * Math.PI) / 4;
      const x = m + r * Math.cos(a), y = m + r * Math.sin(a);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath(); ctx.stroke();
    ctx.fillRect(m - 8.5, m - 2.6, 17, 5.2);
  }),
  // ocean buoy: mast + top ball over a diamond hull, floating on a wave
  // (reuses vt-gauge's wave motif — both are water-observation glyphs)
  "vt-buoy": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(m, 4); ctx.lineTo(m, 13); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, 5, 2.6, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath();
    ctx.moveTo(m, 12);
    ctx.lineTo(m + 7, 19);
    ctx.lineTo(m, 26);
    ctx.lineTo(m - 7, 19);
    ctx.closePath(); ctx.fill();
    ctx.lineWidth = 3.4;
    ctx.beginPath();
    ctx.moveTo(6, s - 9);
    ctx.quadraticCurveTo(m - 7, s - 15, m, s - 9);
    ctx.quadraticCurveTo(m + 7, s - 3, s - 6, s - 9);
    ctx.stroke();
  }),
  // ── cameras (2026-12-16, lib/cameras.ts): published public cameras ──
  // camera, LENS POINTING UP (north) so icon-rotate turns it to the source's
  // published heading: a body with its lens ring, the hood flaring forward
  "vt-camera": () => draw(S, paintCamera),
  // a camera whose source does not say where it points: a disc with a lens,
  // the same from every side, so the icon never suggests a direction
  "vt-camera-round": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 13, 0, Math.PI * 2); ctx.fill();
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m, m, 7.5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.beginPath(); ctx.arc(m, m, 4, 0, Math.PI * 2); ctx.fill();
  }),
  // the direction arrow drawn AHEAD of the lens (top edge of the canvas) —
  // rotated with the camera, it points where the camera faces
  "vt-camera-arrow": () => draw(S, paintCameraArrow),
  // LEGEND glyph for "facing a published heading": the two map layers
  // (vt-camera + vt-camera-arrow) drawn as one
  "vt-camera-facing": () => draw(S, (ctx, s) => { paintCamera(ctx, s); paintCameraArrow(ctx, s); }),
  // ── license plate readers (lib/plateReaders.ts) ──
  // one mapped facing: a plate with an arrow ahead of it, POINTING UP
  // (north) so icon-rotate turns it to the facing OpenStreetMap gives
  "vt-plate-reader": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m, 0.5); ctx.lineTo(m + 6.5, 13); ctx.lineTo(m - 6.5, 13); ctx.closePath(); ctx.fill();
    paintPlate(ctx, m - 16, 18, 32, 15);
  }),
  // several mapped facings or an arc: the round plate with an arrow on every side
  "vt-plate-reader-several": () => draw(S, (ctx, s) => {
    const m = s / 2;
    paintPlateDisc(ctx, s, 11.5);
    for (let i = 0; i < 4; i++) {
      ctx.save(); ctx.translate(m, m); ctx.rotate((i * Math.PI) / 2);
      ctx.beginPath(); ctx.moveTo(0, -19.5); ctx.lineTo(5, -13.5); ctx.lineTo(-5, -13.5); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
  }),
  // facing not mapped: the round plate alone, the same from every side
  "vt-plate-reader-round": () => draw(S, (ctx, s) => paintPlateDisc(ctx, s, 15)),
  // ── air-quality monitors (2026-12-16, lib/airMonitors.ts) ──
  // an air-monitoring shelter: a filled station box with a sampling inlet mast
  // and its rain cap on the roof (the PM inlet every AirNow site photo shows);
  // tinted by EPA AQI category
  "vt-aq-monitor": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.fillRect(7, m + 1, s - 14, s - m - 5);                                       // shelter
    ctx.lineWidth = 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, m + 1); ctx.lineTo(m, 9); ctx.stroke();           // inlet mast
    ctx.beginPath(); ctx.ellipse(m, 7, 7, 3, 0, 0, Math.PI * 2); ctx.fill();         // inlet rain cap
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(m + 7, m + 1); ctx.lineTo(m + 7, m - 5); ctx.stroke(); // second inlet
  }),
  // the same station drawn hollow: it measures, but has no current reading
  "vt-aq-monitor-none": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.strokeRect(8, m + 2, s - 16, s - m - 7);
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, m + 2); ctx.lineTo(m, 10); ctx.stroke();
    ctx.beginPath(); ctx.ellipse(m, 7.5, 6.5, 2.6, 0, 0, Math.PI * 2); ctx.stroke();
  }),
  // volcano: mountain triangle with a crater notch at the peak + a filled
  // vent dot and two rising ash puffs — deliberately distinct from
  // vt-mineinfra's flat-roof shed and vt-nukefacility's building+trefoil
  // (no straight roofline, no building silhouette at all).
  "vt-volcano": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 6);              // peak (left slope start)
    ctx.lineTo(m - 3.5, 12);        // crater notch, left rim
    ctx.lineTo(m, 15.5);            // crater notch, floor
    ctx.lineTo(m + 3.5, 12);        // crater notch, right rim
    ctx.lineTo(s - 7, s - 8);       // right base
    ctx.lineTo(7, s - 8);           // left base
    ctx.closePath();
    ctx.fill();
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillRect(9, s - 12, s - 18, 3.4);   // snow/scree seam near the base
    ctx.restore();
    ctx.beginPath(); ctx.arc(m, 13, 1.8, 0, Math.PI * 2); ctx.fill(); // vent
    ctx.beginPath(); ctx.arc(m - 2, 5, 1.6, 0, Math.PI * 2); ctx.fill();  // ash puff
    ctx.beginPath(); ctx.arc(m + 2.5, 2.5, 1.3, 0, Math.PI * 2); ctx.fill(); // ash puff
  }),
  // train: locomotive nose-up — rounded body, cab window notch, nose taper
  // (points "up"/north so icon-rotate can turn it to bearing when known)
  "vt-train": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);                          // nose tip
    ctx.lineTo(m + 7, 12);
    ctx.lineTo(m + 7, s - 8);
    ctx.lineTo(m - 7, s - 8);
    ctx.lineTo(m - 7, 12);
    ctx.closePath(); ctx.fill();
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.fillRect(m - 4.5, 14, 9, 4);           // cab window
    ctx.fillRect(m - 4.5, s - 16, 9, 3);       // body seam
    ctx.restore();
  }),
  // nuclear fuel-cycle/production facility: industrial building + trefoil
  // over the door — a FACILITY (enrichment/reprocessing/weapons complex),
  // distinct from the monitor (bare trefoil), the accident (triangle) and
  // the power plant (atom)
  "vt-nukefacility": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.strokeRect(7, m - 4, s - 14, m + 0.5);          // building body
    ctx.beginPath();                                    // flat industrial roof + stack
    ctx.moveTo(7, m - 4); ctx.lineTo(m - 3, 8); ctx.lineTo(s - 7, 8); ctx.lineTo(s - 7, m - 4);
    ctx.stroke();
    const cy = m + 6;                                   // trefoil on the body
    for (let i = 0; i < 3; i++) {
      const a0 = -Math.PI / 2 + i * (2 * Math.PI / 3) - Math.PI / 6;
      ctx.beginPath();
      ctx.moveTo(m, cy);
      ctx.arc(m, cy, 6.5, a0, a0 + Math.PI / 3);
      ctx.closePath(); ctx.fill();
    }
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m, cy, 2.8, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    ctx.beginPath(); ctx.arc(m, cy, 1.5, 0, Math.PI * 2); ctx.fill();
  }),
  // nuclear accident/incident: hazard triangle enclosing a trefoil — reads
  // instantly as "nuclear event" and distinctly from the plain-trefoil
  // monitor and the atom-symbol power plant (symbol directive 2026-07-12:
  // a meltdown must not look like a test or a plant)
  "vt-meltdown": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3.2;
    ctx.lineJoin = "round";
    ctx.beginPath();                                   // warning triangle
    ctx.moveTo(m, 4); ctx.lineTo(s - 4, s - 6); ctx.lineTo(4, s - 6);
    ctx.closePath(); ctx.stroke();
    const cy = m + 4.5;                                // trefoil inside
    for (let i = 0; i < 3; i++) {
      const a0 = -Math.PI / 2 + i * (2 * Math.PI / 3) - Math.PI / 6;
      ctx.beginPath();
      ctx.moveTo(m, cy);
      ctx.arc(m, cy, 8, a0, a0 + Math.PI / 3);
      ctx.closePath(); ctx.fill();
    }
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m, cy, 3.4, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    ctx.beginPath(); ctx.arc(m, cy, 1.8, 0, Math.PI * 2); ctx.fill();
  }),
  // radiation monitor: trefoil — three 60° wedges + hub (the international
  // ionizing-radiation symbol; per-feature icon-color carries the dose band)
  "vt-radiation": () => draw(S, (ctx, s) => {
    const m = s / 2;
    for (let i = 0; i < 3; i++) {
      const a0 = -Math.PI / 2 + i * (2 * Math.PI / 3) - Math.PI / 6;
      ctx.beginPath();
      ctx.moveTo(m, m);
      ctx.arc(m, m, 15, a0, a0 + Math.PI / 3);
      ctx.closePath(); ctx.fill();
    }
    ctx.save(); ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m, m, 6.5, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    ctx.beginPath(); ctx.arc(m, m, 3.2, 0, Math.PI * 2); ctx.fill();
  }),
  // ── nuclear-test emplacement silhouettes (symbol directive 2026-07-12:
  // symbols not dots, so airburst vs tower/surface vs water vs underground
  // shaft reads at a glance; per-feature icon-color carries the country tint) ──
  // airburst (airdrop/balloon/rocket/space/atmospheric): radiating starburst
  "vt-nuke-air": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.lineWidth = 3;
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      const r0 = i % 2 ? 8 : 9, r1 = i % 2 ? 13 : 17;   // alternating ray lengths
      ctx.beginPath();
      ctx.moveTo(m + r0 * Math.cos(a), m + r0 * Math.sin(a));
      ctx.lineTo(m + r1 * Math.cos(a), m + r1 * Math.sin(a));
      ctx.stroke();
    }
  }),
  // land surface / tower burst: mushroom cloud on a baseline
  "vt-nuke-ground": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, 13, 9, Math.PI, 0); ctx.closePath(); ctx.fill(); // cap
    ctx.fillRect(m - 3, 13, 6, 13);                                              // stem
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(m - 14, s - 8); ctx.lineTo(m + 14, s - 8); ctx.stroke(); // ground
  }),
  // water surface / barge / underwater: burst dome over waves
  "vt-nuke-water": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.arc(m, m + 2, 7, Math.PI, 0); ctx.closePath(); ctx.fill(); // dome
    ctx.fillRect(m - 2.5, m - 12, 5, 8);                                            // column
    ctx.lineWidth = 3;
    ctx.beginPath();                                                                // waves
    ctx.moveTo(m - 14, m + 9);
    ctx.quadraticCurveTo(m - 7, m + 4, m, m + 9);
    ctx.quadraticCurveTo(m + 7, m + 14, m + 14, m + 9);
    ctx.stroke();
  }),
  // underground (shaft/tunnel/gallery/crater): ground line, shaft, contained burst below
  "vt-nuke-ug": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(m - 14, 10); ctx.lineTo(m + 14, 10); ctx.stroke(); // surface
    ctx.fillRect(m - 2, 10, 4, 9);                                                  // shaft
    const by = m + 7;                                                               // burst below ground
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4;
      const r = i % 2 ? 4.5 : 7.5;
      ctx[i ? "lineTo" : "moveTo"](m + r * Math.cos(a), by + r * Math.sin(a));
    }
    ctx.closePath(); ctx.fill();
  }),
  // military installation (static reference geography, human-specced
  // 2026-07-17): heater shield enclosing crossed swords — reads "military
  // base" at a glance (symbols-not-dots directive). icon-color carries the
  // OPERATOR NATION from the muted palette; no red/threat styling. The
  // polygon fill/outline layers stay unchanged — this replaces only the
  // low-zoom centroid dot.
  "vt-military": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.lineWidth = 3;
    ctx.beginPath();                                   // heater shield
    ctx.moveTo(m - 12, 6);
    ctx.lineTo(m + 12, 6);
    ctx.lineTo(m + 12, m + 2);
    ctx.quadraticCurveTo(m + 12, s - 10, m, s - 4);
    ctx.quadraticCurveTo(m - 12, s - 10, m - 12, m + 2);
    ctx.closePath();
    ctx.stroke();
    ctx.beginPath();                                   // crossed swords (tips up)
    ctx.moveTo(m + 6, 11); ctx.lineTo(m - 6, s - 13);
    ctx.moveTo(m - 6, 11); ctx.lineTo(m + 6, s - 13);
    ctx.stroke();
    ctx.lineWidth = 2.6;                               // crossguards near the hilts
    ctx.beginPath();
    ctx.moveTo(m - 5.8, m + 0.9); ctx.lineTo(m - 0.2, m + 5.1);
    ctx.moveTo(m + 0.2, m + 5.1); ctx.lineTo(m + 5.8, m + 0.9);
    ctx.stroke();
  }),
  // PFAS drinking-water detection (Location Context Engine hazard layer):
  // water droplet with a chemical-ring cutout — distinct from the radiation
  // trefoil and nuke-test/accident silhouettes. icon-color carries the
  // detected-analyte-COUNT bucket (a factual count), never a risk tier.
  "vt-pfas": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, 4);
    ctx.bezierCurveTo(m + 11, 17, m + 10, s - 6, m, s - 5);
    ctx.bezierCurveTo(m - 10, s - 6, m - 11, 17, m, 4);
    ctx.closePath();
    ctx.fill();
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    const hr = 5.5, hy = m + 3;
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = (Math.PI / 3) * i - Math.PI / 2;
      const px = m + hr * Math.cos(a), py = hy + hr * Math.sin(a);
      if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }),
  // satellite-detected methane plume (GEM GMET, symbols-not-dots directive):
  // a rising billow narrowing to a point at its ground source, with wavy
  // dispersal cutouts — reads as "venting gas", distinct from the flame
  // (vt-fire), trefoil (vt-radiation), and water-droplet (vt-pfas) marks.
  // icon-color carries the nearest-asset match kind (oil/gas vs coal vs
  // unmatched), never a risk/severity claim (RAW proximity fact only).
  "vt-plume": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m, s - 4);
    ctx.bezierCurveTo(m - 9, s - 12, m - 11, 10, m - 5, 6);
    ctx.bezierCurveTo(m - 1, 2, m + 1, 2, m + 5, 6);
    ctx.bezierCurveTo(m + 11, 10, m + 9, s - 12, m, s - 4);
    ctx.closePath();
    ctx.fill();
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m - 6, m - 3); ctx.quadraticCurveTo(m, m - 6, m + 6, m - 3); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 5, m + 5); ctx.quadraticCurveTo(m, m + 2, m + 5, m + 5); ctx.stroke();
    ctx.restore();
  }),
  // EPA Superfund NPL hazard site (symbols-not-dots debt closed —
  // research/location_context_engine.md's 2026-07-15 REMAINING DEBT note:
  // superfund/waterviolators predated the 2026-07-12 directive and still
  // rendered as bare "circle" layers): a waste drum with two band cutouts
  // — reads as "toxic-waste site", distinct from vt-meltdown's
  // triangle+trefoil and vt-nukefacility's building+trefoil. icon-color
  // carries the NPL status (unchanged from the prior circle-color logic).
  "vt-superfund": () => draw(S, (ctx, s) => {
    const m = s / 2;
    const bw = 17, bh = 24, bx = m - bw / 2, by = 6, r = 3;
    ctx.beginPath();
    ctx.moveTo(bx + r, by);
    ctx.lineTo(bx + bw - r, by);
    ctx.quadraticCurveTo(bx + bw, by, bx + bw, by + r);
    ctx.lineTo(bx + bw, by + bh - r);
    ctx.quadraticCurveTo(bx + bw, by + bh, bx + bw - r, by + bh);
    ctx.lineTo(bx + r, by + bh);
    ctx.quadraticCurveTo(bx, by + bh, bx, by + bh - r);
    ctx.lineTo(bx, by + r);
    ctx.quadraticCurveTo(bx, by, bx + r, by);
    ctx.closePath();
    ctx.fill();
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillRect(bx - 1, by + bh * 0.32, bw + 2, 2.4); // barrel bands
    ctx.fillRect(bx - 1, by + bh * 0.68, bw + 2, 2.4);
    ctx.restore();
  }),
  // EPA ECHO Clean Water Act chronic violator (same symbols-not-dots
  // debt-closing pass as vt-superfund above): an outfall pipe dripping
  // discharge — reads as "effluent/discharge", distinct from vt-pfas's
  // closed teardrop and vt-plume's rising billow. icon-color carries the
  // violation-kind bucket (effluent/report/schedule/other, unchanged from
  // the prior circle-color logic).
  "vt-outfall": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(5, m - 5); ctx.lineTo(m + 3, m - 5); ctx.stroke(); // pipe
    ctx.beginPath(); ctx.arc(m + 3, m - 5, 3.6, 0, Math.PI * 2); ctx.fill();        // outlet ring
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath(); ctx.arc(m + 3, m - 5, 1.6, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.beginPath();                                                               // three drip drops
    for (const [dx, dy0] of [[-4, m + 2], [1, m + 5], [6, m + 2]] as const) {
      ctx.moveTo(m + dx, dy0 - 2.5);
      ctx.bezierCurveTo(m + dx + 2, dy0 + 2, m + dx + 2, dy0 + 4.5, m + dx, dy0 + 6);
      ctx.bezierCurveTo(m + dx - 2, dy0 + 4.5, m + dx - 2, dy0 + 2, m + dx, dy0 - 2.5);
    }
    ctx.fill();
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
  "vt-minepit": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.lineJoin = "round";
    const widths = [15, 10.5, 6.5];
    const ys = [10, 17, 24];
    for (let i = 0; i < 3; i++) {
      ctx.beginPath(); ctx.moveTo(m - widths[i], ys[i]); ctx.lineTo(m + widths[i], ys[i]); ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(m - widths[0], ys[0]); ctx.lineTo(m - widths[1], ys[1]); ctx.lineTo(m - widths[2], ys[2]);
    ctx.moveTo(m + widths[0], ys[0]); ctx.lineTo(m + widths[1], ys[1]); ctx.lineTo(m + widths[2], ys[2]);
    ctx.stroke();
  }),
  // ventilation system: fan housing ring + three curved blades around a hub
  // — deliberately distinct from vt-radiation's flat trefoil wedges (open
  // ring + narrow teardrop blades vs. a filled three-sector disc).
  "vt-minevent": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(m, m, 13, 0, Math.PI * 2); ctx.stroke();
    for (let i = 0; i < 3; i++) {
      ctx.save();
      ctx.translate(m, m);
      ctx.rotate(-Math.PI / 2 + i * ((2 * Math.PI) / 3));
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.quadraticCurveTo(7, -8, 2, -11);
      ctx.quadraticCurveTo(-2, -7, 0, 0);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
    ctx.beginPath(); ctx.arc(m, m, 2.4, 0, Math.PI * 2); ctx.fill();
  }),
  // degasification system: wellhead (stem + cap valve + side offtake) with a
  // downward drainage arrow — distinct from vt-plume's rising billow and
  // vt-fire's flame.
  "vt-minegas": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(m, 8); ctx.lineTo(m, s - 10); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 8, 8); ctx.lineTo(m + 8, 8); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m, 14); ctx.lineTo(m + 9, 14); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(m - 4, s - 13); ctx.lineTo(m, s - 6); ctx.lineTo(m + 4, s - 13);
    ctx.stroke();
  }),
  // other catalogued mine infrastructure (prep plants, coal storage, CHP):
  // pitched-roof shed + chimney — a generic industrial-building glyph,
  // deliberately roofline-distinct from vt-nukefacility's flat industrial
  // roof + trefoil.
  "vt-mineinfra": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 3;
    ctx.strokeRect(7, m - 2, s - 14, m - 4);
    ctx.beginPath();
    ctx.moveTo(7, m - 2); ctx.lineTo(m, m - 10); ctx.lineTo(s - 7, m - 2);
    ctx.stroke();
    ctx.fillRect(m + 4, m - 16, 3, 8);
  }),
  // ── GEM coal terminals (symbols-not-dots directive): icon SHAPE encodes
  // GEM's own "Terminal Type" (exports/imports/domestic/mixed/unstated —
  // classifyTerminalType()); icon COLOR carries lifecycle Status. A stockpile
  // mound is the shared base glyph; a directional arrow (out/in/both) or its
  // absence (domestic, unstated) reads at a glance without a click. ──
  // domestic-only: a plain stockpile, no cross-border arrow at all.
  "vt-coalpile": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(6, s - 8); ctx.lineTo(m - 7, 11); ctx.lineTo(m + 7, 11); ctx.lineTo(s - 6, s - 8);
    ctx.closePath(); ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(4, s - 8); ctx.lineTo(s - 4, s - 8); ctx.stroke(); // base line
  }),
  // exports: pile on the left, arrow loading OUT to the right (toward the ship).
  "vt-coalexport": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(3, s - 8); ctx.lineTo(10, 15); ctx.lineTo(18, 15); ctx.lineTo(20, s - 8);
    ctx.closePath(); ctx.fill();
    ctx.lineWidth = 3.2; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(21, m); ctx.lineTo(s - 7, m); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s - 13, m - 5.5); ctx.lineTo(s - 5, m); ctx.lineTo(s - 13, m + 5.5); ctx.closePath(); ctx.fill();
  }),
  // imports: pile on the right, arrow arriving IN from the left.
  "vt-coalimport": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(s - 3, s - 8); ctx.lineTo(s - 10, 15); ctx.lineTo(s - 18, 15); ctx.lineTo(s - 20, s - 8);
    ctx.closePath(); ctx.fill();
    ctx.lineWidth = 3.2; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(7, m); ctx.lineTo(s - 21, m); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(13, m - 5.5); ctx.lineTo(5, m); ctx.lineTo(13, m + 5.5); ctx.closePath(); ctx.fill();
  }),
  // mixed (both roles at one terminal): centered pile, arrows both ways.
  "vt-coalmixed": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath();
    ctx.moveTo(m - 8, s - 8); ctx.lineTo(m - 3.5, 19); ctx.lineTo(m + 3.5, 19); ctx.lineTo(m + 8, s - 8);
    ctx.closePath(); ctx.fill();
    ctx.lineWidth = 2.6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(3, 9); ctx.lineTo(m - 10, 9); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 4, 5); ctx.lineTo(3, 9); ctx.lineTo(m - 4, 13); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(m + 10, 9); ctx.lineTo(s - 3, 9); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m + 4, 5); ctx.lineTo(s - 3, 9); ctx.lineTo(m + 4, 13); ctx.closePath(); ctx.fill();
  }),
  // ── GEM iron ore mines (server/gemIronOreMines.ts): one glyph for the
  // whole layer (a single catalogued "kind" — no per-row role field the
  // way coal terminals has); icon-color carries lifecycle Operating
  // status instead (symbols-not-dots directive still applies to color).
  // Same terraced open-pit cross-section as vt-minepit (both are real
  // open-pit mines) but with a filled ore nugget resting in the pit
  // floor — deliberately distinct silhouette so the two GEM mine layers
  // never read as the same dot at a glance. ──
  "vt-oremine": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.lineJoin = "round";
    const widths = [15, 10.5, 6.5];
    const ys = [8, 14.5, 21];
    for (let i = 0; i < 3; i++) {
      ctx.beginPath(); ctx.moveTo(m - widths[i], ys[i]); ctx.lineTo(m + widths[i], ys[i]); ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(m - widths[0], ys[0]); ctx.lineTo(m - widths[1], ys[1]); ctx.lineTo(m - widths[2], ys[2]);
    ctx.moveTo(m + widths[0], ys[0]); ctx.lineTo(m + widths[1], ys[1]); ctx.lineTo(m + widths[2], ys[2]);
    ctx.stroke();
    ctx.beginPath(); // ore nugget resting on the pit floor
    ctx.moveTo(m, ys[2] + 2.5); ctx.lineTo(m + 5, ys[2] + 7); ctx.lineTo(m, ys[2] + 11.5); ctx.lineTo(m - 5, ys[2] + 7);
    ctx.closePath(); ctx.fill();
  }),
  // ── USGS critical-mineral deposits (2026-12-16, lib/criticalMinerals.ts): one
  // silhouette per COMMODITY CLASS (presence-priority over the release's own
  // critical-mineral list); colour carries the release's production/resources
  // category. Same mine family as vt-oremine, never a bare dot. ──
  // copper / lead / zinc / silver: crossed pick and hammer (the classic mine mark)
  "vt-cm-base": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 3.2; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(7, s - 6); ctx.lineTo(s - 9, 9); ctx.stroke();      // pick handle
    ctx.beginPath(); ctx.moveTo(s - 6, s - 6); ctx.lineTo(9, 9); ctx.stroke();      // hammer handle
    ctx.beginPath(); ctx.moveTo(s - 17, 5); ctx.quadraticCurveTo(s - 7, 6, s - 4, 16); ctx.stroke();   // pick head
    ctx.save(); ctx.translate(9, 9); ctx.rotate(Math.PI / 4); ctx.fillRect(-7, -3.5, 14, 7); ctx.restore();   // hammer head
  }),
  // battery metals: a battery outline with its terminal and a charge bar
  "vt-cm-battery": () => draw(S, (ctx, s) => {
    ctx.lineWidth = 2.8;
    ctx.strokeRect(9, 7, s - 18, s - 11);
    ctx.fillRect(s / 2 - 4, 3, 8, 4);
    ctx.fillRect(13, s / 2 + 1, s - 26, s / 2 - 9);
  }),
  // rare earths: a hexagonal crystal with a centre dot
  "vt-cm-ree": () => draw(S, (ctx, s) => {
    const m = s / 2; ctx.lineWidth = 3;
    ctx.beginPath();
    for (let i = 0; i < 6; i++) { const a = Math.PI / 6 + (i * Math.PI) / 3; const x = m + 13 * Math.cos(a), y = m + 13 * Math.sin(a); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.arc(m, m, 4, 0, Math.PI * 2); ctx.fill();
  }),
  // platinum-group metals: a filled faceted gem (diamond)
  "vt-cm-pgm": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.beginPath(); ctx.moveTo(m - 13, m - 4); ctx.lineTo(m - 7, m - 11); ctx.lineTo(m + 7, m - 11); ctx.lineTo(m + 13, m - 4); ctx.lineTo(m, m + 13); ctx.closePath(); ctx.fill();
  }),
  // uranium: an atom (two crossed orbits and a nucleus); deliberately not the radiation trefoil
  "vt-cm-uranium": () => draw(S, (ctx, s) => {
    const m = s / 2; ctx.lineWidth = 2.4;
    for (const a of [Math.PI / 4, -Math.PI / 4]) { ctx.beginPath(); ctx.ellipse(m, m, 14, 6, a, 0, Math.PI * 2); ctx.stroke(); }
    ctx.beginPath(); ctx.arc(m, m, 3.6, 0, Math.PI * 2); ctx.fill();
  }),
  // alloy / tech metals: an anvil
  "vt-cm-alloy": () => draw(S, (ctx, s) => {
    ctx.beginPath();
    ctx.moveTo(4, 9); ctx.lineTo(s - 6, 9); ctx.lineTo(s - 6, 15); ctx.lineTo(s - 11, 17); ctx.lineTo(s - 11, 21);
    ctx.lineTo(s - 6, s - 5); ctx.lineTo(8, s - 5); ctx.lineTo(13, 21); ctx.lineTo(13, 17); ctx.quadraticCurveTo(6, 16, 4, 9);
    ctx.closePath(); ctx.fill();
  }),
  // industrial minerals: a stockpile cone on a slab
  "vt-cm-industrial": () => draw(S, (ctx, s) => {
    ctx.beginPath(); ctx.moveTo(4, s - 8); ctx.lineTo(s / 2, 7); ctx.lineTo(s - 4, s - 8); ctx.closePath(); ctx.fill();
    ctx.fillRect(3, s - 6, s - 6, 3);
  }),
  // chemical plant: Erlenmeyer flask — neck, flared body, liquid fill line
  "vt-flask": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.4;
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(m - 3, m - 15); ctx.lineTo(m - 3, m - 3);
    ctx.lineTo(m - 11, m + 14); ctx.lineTo(m + 11, m + 14); ctx.lineTo(m + 3, m - 3);
    ctx.lineTo(m + 3, m - 15);
    ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 5.5, m - 15); ctx.lineTo(m + 5.5, m - 15); ctx.stroke(); // neck cap
    ctx.beginPath(); // liquid fill below the flare line
    ctx.moveTo(m - 7, m + 5.5); ctx.lineTo(m - 11, m + 14); ctx.lineTo(m + 11, m + 14); ctx.lineTo(m + 7, m + 5.5);
    ctx.closePath(); ctx.fill();
  }),
  // ── US petroleum refineries (2026-12-16, lib/refineries.ts): one silhouette
  // per KIND as read from EIA's published unit list; colour carries the
  // published crude-distillation capacity class. Deliberately not vt-oil
  // (a power plant's fuel) nor vt-flask (a chemical plant). ──
  // refinery with cracking/coking units: a tall distillation column, a second
  // shorter (cracker) column joined by a pipe rack, and a flare stack
  "vt-refinery": () => draw(S, (ctx, s) => {
    ctx.fillRect(7, 5, 6, s - 9);                                // main column
    ctx.fillRect(17, 12, 7, s - 16);                             // cracker / coker drum
    ctx.fillRect(4, s - 6, s - 8, 3);                            // ground slab
    ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(13, 15); ctx.lineTo(17, 15); ctx.stroke();   // pipe rack
    ctx.fillRect(s - 7, 4, 2.5, s - 8);                          // flare stack
    ctx.beginPath(); ctx.moveTo(s - 5.75, 0.5); ctx.lineTo(s - 3.5, 4.5); ctx.lineTo(s - 8, 4.5); ctx.closePath(); ctx.fill();
  }),
  // refinery, no cracking/coking published: a single distillation column with trays and a slab
  "vt-refinery-simple": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.strokeRect(m - 5, 4, 10, s - 9);
    for (const y of [11, 17, 23]) { ctx.beginPath(); ctx.moveTo(m - 5, y); ctx.lineTo(m + 5, y); ctx.stroke(); }
    ctx.fillRect(m - 13, s - 6, 26, 3);
  }),
  // plant without crude distillation (downstream units only): a squat drum on a slab, no column
  "vt-refinery-downstream": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.6;
    ctx.strokeRect(m - 10, 12, 20, s - 18);
    ctx.beginPath(); ctx.moveTo(m - 10, 18); ctx.lineTo(m + 10, 18); ctx.stroke();
    ctx.fillRect(m - 1.5, 5, 3, 7);
    ctx.fillRect(m - 13, s - 6, 26, 3);
  }),
  // LNG shipyard: gantry crane (two legs + boom, the real silhouette a
  // shipbuilding yard reads as from above) over a hull on the ways below —
  // deliberately NOT vt-tanker/vt-cargo (a BUILD site, not a vessel
  // position; per SYMBOLS NOT DOTS this must read as a different kind)
  "vt-shipyard": () => draw(S, (ctx, s) => {
    const m = s / 2;
    ctx.lineWidth = 2.8;
    ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(m - 10, s - 11); ctx.lineTo(m - 10, 9); ctx.stroke();  // left leg
    ctx.beginPath(); ctx.moveTo(m + 10, s - 11); ctx.lineTo(m + 10, 9); ctx.stroke();  // right leg
    ctx.beginPath();                                                                   // boom + apex
    ctx.moveTo(m - 13, 9); ctx.lineTo(m - 10, 3); ctx.lineTo(m + 10, 3); ctx.lineTo(m + 13, 9);
    ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m - 13, 9); ctx.lineTo(m + 13, 9); ctx.stroke();       // boom rail
    ctx.beginPath();                                                                   // hull on the ways
    ctx.moveTo(m - 9, s - 11); ctx.lineTo(m + 9, s - 11);
    ctx.lineTo(m + 6, s - 5); ctx.lineTo(m - 6, s - 5);
    ctx.closePath(); ctx.fill();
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

// ── tide / water-level gauge (2026-12-16, lib/tideGauges.ts): a rise-and-fall arrow over two
// stacked water lines (high and low water) — deliberately distinct from vt-gauge (the river
// staff with ticks) and vt-buoy (a floating hull)
shapes["vt-tide-gauge"] = () => draw(S, (ctx, s) => {
  const m = s / 2;
  ctx.lineWidth = 3; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(m, 7); ctx.lineTo(m, 20); ctx.stroke();                                   // arrow shaft
  ctx.beginPath(); ctx.moveTo(m, 2); ctx.lineTo(m + 5.5, 8.5); ctx.lineTo(m - 5.5, 8.5); ctx.closePath(); ctx.fill(); // up (flood)
  ctx.beginPath(); ctx.moveTo(m, 25); ctx.lineTo(m + 5.5, 18.5); ctx.lineTo(m - 5.5, 18.5); ctx.closePath(); ctx.fill(); // down (ebb)
  for (const y of [s - 11, s - 4.5]) {                                                                  // high and low water
    ctx.beginPath(); ctx.moveTo(3, y);
    for (let x = 3; x <= s - 3; x += 1) ctx.lineTo(x, y + Math.sin((x - 3) / 3) * 1.8);
    ctx.stroke();
  }
});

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
  const img = make();
  rasterCache.set(name, img);
  return img;
}

/** Names of every registry shape (tests; the legend/map parity checks). */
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
  for (const [status, mark] of Object.entries(STATUS_MARK)) {
    shapes[statusIconName(base, status)] = () => {
      const img = rasterOf(base)!;
      const c = document.createElement("canvas");
      c.width = c.height = img.width;
      const ctx = c.getContext("2d", ICON_CANVAS_2D)!;
      ctx.putImageData(img, 0, 0);
      ctx.fillStyle = "#fff"; ctx.strokeStyle = "#fff";
      paintMark(ctx, img.width, mark);
      return ctx.getImageData(0, 0, img.width, img.height);
    };
  }
}

export function iconNames(): string[] {
  return Object.keys(shapes);
}

/** Register all SDF icons on a maplibre map (idempotent). */
export function registerIcons(map: any) {
  for (const name of Object.keys(shapes)) {
    if (!map.hasImage || map.hasImage(name)) continue;
    map.addImage(name, rasterOf(name)!, { sdf: true });
  }
}

/** Render a registry shape to a tinted data-URL for the LEGEND (and any
 *  other UI). Draws the SAME ImageData the map registers, then tints it the
 *  way maplibre tints SDF icons (icon-color) — legend and map are the same
 *  source of truth by construction and can never diverge (DESIGN.md legend
 *  rule). Cached per (name,color): the legend re-renders freely. */
const iconUrlCache = new Map<string, string>();
export function iconDataURL(name: string, color: string, out = 18): string {
  const key = `${name}|${color}|${out}`;
  const hit = iconUrlCache.get(key);
  if (hit) return hit;
  const img = rasterOf(name);
  if (!img) return "";
  const c = document.createElement("canvas");
  c.width = c.height = S;
  const ctx = c.getContext("2d", ICON_CANVAS_2D)!;
  ctx.putImageData(img, 0, 0);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, S, S);
  const o = document.createElement("canvas");
  o.width = o.height = out;
  o.getContext("2d", ICON_CANVAS_2D)!.drawImage(c, 0, 0, out, out);
  const url = o.toDataURL();
  iconUrlCache.set(key, url);
  return url;
}

export const AIRCRAFT_ICON: Record<AircraftClass, string> = {
  jet: "vt-jet", turboprop: "vt-prop", piston: "vt-prop",
  helicopter: "vt-heli", unknown: "vt-plane",
};

export const VESSEL_ICON: Record<VesselClass, string> = {
  tanker: "vt-tanker", cargo: "vt-cargo", passenger: "vt-cargo",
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
  unstated: "vt-mineinfra",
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
