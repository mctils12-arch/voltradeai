// THE FAA AIRPORT DIAGRAM, IN THE SITE'S COLOURS (2026-12-28, human request: "use a plate"):
// asks where the current chart sits on the ground (GET /api/data/airport-diagram/:airport,
// server/airportDiagram.ts), renders it with the plate renderer the approach charts use, and turns
// black ink on white paper into light ink on nothing, so it lies on the dark card and the map.
// Nothing is redrawn or left out inside the crop: only the colours change. Pure but for
// loadDiagram(); pinned by airportDiagram.test.ts.

import { renderPlate } from "./pdfPlate.js";

export interface DiagramPlace {
  airport: string; url: string; name: string; cycle: string; from: string | null; to: string | null;
  page: { width: number; height: number };
  crop: { x0: number; y0: number; x1: number; y1: number };
  corners: Array<[number, number]>;
  ends: Array<{ id: string; x: number; y: number }>;
  notForNavigation: string;
}
export interface Diagram { place: DiagramPlace; canvas: HTMLCanvasElement }

/** longest side of the picture, px (1400 x 1400 RGBA is 7.8 MB) */
export const DIAGRAM_MAX_PX = 1400;
export const diagramUrl = (airport: string): string => `/api/data/airport-diagram/${encodeURIComponent(airport.toLowerCase())}`;

const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
/** the route's answer → where the chart sits, or null (not placed, or not in the expected form) */
export function parseDiagram(raw: unknown): DiagramPlace | null {
  const o = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : null;
  if (!o || o.placed !== true || typeof o.url !== "string" || !o.url.startsWith("/api/data/plates/")) return null;
  const c = o.crop as DiagramPlace["crop"] | null, p = o.page as DiagramPlace["page"] | null;
  if (!c || !p || ![c.x0, c.y0, c.x1, c.y1, p.width, p.height].every(fin) || !(c.x1 > c.x0 && c.y1 > c.y0)) return null;
  const corners = o.corners as DiagramPlace["corners"], ends = o.ends as DiagramPlace["ends"];
  if (!Array.isArray(corners) || corners.length !== 4 || !corners.every((q) => Array.isArray(q) && q.length === 2 && q.every(fin))) return null;
  if (!Array.isArray(ends) || !ends.every((e) => typeof e?.id === "string" && fin(e.x) && fin(e.y))) return null;
  const s = (v: unknown) => (typeof v === "string" ? v : "");
  return { airport: s(o.airport), url: o.url, name: s(o.name), cycle: s(o.cycle), from: s(o.from) || null, to: s(o.to) || null, page: p, crop: c, corners, ends, notForNavigation: s(o.notForNavigation) };
}

/** pavement is printed in a light grey: this curve lifts it enough to be seen on a dark card, black stays solid */
export const TONE = 0.7;
const SOLID = Uint8ClampedArray.from({ length: 256 }, (_, lum) => (lum > 250 ? 0 : Math.round(255 * ((255 - lum) / 255) ** TONE)));
/** Dark ink on paper → `ink` with the paper clear, in place. Darker = more solid; paper stays empty. */
export function inkOnly(px: Uint8ClampedArray, ink: [number, number, number]): void {
  for (let i = 0; i < px.length; i += 4) {
    const lum = (px[i] * 0.299 + px[i + 1] * 0.587 + px[i + 2] * 0.114) * (px[i + 3] / 255) + 255 - px[i + 3];
    px[i] = ink[0]; px[i + 1] = ink[1]; px[i + 2] = ink[2];
    px[i + 3] = SOLID[Math.min(255, Math.ceil(lum))];
  }
}

/** a runway of the chart in the crop's own box (origin top left, points): both ends, or null */
export function runwayInCrop(d: DiagramPlace, ends: readonly string[]): [[number, number], [number, number]] | null {
  const at = ends.map((id) => d.ends.find((e) => e.id === id));
  if (at.length !== 2 || !at[0] || !at[1]) return null;
  return [[at[0].x - d.crop.x0, d.crop.y1 - at[0].y], [at[1].x - d.crop.x0, d.crop.y1 - at[1].y]];
}

const DATE = /(\d{2})\/(\d{2})\/(\d{2})/;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "0901Z  12/24/26" → "Dec 24"; null when it is not a date */
const day = (s: string | null): string | null => { const m = s ? DATE.exec(s) : null; return m && MONTHS[Number(m[1]) - 1] ? `${MONTHS[Number(m[1]) - 1]} ${Number(m[2])}` : null; };
export function editionWords(d: Pick<DiagramPlace, "cycle" | "from" | "to">): string {
  const a = day(d.from), b = day(d.to);
  return a && b ? `FAA airport diagram, ${a} to ${b}` : `FAA airport diagram, edition ${d.cycle}`;
}

/** The current chart, placed and recoloured, `maxPx` on its longer side: a small box asks for the
 *  size it shows, because fine print squeezed by the browser turns to grain. null = the FAA has none
 *  that can be placed. */
export async function loadDiagram(airport: string, ink: [number, number, number], signal: AbortSignal, maxPx = DIAGRAM_MAX_PX): Promise<Diagram | null> {
  const r = await fetch(diagramUrl(airport), { signal });
  if (!r.ok) throw new Error(`airport diagram HTTP ${r.status}`);
  const place = parseDiagram(await r.json());
  if (!place) return null;
  const canvas = await renderPlate(place.url, { crop: place.crop, maxPx: Math.min(DIAGRAM_MAX_PX, maxPx), signal });
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("no 2d context");
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  inkOnly(img.data, ink);
  ctx.putImageData(img, 0, 0);
  return { place, canvas };
}
/** give the picture's memory back */
export const releaseDiagram = (d: Diagram | null): void => { if (d) { d.canvas.width = 0; d.canvas.height = 0; } };
