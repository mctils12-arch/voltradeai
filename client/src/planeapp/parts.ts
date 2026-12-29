// Small pieces of the page's own markup, shared by its screens.
import { pictureOf } from "./pictures";

export const esc = (s: unknown) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
export const ic = (d: string, s = 22) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
export const ICON = {
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>', layers: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>', back: '<path d="M15 5l-7 7 7 7"/>',
  star: '<path d="M12 3.500l2.600 5.400 5.900.8-4.300 4.100 1 5.900L12 16.900l-5.200 2.800 1-5.900L3.500 9.700l5.900-.8z"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/>', cal: '<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M8 3v4M16 3v4"/>',
  plane: '<path d="M12 3c1 0 1.500 1.200 1.500 2.500V9l7 4.500v2l-7-2v4l2 1.500V21L12 20l-3.500 1v-2l2-1.500v-4l-7 2v-2l7-4.500V5.500C10.500 4.200 11 3 12 3z"/>',
  compass: '<circle cx="12" cy="12" r="9"/><path d="M12 6l2.500 6L12 18l-2.500-6z"/>', cube: '<path d="M12 3l8 4.500v9L12 21l-8-4.500v-9z"/><path d="M4 7.500l8 4.500 8-4.500M12 12v9"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>', eye: '<path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>', plus: '<path d="M12 5v14M5 12h14"/>',
  route: '<circle cx="5" cy="18" r="2"/><circle cx="19" cy="6" r="2"/><path d="M7 18h7a3 3 0 0 0 0-6h-4a3 3 0 0 1 0-6h7"/>', aim: '<circle cx="12" cy="12" r="6"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.800v.2"/>', port: '<circle cx="12" cy="12" r="9"/><path d="M8.500 15.500l7-7" stroke-width="3.200" stroke-linecap="butt"/>',
} as const;
/** the plane's own type as a picture, or a plain outline when there is none of it */
export const picture = (type: string | null | undefined): string => { const src = pictureOf(type); return src ? `<img class="pic" src="${src}" alt="" loading="lazy">` : `<span class="pic none">${ic(ICON.plane, 24)}</span>`; };
/** what a tail number or a flight can be made of */
export const cleanQuery = (q: string): string => q.toUpperCase().replace(/[^A-Z0-9-]/g, "").slice(0, 10);
export function ago(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 90) return `${s} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 48 * 3600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
export function duration(sec: number): string {
  const m = Math.max(0, Math.round(sec / 60));
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}
