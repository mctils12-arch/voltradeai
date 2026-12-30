// A CLICKED OBJECT STAYS IN VIEW (owner 2026-12-27: "when you click on an
// object it sends you to it"; "other blocks that pop up dont block things").
//
// On a phone the card is one full page (owner 2026-12-15, lib/detailCard.ts),
// which hid the very object the tap had flown to. It now opens as the lower
// part of the map with the object above it, and its bar resizes it: up to the
// full page, down to the selection bar, or to any height between, which the
// next card opens at. A tap on the handle goes between the part and the page.
//
// viewPadding is for every screen: when a card stands over the middle of the
// map, the middle of the view becomes the middle of what is left of it.

import { getPanelPrefs, savePanelPrefs, type PanelRect } from "./panelLayout.ts";

export type SheetRest = { at: "bar" } | { at: "part"; pct: number } | { at: "page" };

/** the height a card opens at on a phone, percent of the map */
export const SHEET_PCT = 48;
/** let go above this it is the page, below that the bar */
export const SHEET_PAGE_PCT = 82;
export const SHEET_BAR_PCT = 26;
/** a flick this fast goes on to the next stop, percent of the map per second */
const FLICK = 120;
const PREF_ID = "card-sheet";

/** Where a sheet let go at `pct` of the map's height comes to rest. `v` is
 *  its speed in percent per second, up positive. Pure. */
export function sheetRest(pct: number, v = 0): SheetRest {
  if (v > FLICK) return pct > SHEET_PCT ? { at: "page" } : { at: "part", pct: SHEET_PCT };
  if (v < -FLICK) return pct < SHEET_PCT ? { at: "bar" } : { at: "part", pct: SHEET_PCT };
  if (pct >= SHEET_PAGE_PCT) return { at: "page" };
  if (pct <= SHEET_BAR_PCT) return { at: "bar" };
  return { at: "part", pct: Math.round(pct) };
}

/** the half-open layers sheet, percent of the map (components/LayersSheet.tsx) */
export const LAYERS_PCT = 56;
/** Where the layers sheet comes to rest: the whole map, its half, or away ("bar"). A flick goes one stop on from where
 *  the finger took it (`from`), so a quick pull down from the whole screen ends at the half and not off the map. Pure. */
export function layersRest(pct: number, v = 0, from = LAYERS_PCT): SheetRest {
  const half: SheetRest = { at: "part", pct: LAYERS_PCT };
  if (v > FLICK) return pct > LAYERS_PCT - 8 ? { at: "page" } : half;
  if (v < -FLICK) return from > 80 && pct > 34 ? half : { at: "bar" };
  return pct >= 78 ? { at: "page" } : pct <= 34 ? { at: "bar" } : half;
}

export function savedSheetPct(): number {
  const h = getPanelPrefs(PREF_ID).size?.h;
  return h && h > SHEET_BAR_PCT && h < SHEET_PAGE_PCT ? h : SHEET_PCT;
}
export function saveSheetPct(pct: number): void { savePanelPrefs(PREF_ID, { size: { h: pct } }); }

interface SheetPointer { clientY: number; pointerId: number; timeStamp: number; target: EventTarget | null }

/** Drag handlers for the sheet's bar. The height is written straight to the
 *  element while the finger moves; React hears only where it came to rest. */
export function sheetDragProps(getEl: () => HTMLElement | null, rest: (r: SheetRest) => void, stops: (pct: number, v: number, from: number) => SheetRest = sheetRest) {
  let d: { id: number; y: number; h: number; mapH: number; moved: boolean; ly: number; lt: number; v: number } | null = null;
  return {
    onPointerDown(e: SheetPointer) {
      const el = getEl();
      const t = e.target as Element | null;
      if (!el || (t?.closest("button") && !t.closest(".vt-card-handle"))) return;
      const mapH = (el.offsetParent as HTMLElement | null)?.clientHeight ?? 0;
      if (!mapH) return;
      d = { id: e.pointerId, y: e.clientY, h: el.offsetHeight, mapH, moved: false, ly: e.clientY, lt: e.timeStamp, v: 0 };
    },
    onPointerMove(e: SheetPointer) {
      const el = getEl();
      if (!d || !el || e.pointerId !== d.id) return;
      if (!d.moved) {
        if (Math.abs(e.clientY - d.y) < 6) return;
        d.moved = true;
        (e.target as Element | null)?.setPointerCapture?.(e.pointerId);
        el.setAttribute("data-vt-sheet-held", "");
      }
      const dt = Math.max(1, e.timeStamp - d.lt);
      d.v = 0.6 * d.v + 0.4 * (((d.ly - e.clientY) / d.mapH) * 100 * 1000) / dt;
      d.ly = e.clientY; d.lt = e.timeStamp;
      el.style.setProperty("--vt-sheet-h", `${Math.max(64, Math.min(d.mapH, d.h + d.y - e.clientY))}px`);
    },
    onPointerUp(e: SheetPointer) {
      const el = getEl();
      const g = d;
      d = null;
      if (!g?.moved || !el) return;
      el.removeAttribute("data-vt-sheet-held");
      el.style.removeProperty("--vt-sheet-h");
      const v = e.timeStamp - g.lt > 80 ? 0 : g.v; // it stood still before it was let go
      rest(stops(((g.h + g.y - e.clientY) / g.mapH) * 100, v, (g.h / g.mapH) * 100));
    },
    onPointerCancel() {
      const el = getEl();
      d = null;
      el?.removeAttribute("data-vt-sheet-held");
      el?.style.removeProperty("--vt-sheet-h");
    },
  };
}

export interface Pad { left: number; top: number; right: number; bottom: number }
export const NO_PAD: Pad = { left: 0, top: 0, right: 0, bottom: 0 };
export const samePad = (a: Pad, b: Pad): boolean =>
  Math.abs(a.left - b.left) < 2 && Math.abs(a.top - b.top) < 2 && Math.abs(a.right - b.right) < 2 && Math.abs(a.bottom - b.bottom) < 2;

/** One frame on the way of the view's middle to where the page wants it, or null when it is there. A flight to a plane
 *  carries its middle with it; a wheel turned on the way ended the flight, and the plane stood behind the card for
 *  good (Mike's Chrome, 2026-12-28). `dtSec` 0 = nothing yet. */
export function stepPad(cur: Partial<Pad>, want: Pad, dtSec: number): Pad | null {
  const at: Pad = { left: cur.left ?? 0, top: cur.top ?? 0, right: cur.right ?? 0, bottom: cur.bottom ?? 0 };
  if (samePad(at, want)) return null;
  const keep = Math.exp(-7 * Math.max(0, dtSec)), to = (a: number, b: number) => (Math.abs(a - b) * keep < 0.5 ? b : b + (a - b) * keep);
  return { left: to(at.left, want.left), top: to(at.top, want.top), right: to(at.right, want.right), bottom: to(at.bottom, want.bottom) };
}

/**
 * The map padding that puts the center of the view in the part of a `w` × `h`
 * map a card leaves free: none while the card keeps well clear of the middle,
 * or leaves nothing. `roof` is what stands along the top (the search field),
 * `floor` along the bottom (the altitude dock; a low one does not count). Pure.
 */
export function viewPadding(card: PanelRect | null, w: number, fullH: number, roof = 0, floor = 0): Pad {
  const dock = floor > 0.15 * fullH ? floor : 0;
  const p = cardPadding(card, w, fullH - dock, roof);
  return dock ? { ...p, bottom: Math.round(p.bottom + dock) } : p;
}

function cardPadding(card: PanelRect | null, w: number, h: number, roof: number): Pad {
  if (!card || !(w > 0 && h > 0)) return NO_PAD;
  const right = card.left + card.width, bottom = card.top + card.height;
  const near = 0.2 * Math.min(w, h);
  if (card.left > w / 2 + near || right < w / 2 - near || card.top > h / 2 + near || bottom < h / 2 - near) return NO_PAD;
  const free = [
    { size: card.left * h, pad: { ...NO_PAD, right: w - card.left } },
    { size: (w - right) * h, pad: { ...NO_PAD, left: right } },
    { size: card.top * w, pad: { ...NO_PAD, top: roof, bottom: h - card.top } },
    { size: (h - bottom) * w, pad: { ...NO_PAD, top: bottom } },
  ].sort((a, b) => b.size - a.size)[0];
  // a card over nearly everything leaves no middle to speak of
  if (free.size < 0.15 * w * h) return NO_PAD;
  const p = free.pad;
  return { left: Math.round(p.left), top: Math.round(p.top), right: Math.round(p.right), bottom: Math.round(p.bottom) };
}
