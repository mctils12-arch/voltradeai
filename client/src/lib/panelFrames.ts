// EVERY BOX ON THE MAP CAN BE RESIZED (owner 2026-12-27: "other blocks that pop
// up dont block things and can be resized and pin to the edges").
//
// One set of listeners on the map page, not a set of handles in every panel:
// a pointer within EDGE_PX of a listed panel's edge shows the resize cursor,
// and a press there takes the edge. Where a panel stands, what it pins to and
// its size live in the one record every panel already has (lib/panelLayout.ts);
// moving a panel by its grip, and pinning it by letting go near an edge, is
// panelDragProps there. The panels keep off each other through the arbiter
// (lib/panelArbiter.ts), which waits while a hand has an edge.
//
// The layers sheet is fixed to the right edge: only its left edge moves, and
// its width is a variable on the page (--vt-layers-w), because the navigation
// cluster and the altitude panel stand beside it.
//
// Below the drag width the boxes are sheets (lib/cardSheet.ts), not frames.
// Pointer events only; a panel's box is read only when the pointer is on it.

import {
  PANEL_DRAG_MIN_W, clampSize, edgeAt, getPanelPrefs, resizeRect, savePanelPrefs, savePanelSpot, setPanelDragging,
  dockFor, type PanelRect,
} from "./panelLayout.ts";

export const EDGE_PX = 6;
export const EDGE_PX_TOUCH = 14;
const OWN_BAR_PX = 4; // wider than its two borders: the panel itself has a scroll bar
export const LAYERS_W_VAR = "--vt-layers-w";
export const LAYERS_MIN_W = 260;
export const LAYERS_MAX_W = 560;

export interface PanelFrame { id: string; selector: string; edges: string }

export const PANEL_FRAMES: PanelFrame[] = [
  { id: "space-card", selector: ".vt-site-card.vt-space-card", edges: "nesw" },
  { id: "site-card", selector: ".vt-site-card:not(.vt-site-card-min):not(.vt-space-card)", edges: "nesw" },
  { id: "legend-float", selector: ".vt-legend-float", edges: "nesw" },
  { id: "time-machine", selector: ".vt-timescrub-panel", edges: "nesw" },
  { id: "analyst", selector: ".vt-analyst-panel", edges: "nesw" },
  { id: "layers-panel", selector: ".vt-layer-panel", edges: "w" },
];

const ANY = PANEL_FRAMES.map((f) => f.selector).join(", ");
export const frameOf = (el: Element): PanelFrame | undefined => PANEL_FRAMES.find((f) => el.matches(f.selector));

/** the layers sheet's width, held to its limits and to leaving half the map */
export function clampLayersW(w: number, pageW: number): number {
  return Math.round(Math.max(LAYERS_MIN_W, Math.min(LAYERS_MAX_W, pageW / 2, w)));
}

export function applyLayersWidth(root: HTMLElement): void {
  const w = getPanelPrefs("layers-panel").size?.w;
  if (w) root.style.setProperty(LAYERS_W_VAR, `${clampLayersW(w, root.clientWidth || window.innerWidth)}px`);
  else root.style.removeProperty(LAYERS_W_VAR);
}

export function attachPanelFrames(root: HTMLElement): () => void {
  let drag: {
    el: HTMLElement; f: PanelFrame; edge: string; id: number; x: number; y: number;
    r: PanelRect; cw: number; ch: number; scale: number; maxH: number; mh: string; moved: boolean;
  } | null = null;
  let shown = "", held: HTMLElement | null = null;
  const cursor = (e: string, el: HTMLElement | null = null) => {
    if (e === shown && el === held) return;
    shown = e;
    if (e) root.setAttribute("data-vt-edge", e); else root.removeAttribute("data-vt-edge");
    // A scroll bar that takes the press sends no pointermove, so while an edge is
    // under the mouse the panel's bars stand aside (mapClear.css, PANEL EDGES).
    if (el !== held) held?.removeAttribute("data-vt-held");
    held = el;
    if (el) el.setAttribute("data-vt-held", el.offsetWidth - el.clientWidth > OWN_BAR_PX ? "bar" : "");
  };
  const off = () => window.innerWidth < PANEL_DRAG_MIN_W;
  const hit = (e: PointerEvent): { el: HTMLElement; f: PanelFrame; edge: string; at: DOMRect } | null => {
    const el = (e.target as Element | null)?.closest?.<HTMLElement>(ANY);
    const f = el && root.contains(el) ? frameOf(el) : undefined;
    if (!el || !f || getPanelPrefs(f.id).locked) return null;
    const mouse = e.pointerType === "mouse";
    // a finger on a control near the edge means the control
    if (!mouse && (e.target as Element).closest("button, a, input, select, textarea, [role='switch']")) return null;
    const at = el.getBoundingClientRect();
    const edge = edgeAt(e.clientX, e.clientY, at, mouse ? EDGE_PX : EDGE_PX_TOUCH, f.edges);
    return edge ? { el, f, edge, at } : null;
  };
  // Looked up before the panel arbiter hears of the press: it gives a panel it had shortened its full height back,
  // and the edge under the pointer would no longer be there.
  let pressed: ReturnType<typeof hit> = null;
  const onPress = (e: PointerEvent) => { pressed = e.button === 0 && !off() ? hit(e) : null; };

  const onDown = (e: PointerEvent) => {
    const h = pressed;
    pressed = null;
    if (!h) return;
    const page = (h.el.offsetParent as HTMLElement | null) ?? root;
    const b = page.getBoundingClientRect(), r = h.at;
    // how tall its content is: the edge stops there
    const mh = h.el.style.maxHeight;
    h.el.style.maxHeight = "none";
    const maxH = h.f.id === "layers-panel" ? Infinity : h.el.getBoundingClientRect().height;
    const scale = h.el.offsetWidth ? h.el.getBoundingClientRect().width / h.el.offsetWidth : 1;
    h.el.style.maxHeight = `${r.height / scale}px`; // as tall as it stood while it is held
    drag = {
      ...h, id: e.pointerId, x: e.clientX, y: e.clientY, cw: b.width, ch: b.height, maxH, mh, moved: false, scale,
      r: { left: r.left - b.left, top: r.top - b.top, width: r.width, height: r.height },
    };
    setPanelDragging(true);
    try { root.setPointerCapture(e.pointerId); } catch (err: unknown) { void err; } // a pointer already gone
    e.preventDefault();
    e.stopPropagation();
  };

  const onMove = (e: PointerEvent) => {
    if (!drag) {
      if (e.pointerType === "mouse" && !e.buttons && !off()) { const h = hit(e); cursor(h?.edge ?? "", h?.el); }
      return;
    }
    if (e.pointerId !== drag.id) return;
    e.stopPropagation();
    const { el, f, edge, r, cw, ch, maxH, scale } = drag;
    drag.moved = true;
    if (f.id === "layers-panel") {
      root.style.setProperty(LAYERS_W_VAR, `${clampLayersW(r.width - (e.clientX - drag.x), root.clientWidth)}px`);
      return;
    }
    const n = resizeRect(r, edge, e.clientX - drag.x, e.clientY - drag.y, cw, ch, maxH);
    const st = el.style;
    st.left = `${n.left}px`; st.top = `${n.top}px`; st.right = "auto"; st.bottom = "auto";
    if (el.style.transform) st.transformOrigin = "top left";
    st.width = `${n.width / scale}px`;
    if (/[ns]/.test(edge)) st.maxHeight = `${n.height / scale}px`;
  };

  const onUp = (e: PointerEvent) => {
    if (!drag || e.pointerId !== drag.id) return;
    const { el, f, edge, moved, cw, ch, mh } = drag;
    drag = null;
    if (!moved || !/[ns]/.test(edge)) el.style.maxHeight = mh;
    setPanelDragging(false);
    cursor("");
    e.stopPropagation();
    if (!moved) return;
    if (f.id === "layers-panel") {
      savePanelPrefs(f.id, { size: { w: Math.round(el.offsetWidth) } });
      return;
    }
    const b = ((el.offsetParent as HTMLElement | null) ?? root).getBoundingClientRect(), q = el.getBoundingClientRect();
    // an edge the panel is pinned to stays pinned; one dragged away from it lets go
    const now = dockFor({ left: q.left - b.left, top: q.top - b.top, width: q.width, height: q.height }, cw, ch);
    savePanelSpot(el, f.id, now, clampSize({
      ...(/[ew]/.test(edge) ? { w: el.offsetWidth } : {}), ...(/[ns]/.test(edge) ? { h: el.offsetHeight } : {}),
    }, cw, ch));
  };

  applyLayersWidth(root);
  const onResize = () => applyLayersWidth(root);
  const cap = { capture: true } as const;
  window.addEventListener("pointerdown", onPress, cap);
  root.addEventListener("pointerdown", onDown, cap);
  root.addEventListener("pointermove", onMove, cap);
  root.addEventListener("pointerup", onUp, cap);
  root.addEventListener("pointercancel", onUp, cap);
  window.addEventListener("resize", onResize);
  return () => {
    window.removeEventListener("pointerdown", onPress, cap);
    root.removeEventListener("pointerdown", onDown, cap);
    root.removeEventListener("pointermove", onMove, cap);
    root.removeEventListener("pointerup", onUp, cap);
    root.removeEventListener("pointercancel", onUp, cap);
    window.removeEventListener("resize", onResize);
    if (drag) setPanelDragging(false);
    cursor("");
  };
}
