// PANEL LAYOUT — movable / minimizable / lockable floating panels with
// automatically remembered placement (human directive 2026-07-20: "you
// need to be able to move them, minimize them, all controls, and it to
// remember where you put them automatically … and the ability to lock
// them in place so you dont accidently move them").
//
// One localStorage record holds every panel's preferences:
//   { [panelId]: { pos?: {left, top}, min?: boolean, locked?: boolean, scale?: number } }
//
// SCALE (human directive 2026-07-20: "the ability to scale them up or
// down to fit your screen" — popups AND the zoom/pan/tilt cluster):
// a per-panel CSS transform scale, stepped by ± buttons, persisted like
// position. Transform (not font-size) so every child — buttons, SVG,
// sliders — scales together and layout inside the panel never reflows.
//
// Coordinates are CONTAINER-relative (the panel's offsetParent — the map
// page root), not viewport-relative: the topbar and side rail offset the
// container, and container coords survive chrome changes. On restore the
// saved position is clamped so a panel saved on a big window can never
// end up unreachable on a small one (the grip always stays on screen).
//
// Phones (<768px) are exempt: cards are bottom sheets there (DESIGN.md),
// custom placement would fight the sheet layout — handlers no-op and the
// grips/locks hide via CSS.
//
// Pure core (parse/clamp/merge) is unit-tested with `npx tsx --test`;
// the storage + DOM wrappers are thin and no-throw.

// PROPORTIONAL RE-PLACEMENT (human 2026-07-22: "if my screen changes it
// should scale to that size so … its in the same spot but scale to that
// screen"): a saved position optionally records the container size it was
// captured at (cw/ch). On restore to a DIFFERENT-sized container the
// top-left is scaled by the size ratio, so the panel keeps its RELATIVE
// spot on a bigger monitor instead of hugging the corner. Records without
// cw/ch (pre-2026-07-22) restore at absolute px — fully backward-compatible.
export interface PanelPos { left: number; top: number; cw?: number; ch?: number }
/** PINNED TO AN EDGE (owner 2026-12-27: "can be resized and pin to the edges"):
 *  a panel let go near an edge of the map holds on to that edge (or to two, in
 *  a corner) by its stylesheet side, so it stays there when the window, the
 *  layers sheet or the panel itself changes size. An axis with no edge keeps
 *  its place from `pos`. */
export interface PanelDock { x?: "left" | "right"; y?: "top" | "bottom" }
/** the size a person gave the panel, in its own unscaled px. The height is the
 *  most the panel may take: a box with less in it is no taller than its content. */
export interface PanelSize { w?: number; h?: number }
export interface PanelPrefs { pos?: PanelPos; min?: boolean; locked?: boolean; scale?: number; dock?: PanelDock; size?: PanelSize }
export type PanelLayout = Record<string, PanelPrefs>;

export const PANEL_LAYOUT_KEY = "vt-panel-layout-v1";
/** below this viewport width custom placement is off (bottom-sheet land). */
export const PANEL_DRAG_MIN_W = 768;
/** the panel's top-left must stay at least this far inside the container
 *  (grip reachable), matching the pre-existing card drag rule. */
export const PANEL_KEEP_X = 80;
export const PANEL_KEEP_Y = 60;
/** scale bounds — below 0.7 controls fall under tap-target size; above
 *  1.6 a single card can swallow a 1440px map. One step per click. */
export const PANEL_SCALE_MIN = 0.7;
export const PANEL_SCALE_MAX = 1.6;
export const PANEL_SCALE_STEP = 0.1;
/** let go with a side this close to the map's edge and the panel pins to it */
export const PANEL_DOCK_SNAP = 28;
/** the space a pinned panel keeps from its edge */
export const PANEL_DOCK_INSET = 8;
/** no panel is made smaller than this by hand */
export const PANEL_MIN_W = 220;
export const PANEL_MIN_H = 120;

export interface PanelRect { left: number; top: number; width: number; height: number }

/** The edges a panel at `r` (container px) would pin to, or null. Two opposite
 *  edges in reach (a panel as wide as the map): the nearer one. Pure. */
export function dockFor(r: PanelRect, cw: number, ch: number): PanelDock | null {
  const near = (a: number, b: number): -1 | 0 | 1 => (Math.min(a, b) > PANEL_DOCK_SNAP ? 0 : a <= b ? -1 : 1);
  const x = near(r.left, cw - r.left - r.width), y = near(r.top, ch - r.top - r.height);
  if (!x && !y) return null;
  return { ...(x ? { x: x < 0 ? "left" as const : "right" as const } : {}), ...(y ? { y: y < 0 ? "top" as const : "bottom" as const } : {}) };
}

/** A saved or dragged size, held to what the map can show and to the smallest
 *  a panel may be. Pure. */
export function clampSize(size: PanelSize, cw: number, ch: number): PanelSize {
  const fit = (v: number, min: number, room: number) => Math.round(Math.max(Math.min(min, room), Math.min(room, v)));
  const out: PanelSize = {};
  if (size.w != null) out.w = fit(size.w, PANEL_MIN_W, cw - 2 * PANEL_DOCK_INSET);
  if (size.h != null) out.h = fit(size.h, PANEL_MIN_H, ch - 2 * PANEL_DOCK_INSET);
  return out;
}

/** The new rectangle of a panel whose edges `edge` ("e", "nw", …) are dragged
 *  by (dx, dy). The opposite edge stays where it is; the result stays inside
 *  the map and between the smallest size and `maxH` (its content's height). Pure. */
export function resizeRect(r: PanelRect, edge: string, dx: number, dy: number, cw: number, ch: number, maxH = Infinity): PanelRect {
  let { left, top, width, height } = r;
  const right = left + width, bottom = top + height;
  const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, Math.min(lo, hi)), hi);
  if (edge.includes("e")) width = clamp(width + dx, PANEL_MIN_W, Math.max(r.width, cw - left));
  if (edge.includes("w")) { width = clamp(width - dx, PANEL_MIN_W, Math.max(r.width, right)); left = right - width; }
  const roof = Math.max(maxH, Math.min(PANEL_MIN_H, r.height));
  if (edge.includes("s")) height = clamp(height + dy, PANEL_MIN_H, Math.min(roof, Math.max(r.height, ch - top)));
  if (edge.includes("n")) { height = clamp(height - dy, PANEL_MIN_H, Math.min(roof, Math.max(r.height, bottom))); top = bottom - height; }
  return { left, top, width, height };
}

/** which edges of a box the point is on, within `px` of them ("" = none) */
export function edgeAt(x: number, y: number, b: PanelRect, px: number, allowed = "nesw"): string {
  const has = (e: string) => allowed.includes(e);
  // a corner is a little longer than the edge is deep, so it can be found
  const c = px * 2.5, r = b.left + b.width, t = b.top + b.height;
  const onN = has("n") && y - b.top <= px, onS = has("s") && t - y <= px;
  const onW = has("w") && x - b.left <= px, onE = has("e") && r - x <= px;
  const v = onN || ((onW || onE) && has("n") && y - b.top <= c) ? "n" : onS || ((onW || onE) && has("s") && t - y <= c) ? "s" : "";
  const h = onW || ((onN || onS) && has("w") && x - b.left <= c) ? "w" : onE || ((onN || onS) && has("e") && r - x <= c) ? "e" : "";
  return v + h;
}

/** Snap a stored/requested scale into the legal range; anything
 *  non-finite (or ≤0) means "no preference" → 1. Pure. */
export function clampScale(s: unknown): number {
  if (typeof s !== "number" || !Number.isFinite(s) || s <= 0) return 1;
  return Math.min(PANEL_SCALE_MAX, Math.max(PANEL_SCALE_MIN, s));
}

/** Tolerant parse — bad JSON, wrong shapes, or non-finite numbers degrade
 *  to "no preference", never a throw (a corrupt record must not brick the
 *  page). Pure. */
export function parseLayout(raw: string | null | undefined): PanelLayout {
  if (!raw) return {};
  try {
    const obj = JSON.parse(raw);
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) return {};
    const out: PanelLayout = {};
    for (const [id, v] of Object.entries(obj as Record<string, unknown>)) {
      if (!v || typeof v !== "object") continue;
      const p = v as Record<string, unknown>;
      const prefs: PanelPrefs = {};
      const pos = p.pos as Record<string, unknown> | undefined;
      if (pos && typeof pos === "object" &&
          Number.isFinite(pos.left) && Number.isFinite(pos.top)) {
        prefs.pos = { left: pos.left as number, top: pos.top as number };
        if (Number.isFinite(pos.cw) && (pos.cw as number) > 0) prefs.pos.cw = pos.cw as number;
        if (Number.isFinite(pos.ch) && (pos.ch as number) > 0) prefs.pos.ch = pos.ch as number;
      }
      if (typeof p.min === "boolean") prefs.min = p.min;
      if (typeof p.locked === "boolean") prefs.locked = p.locked;
      if (typeof p.scale === "number" && Number.isFinite(p.scale) && p.scale > 0) {
        prefs.scale = clampScale(p.scale);
      }
      const dock = p.dock as Record<string, unknown> | undefined;
      if (dock && typeof dock === "object") {
        const d: PanelDock = {};
        if (dock.x === "left" || dock.x === "right") d.x = dock.x;
        if (dock.y === "top" || dock.y === "bottom") d.y = dock.y;
        if (d.x || d.y) prefs.dock = d;
      }
      const size = p.size as Record<string, unknown> | undefined;
      if (size && typeof size === "object") {
        const z: PanelSize = {};
        if (Number.isFinite(size.w) && (size.w as number) > 0) z.w = size.w as number;
        if (Number.isFinite(size.h) && (size.h as number) > 0) z.h = size.h as number;
        if (z.w || z.h) prefs.size = z;
      }
      out[id] = prefs;
    }
    return out;
  } catch {
    return {};
  }
}

/** Clamp a container-relative position so the panel's grip corner stays
 *  reachable inside a container of the given size. Pure. */
export function clampPos(pos: PanelPos, cw: number, ch: number, ew?: number, eh?: number): PanelPos {
  // DETAILS-stranding fix (recon-proven 2026-08-11): restores pass the
  // panel's RENDERED size so the WHOLE panel stays on-screen — the old
  // grip-corner-only clamp let a remembered bottom-left spot mount the
  // 352px x <=60vh card almost fully clipped, leaving just its DETAILS row
  // floating over the scale bar. Drags (no ew/eh) keep grip-corner freedom
  // so a panel can still be pushed mostly out of the way on purpose; the
  // restore snap-back is what ends the stranded state.
  const keepX = ew && ew > 0 ? ew : PANEL_KEEP_X;
  const keepY = eh && eh > 0 ? eh : PANEL_KEEP_Y;
  return {
    left: Math.max(0, Math.min(Math.max(0, cw - keepX), pos.left)),
    top: Math.max(0, Math.min(Math.max(0, ch - keepY), pos.top)),
  };
}

/** Merge a preference patch into a layout (every field updates
 *  independently; explicit `undefined` in the patch deletes the field —
 *  how double-click-reset forgets a position). Pure. */
export function mergePrefs(layout: PanelLayout, id: string, patch: Partial<PanelPrefs>): PanelLayout {
  const cur = { ...(layout[id] ?? {}) };
  for (const k of ["pos", "min", "locked", "scale", "dock", "size"] as const) {
    if (k in patch) {
      const v = patch[k];
      if (v === undefined) delete cur[k];
      else (cur as Record<string, unknown>)[k] = v;
    }
  }
  return { ...layout, [id]: cur };
}

// ── storage wrappers (no-throw; privacy modes without storage degrade to
//    session-only behavior) ────────────────────────────────────────────────
export function loadLayout(): PanelLayout {
  try {
    return parseLayout(window.localStorage.getItem(PANEL_LAYOUT_KEY));
  } catch {
    return {};
  }
}

export function getPanelPrefs(id: string): PanelPrefs {
  return loadLayout()[id] ?? {};
}

/** The /data layers panel at first paint (target layout, 2026-12-11: "Layers
 *  button, top right: opens the layers sheet … Closed by default."). Closed at
 *  every width for a visitor with no saved choice; a saved choice wins both
 *  ways (`min: false` = the person left it open, `min: true` = closed). Before
 *  2026-12-11 a desktop visitor with nothing saved got it open, and under
 *  768 px it was closed whatever was saved. */
export function layersPanelInitiallyOpen(prefs: PanelPrefs): boolean {
  return prefs.min === false;
}

export function savePanelPrefs(id: string, patch: Partial<PanelPrefs>): void {
  try {
    const next = mergePrefs(loadLayout(), id, patch);
    window.localStorage.setItem(PANEL_LAYOUT_KEY, JSON.stringify(next));
  } catch { /* storage unavailable — live with defaults */ }
}

// ── DOM wrappers ────────────────────────────────────────────────────────────
const containerOf = (el: HTMLElement): HTMLElement =>
  (el.offsetParent as HTMLElement | null) ?? document.body;

/** Un-anchoring a panel that gets its width from BOTH edges (left+right
 *  CSS, e.g. the flight profile bar) would collapse it — freeze the
 *  current rendered width before switching to left/top placement. */
const freezeWidth = (el: HTMLElement) => {
  if (!el.style.width) el.style.width = `${el.getBoundingClientRect().width}px`;
};

/** Apply a panel's saved place, pinned edges and size (held to the CURRENT
 *  container). Returns false when nothing is saved (the stylesheet applies). */
export function applyPanelPos(el: HTMLElement | null, id: string): boolean {
  if (!el) return false;
  if (typeof window !== "undefined" && window.innerWidth < PANEL_DRAG_MIN_W) return false;
  const prefs = getPanelPrefs(id);
  const { dock, size } = prefs;
  if (!prefs.pos && !dock && !size) return false;
  const box = containerOf(el).getBoundingClientRect();
  // the size first: where the panel may stand depends on it
  if (size) {
    const z = clampSize(size, box.width, box.height);
    if (z.w) el.style.width = `${z.w}px`;
    // never taller than the map leaves, nor than the room the page gives a card over the altitude panel
    if (z.h) el.style.maxHeight = `min(${z.h}px, calc(100% - ${2 * PANEL_DOCK_INSET}px), var(--vt-card-room, 100vh))`;
  }
  if (dock) el.setAttribute("data-vt-dock", `${dock.y ?? ""} ${dock.x ?? ""}`.trim());
  else el.removeAttribute("data-vt-dock");
  if (!prefs.pos) return true;
  // proportional re-placement when the container size changed since save
  // (bigger monitor → same relative spot); absolute px for legacy records
  let src = prefs.pos;
  if (src.cw && src.ch && box.width > 0 && box.height > 0 &&
      (Math.abs(box.width - src.cw) > 1 || Math.abs(box.height - src.ch) > 1)) {
    src = { left: src.left * (box.width / src.cw), top: src.top * (box.height / src.ch) };
  }
  const p = clampPos(src, box.width, box.height, el.offsetWidth || undefined, el.offsetHeight || undefined);
  freezeWidth(el);
  const inset = `${PANEL_DOCK_INSET}px`;
  el.style.left = dock?.x === "right" ? "auto" : dock?.x === "left" ? inset : `${p.left}px`;
  el.style.right = dock?.x === "right" ? inset : "auto";
  el.style.top = dock?.y === "bottom" ? "auto" : dock?.y === "top" ? inset : `${p.top}px`;
  el.style.bottom = dock?.y === "bottom" ? inset : "auto";
  return true;
}

/** Back to the stylesheet's default anchor (reset / no saved position). */
export function clearPanelPos(el: HTMLElement | null): void {
  if (!el) return;
  el.style.left = "";
  el.style.top = "";
  el.style.right = "";
  el.style.bottom = "";
  el.style.width = "";
  el.style.maxHeight = "";
  el.removeAttribute("data-vt-dock");
}

/** Save where a panel stands now (and the edges it pins to), and put it there. */
export function savePanelSpot(el: HTMLElement, id: string, dock: PanelDock | null, size?: PanelSize): void {
  const box = containerOf(el).getBoundingClientRect();
  const r = el.getBoundingClientRect();
  savePanelPrefs(id, {
    // record the container size at capture so a later restore on a
    // different-sized screen re-places proportionally (round 16→17 UI)
    pos: { left: r.left - box.left, top: r.top - box.top, cw: box.width, ch: box.height },
    dock: dock ?? undefined,
    ...(size ? { size: { ...getPanelPrefs(id).size, ...size } } : {}),
  });
  applyPanelPos(el, id);
}

/** The strip that lights up along the edge a panel is about to pin to. */
export function showDockGuide(container: HTMLElement, dock: PanelDock | null): void {
  let g = container.querySelector<HTMLElement>(":scope > .vt-dock-guide");
  if (!dock) { g?.remove(); return; }
  if (!g) { g = document.createElement("div"); g.className = "vt-dock-guide"; g.setAttribute("aria-hidden", "true"); container.appendChild(g); }
  const v = `${dock.y ?? ""} ${dock.x ?? ""}`.trim();
  if (g.getAttribute("data-edge") !== v) g.setAttribute("data-edge", v);
}

/** Pin a panel to one side from the keyboard; the other axis keeps its edge. */
export function dockPanel(el: HTMLElement, id: string, side: "left" | "right" | "top" | "bottom"): void {
  const cur = getPanelPrefs(id).dock ?? {};
  savePanelSpot(el, id, side === "left" || side === "right" ? { ...cur, x: side } : { ...cur, y: side });
}

/** Grow or shrink a panel from the keyboard by one step on each axis. */
export function nudgePanelSize(el: HTMLElement, id: string, dw: number, dh: number): void {
  const box = containerOf(el).getBoundingClientRect();
  savePanelSpot(el, id, getPanelPrefs(id).dock ?? null, clampSize({
    ...(dw ? { w: el.offsetWidth + dw } : {}), ...(dh ? { h: el.offsetHeight + dh } : {}),
  }, box.width, box.height));
}

/** Back to the size and the spot the stylesheet gives it. */
export function resetPanelSpot(el: HTMLElement | null, id: string): void {
  savePanelPrefs(id, { pos: undefined, dock: undefined, size: undefined });
  clearPanelPos(el);
}

/** Apply a panel's saved scale as a CSS transform. `defaultOrigin` is the
 *  panel's CSS anchor corner ("top right", "bottom left", …) so growth
 *  pushes INTO the map, never off-screen; once the panel has a custom
 *  left/top position that placed corner becomes the origin instead.
 *  Phones are exempt (same rule as placement). No-throw. */
export function applyPanelScale(el: HTMLElement | null, id: string, defaultOrigin = "top left"): void {
  if (!el) return;
  try {
    if (typeof window !== "undefined" && window.innerWidth < PANEL_DRAG_MIN_W) return;
    const s = clampScale(getPanelPrefs(id).scale);
    el.style.transformOrigin = el.style.left ? "top left" : defaultOrigin;
    el.style.transform = s === 1 ? "" : `scale(${s})`;
  } catch { /* styles best-effort */ }
}

/** Step a panel's scale one notch and persist it; returns the new value
 *  (the caller re-applies + re-renders). dir > 0 grows, dir < 0 shrinks. */
export function stepPanelScale(id: string, dir: number): number {
  const cur = clampScale(getPanelPrefs(id).scale);
  // snap to the step grid so repeated ± clicks land on clean values
  const next = clampScale(Math.round((cur + Math.sign(dir) * PANEL_SCALE_STEP) * 10) / 10);
  savePanelPrefs(id, { scale: next === 1 ? undefined : next });
  return next;
}

/** structural pointer-event shape — works for React synthetic and native */
interface PtrEv {
  clientX: number;
  clientY: number;
  pointerId: number;
  target: EventTarget | null;
  preventDefault(): void;
}

export interface PanelDragProps {
  onPointerDown(e: PtrEv): void;
  onPointerMove(e: PtrEv): void;
  onPointerUp(e: PtrEv): void;
  onPointerCancel(e: PtrEv): void;
  onDoubleClick(e: { target: EventTarget | null }): void;
}

/**
 * Drag-to-move handlers for a panel grip. Create ONCE per mounted panel
 * (useMemo/useRef) — the closure carries the drag state. Presses on
 * buttons inside the grip pass through untouched; a locked panel ignores
 * drags entirely; double-click on the grip forgets the saved position
 * (back to the default spot). Positions save on release, automatically.
 */
/** Nested-scroll wheel arbitration (floating legend, 2026-08-13 — "i cant
 *  see space it wont let me zoom out"): a floating overlay with an
 *  overflow-y body must consume the wheel ONLY while it can actually
 *  scroll further in that direction; at its ends — or with nothing to
 *  scroll — the event belongs to the map underneath (the caller forwards
 *  it to the canvas). The standard nested-scroll convention, pure and
 *  testable. */
export function nestedScrollConsumes(
  scrollTop: number, clientHeight: number, scrollHeight: number, deltaY: number,
): boolean {
  const canScroll = scrollHeight > clientHeight + 1;
  if (!canScroll || deltaY === 0) return false;
  if (deltaY > 0) return scrollTop + clientHeight < scrollHeight - 1;
  return scrollTop > 0;
}

/** a panel is being dragged by hand right now (the panel arbiter waits) */
let draggingNow = false;
export function isPanelDragging(): boolean { return draggingNow; }
/** lib/panelFrames.ts: a hand has a panel by its edge */
export function setPanelDragging(on: boolean): void { draggingNow = on; }

export function panelDragProps(
  id: string,
  getEl: () => HTMLElement | null,
  isLocked: () => boolean,
  opts?: { onMoved?: () => void; defaultOrigin?: string },
): PanelDragProps {
  let drag: { dx: number; dy: number; moved: boolean } | null = null;
  const dockUnder = (el: HTMLElement): PanelDock | null => {
    const b = containerOf(el).getBoundingClientRect(), r = el.getBoundingClientRect();
    return dockFor({ left: r.left - b.left, top: r.top - b.top, width: r.width, height: r.height }, b.width, b.height);
  };
  const release = () => {
    const el = getEl();
    el?.removeAttribute("data-vt-held");
    if (drag?.moved && el) {
      showDockGuide(containerOf(el), null);
      savePanelSpot(el, id, dockUnder(el));
      opts?.onMoved?.();
    }
    drag = null;
    draggingNow = false;
  };
  return {
    onPointerDown(e) {
      if (typeof window !== "undefined" && window.innerWidth < PANEL_DRAG_MIN_W) return;
      if (isLocked()) return;
      if ((e.target as Element | null)?.closest?.("button")) return; // buttons stay buttons
      const el = getEl();
      if (!el) return;
      const r = el.getBoundingClientRect();
      drag = { dx: e.clientX - r.left, dy: e.clientY - r.top, moved: false };
      draggingNow = true;
      (e.target as Element | null)?.setPointerCapture?.(e.pointerId);
      e.preventDefault();
    },
    onPointerMove(e) {
      const el = getEl();
      if (!el || !drag) return;
      if (!drag.moved) {
        freezeWidth(el); // before the anchors change
        // scale origin follows the placement corner: left/top placement
        // is about to pin the top-left, so a scaled panel must grow from
        // there or the visual box drifts away from the pointer.
        if (el.style.transform) el.style.transformOrigin = "top left";
      }
      const box = containerOf(el).getBoundingClientRect();
      const p = clampPos(
        { left: e.clientX - drag.dx - box.left, top: e.clientY - drag.dy - box.top },
        box.width, box.height, el.offsetWidth || undefined, el.offsetHeight || undefined, // never off the page
      );
      drag.moved = true;
      el.style.left = `${p.left}px`;
      el.style.top = `${p.top}px`;
      el.style.right = "auto";
      el.style.bottom = "auto";
      el.removeAttribute("data-vt-dock");
      el.setAttribute("data-vt-held", ""); // over the others while the hand has it
      showDockGuide(containerOf(el), dockUnder(el));
    },
    onPointerUp: release,
    onPointerCancel: release,
    onDoubleClick(e) {
      if ((e.target as Element | null)?.closest?.("button")) return;
      const el = getEl();
      resetPanelSpot(el, id); // place, edges and size
      // back on the stylesheet anchor — scale grows from that corner again
      if (el && opts?.defaultOrigin) el.style.transformOrigin = opts.defaultOrigin;
    },
  };
}

/** A legend note is "cut" when its text is taller than the box the stylesheet
 *  gives it (phones clamp notes to two lines). One pixel of slack: sub-pixel
 *  line heights round differently for scrollHeight and clientHeight. Pure. */
export function legendNoteIsCut(scrollHeight: number, clientHeight: number): boolean {
  return Number.isFinite(scrollHeight) && Number.isFinite(clientHeight) && clientHeight > 0 && scrollHeight > clientHeight + 1;
}
