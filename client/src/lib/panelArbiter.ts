// PANEL ARBITER — floating panels on /data never cover each other and never
// leave the window (Standing UI Law, CLAUDE.md Rendering & Motion Law
// checklist: "no popup covers another element; draggable; never off-page;
// screen-size aware"). 2026-12-08, seen in the harness at 1440: the floating
// Legend lay over the open Time Machine panel and over an open detail card;
// at 768 the compass and pan pad floated over an open card.
//
// More, measured on main by the PANELS APART harness battery: the flight's
// altitude profile (a bottom dock) under the card, the Time Machine, the nav
// cluster and the Legend at 1440 and 768; on phones the card sheet's last
// 51 px under the profile bar and the Legend chip on the folded card's pill.
//
// HOW: panels are ranked (DATA_PANELS). A higher-ranked panel is never
// touched for a lower one; each lower panel that intersects one above it (or
// leaves the window), for as long as the collision lasts, is first made
// shorter in place when it scrolls inside (shrinkToClear, pure), else moved
// to the NEAREST spot that touches nothing above it (placeClear, pure). Its
// home is what it had before
// — the user's own dragged position (panelLayout prefs) or the stylesheet
// anchor — and every pass starts from home, so the panel goes back the moment
// the obstacle closes. The displacement is never saved: the user's own
// position stays the user's. A panel with nowhere to go and `hide` set (the
// Legend) steps aside (data-vt-crowded, CSS hides it) instead of covering.
// A box the user opened (a card, the analyst, the Time Machine) that finds no
// room at all folds to its bar instead of covering; pressing the bar gives it
// the room and another one folds (2026-12-27).
// Below the drag width (phones) the sheets are pinned and only the Legend
// gives way, as it already did for the layers panel.
//
// WHEN: only when a PANEL appears, goes, moves or changes size (watchPanels:
// observers on the panels themselves, never a per-frame read of the page —
// lead's review 2026-12-08: the map changes every frame while the camera
// moves, and a forced layout per frame is what makes it slow), and on
// window resize; at most once per animation frame, with the observers
// disconnected while it writes; never during a panel drag (the hand wins
// until release). No map events (Law I).

import { PANEL_DRAG_MIN_W, isPanelDragging } from "./panelLayout.ts";

export interface Box { left: number; top: number; width: number; height: number }

/** the space kept between two panels, px */
export const PANEL_GAP = 4;

export function boxesIntersect(a: Box, b: Box, gap = 0): boolean {
  return a.left < b.left + b.width + gap && b.left < a.left + a.width + gap &&
    a.top < b.top + b.height + gap && b.top < a.top + a.height + gap;
}

export function boxInside(a: Box, bounds: Box): boolean {
  return a.left >= bounds.left - 0.5 && a.top >= bounds.top - 0.5 &&
    a.left + a.width <= bounds.left + bounds.width + 0.5 && a.top + a.height <= bounds.top + bounds.height + 0.5;
}

/**
 * The nearest top-left for `r` (same size) inside `bounds` that keeps `gap`
 * from every obstacle, or null when there is none. Candidates: where it is,
 * the bounds' edges, and flush against each obstacle's sides — the nearest
 * clear spot is always one of them. Pure.
 */
export function placeClear(r: Box, obstacles: readonly Box[], bounds: Box, gap = PANEL_GAP): { left: number; top: number } | null {
  if (r.width > bounds.width || r.height > bounds.height) return null;
  const minX = bounds.left, maxX = bounds.left + bounds.width - r.width;
  const minY = bounds.top, maxY = bounds.top + bounds.height - r.height;
  const clampX = (x: number) => Math.min(maxX, Math.max(minX, x));
  const clampY = (y: number) => Math.min(maxY, Math.max(minY, y));
  const xs = new Set<number>([clampX(r.left), minX, maxX]);
  const ys = new Set<number>([clampY(r.top), minY, maxY]);
  for (const o of obstacles) {
    xs.add(o.left - r.width - gap); xs.add(o.left + o.width + gap);
    ys.add(o.top - r.height - gap); ys.add(o.top + o.height + gap);
  }
  let best: { left: number; top: number } | null = null;
  let bestD = Infinity;
  for (const x of xs) {
    if (x < minX - 0.5 || x > maxX + 0.5) continue;
    for (const y of ys) {
      if (y < minY - 0.5 || y > maxY + 0.5) continue;
      const c = { left: x, top: y, width: r.width, height: r.height };
      if (obstacles.some((o) => boxesIntersect(c, o))) continue;
      const d = (x - r.left) ** 2 + (y - r.top) ** 2;
      if (d < bestD) { bestD = d; best = { left: x, top: y }; }
    }
  }
  return best;
}

export interface ArbitratedPanel {
  /** a CSS selector under the map page (the first match is the panel) */
  selector: string;
  /** may be moved out of the way (else it keeps its place) */
  move?: boolean;
  /** may be made shorter (it scrolls inside) so it ends above what is under it */
  shrink?: boolean;
  /** where even that finds no room, may be made narrower too, down to this */
  narrowTo?: number;
  /** with nowhere to go, step aside (hidden) instead of covering */
  hide?: boolean;
  /** moved by its place alone: its width keeps following its own text (the
   *  status line's scale changes length with every zoom) */
  fit?: boolean;
  /** children whose union is the panel's visible box (a transparent
   *  full-height wrapper such as the nav cluster) */
  partsSelector?: string;
  /** every match together is one fixed obstacle (a row of buttons);
   *  never moved, and with `hide` all step aside under a sheet */
  group?: boolean;
  /** moved / shrunk / hidden on phones too (else pinned below the drag width,
   *  where panels are bottom sheets) */
  phone?: boolean;
  /** this entry counts only at drag width and up ("wide") or only below it
   *  ("phone"): a panel that is a box on one and a sheet on the other */
  only?: "wide" | "phone";
  /** a box the user opened: with no room at all it folds to its bar, never
   *  covers and never disappears; opening it, or pressing the bar, gives it
   *  the room and another box of this kind folds instead */
  float?: boolean;
}

/** a shrunk panel keeps at least this much height (else it moves or stays) */
export const SHRINK_MIN_PX = 160;

/**
 * Highest rank first. An open search sheet is what the user just pressed; the
 * flight's altitude profile is a dock along the
 * bottom; the open card is what the user is reading (it only ever gets
 * shorter); the layers button, the phone compass, the closed search field and the
 * scale/date status bar stay where they are, and are not drawn while a card
 * sheet lies over them (the status bar first looks for a clear spot); the layers panel is the docked control column; the Time Machine gets shorter
 * or moves; the analyst pane and the satellite tools too; a folded card's pill moves; the map controls, then the Legend,
 * move or step aside when there is no room (the map controls are what the
 * page's self-check requires reachable with the layers panel open).
 */
export const DATA_PANELS: ArbitratedPanel[] = [
  { selector: '.vt-map-page[data-vt-search-open="true"] .vt-map-search' },
  { selector: "[data-vt-flight-profile]" },
  // Where cards are boxes (owner 2026-12-27: "pin to the edges"), a card pinned to the right edge or to a top corner
  // stands beside the layers sheet, under the layers button and under the search field: it gives way to those three,
  // which are fixed, and goes back to its edge when they do. On a phone the card is a sheet and they give way to it.
  { selector: ".vt-layer-panel", only: "wide" },
  { selector: ".vt-map-fab", only: "wide" },
  { selector: '.vt-map-page:not([data-vt-search-open="true"]) .vt-map-search', only: "wide" },
  // the fleet's button keeps its place beside the layers button; its list under the search field gets shorter before
  // it moves, and a plane's card stands beside it (components/fleetTool.css). On a phone the list is the sheet.
  { selector: ".vt-fleet-fab", only: "wide" },
  { selector: ".vt-fleet-panel", shrink: true, only: "wide" },
  { selector: ".vt-fleet-panel", only: "phone" },
  // "HISTORICAL" over the map: nothing lies on it, and it makes way only for what is fixed
  { selector: ".vt-time-axis-badge", move: true, only: "wide" },
  // the simulated clock's chip, when it stands under that badge (alone, it is the badge above)
  { selector: ".vt-time-axis-badge ~ .vt-sim-clock-chip", move: true, only: "wide" },
  // the line over the map while a past flight shows, with its way back: it finds a clear spot, and never hides
  { selector: '[data-vt-past-flight="map"]', move: true, only: "wide" },
  { selector: ".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)", shrink: true, move: true, only: "wide", narrowTo: 280, float: true },
  // A phone's card is a FULL-SCREEN PAGE (owner 2026-12-15; .vt-card-full): it fills the map area and the profile
  // dock lies under it by design ("Show on map" folds the page to show the map and the dock). It is never made
  // shorter: before 2026-12-17 the next entry matched it too and cut 55 px off its foot to clear the dock beneath
  // it (dc-1: the detail-card battery, "the card does not fill the map area"). It still counts as a sheet, so the
  // buttons under it are not drawn.
  { selector: ".vt-site-card.vt-card-full:not(.vt-site-card-min)" },
  { selector: ".vt-site-card:not(.vt-site-card-min):not(.vt-card-full)", shrink: true, phone: true, only: "phone" },
  { selector: ".vt-map-fab", hide: true, phone: true, only: "phone" },
  { selector: ".vt-fleet-fab", hide: true, phone: true, only: "phone" },
  { selector: "[data-vt-nav-fab]", hide: true, phone: true, only: "phone" },
  { selector: ".vt-nav-viewfab", hide: true, phone: true, only: "phone" },
  { selector: '.vt-map-page:not([data-vt-search-open="true"]) .vt-map-search', hide: true, phone: true, only: "phone" },
  // a phone's selection bar keeps the bottom edge; the line below finds its clear spot around it
  { selector: ".vt-card-bar", phone: true, only: "phone" },
  // a phone's top line: the past flight's bar keeps its place under the search field, a simulated clock goes under it
  { selector: '[data-vt-past-flight="map"]', only: "phone" },
  { selector: ".vt-time-axis-badge", move: true, phone: true, only: "phone" },
  { selector: ".vt-time-axis-badge ~ .vt-sim-clock-chip", move: true, phone: true, only: "phone" },
  // the year bar: the satellite buttons lay on it, and it lay on the scale line. Both give way to it.
  { selector: ".vt-nuke-timebar", move: true },
  // the scale / zoom / date line: it stood under the timeline and was hidden for as long as a flight was open
  // (production, 2026-12-27). It moves to the nearest clear spot now and only hides when there is none.
  { selector: ".vt-map-statusbar", move: true, fit: true, hide: true, phone: true },
  { selector: ".vt-layer-panel", only: "phone" },
  { selector: "[data-vt-analyst-panel]", shrink: true, move: true, narrowTo: 240, float: true },
  { selector: "[data-vt-timescrub-panel]", shrink: true, move: true, phone: true, narrowTo: 220, float: true },
  // the FAA chart's own card (its edition also stands in the Legend, so it may step aside)
  { selector: "[data-vt-aero-card]", move: true, hide: true, phone: true },
  { selector: "[data-vt-nav-fab]", move: true, hide: true, only: "wide" },
  { selector: ".vt-nav-viewfab", move: true, hide: true, only: "wide" },
  { selector: ".vt-site-card-min:not(.vt-card-bar)", move: true, phone: true },
  { selector: ".vt-sat-tools", move: true },
  { selector: "[data-vt-nav]", move: true, hide: true, partsSelector: ":scope > *" },
  { selector: "[data-vt-legend-float]", move: true, shrink: true, hide: true, phone: true },
  // "See this in Google 3D" lay on the altitude chart: it stands above the dock while one is open
  { selector: ".vt-g3d-open", move: true, hide: true, phone: true },
  { selector: ".vt-device-notice", move: true, hide: true, phone: true },
];

const DISPLACED = "data-vt-displaced";
/** a box with no room, held to its bar (mapClear.css hides the rest) */
export const FOLDED = "data-vt-folded";
/** the height of a folded box: its bar */
export const FOLD_PX = 44;
/** boxes the user gave the room to, the latest highest; and those already seen */
let raises = 0;
const raised = new WeakMap<Element, number>();
const seen = new WeakSet<Element>();
export function raisePanel(el: Element): void { raised.set(el, ++raises); }
const CROWDED = "data-vt-crowded";

function visibleBox(el: HTMLElement, partsSelector?: string): Box | null {
  if (el.getAttribute(CROWDED) === "true") return null;
  const cs = getComputedStyle(el);
  if (cs.display === "none" || cs.visibility === "hidden") return null;
  const boxes: DOMRect[] = [];
  if (partsSelector) {
    el.querySelectorAll<HTMLElement>(partsSelector).forEach((c) => {
      const r = c.getBoundingClientRect();
      if (r.width > 0 && r.height > 0 && getComputedStyle(c).display !== "none") boxes.push(r);
    });
  } else {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) boxes.push(r);
  }
  if (!boxes.length) return null;
  const l = Math.min(...boxes.map((b) => b.left)), t = Math.min(...boxes.map((b) => b.top));
  const rr = Math.max(...boxes.map((b) => b.right)), bb = Math.max(...boxes.map((b) => b.bottom));
  return { left: l, top: t, width: rr - l, height: bb - t };
}

/** the inline properties the arbiter may write (CSS names) */
const STYLE_KEYS = ["left", "top", "right", "bottom", "width", "height", "max-height"] as const;
type Prop = (typeof STYLE_KEYS)[number];
/** per property: what the panel had (value + priority) and what we wrote */
type Saved = Partial<Record<Prop, { v: string; p: string; ours?: string }>>;

function readSaved(el: HTMLElement): Saved | null {
  const raw = el.getAttribute(DISPLACED);
  return raw == null ? null : (JSON.parse(raw) as Saved);
}

/**
 * Back home: each property the arbiter wrote gets its earlier value back —
 * unless something else (the page restoring a saved spot, a drag) has
 * written it since, which then stands.
 */
function restoreHome(el: HTMLElement): void {
  const saved = readSaved(el);
  if (saved) {
    for (const k of STYLE_KEYS) {
      const e = saved[k];
      if (!e || e.ours == null || el.style.getPropertyValue(k) !== e.ours) continue;
      if (e.v) el.style.setProperty(k, e.v, e.p);
      else el.style.removeProperty(k);
    }
    el.removeAttribute(DISPLACED);
  }
  el.removeAttribute(CROWDED);
  el.removeAttribute(FOLDED);
}

/** a hand grabs a moved panel: its place stays where it is now (no longer
 *  forced), everything else the arbiter wrote goes back */
function handOver(el: HTMLElement): void {
  const saved = readSaved(el);
  if (!saved) return;
  for (const k of STYLE_KEYS) {
    const e = saved[k];
    if (!e || e.ours == null || el.style.getPropertyValue(k) !== e.ours) continue;
    if (k === "left" || k === "top" || k === "right" || k === "bottom") el.style.setProperty(k, e.ours, "");
    else if (e.v) el.style.setProperty(k, e.v, e.p);
    else el.style.removeProperty(k);
  }
  el.removeAttribute(DISPLACED);
}

/** write one inline property, ahead of any stylesheet rule (the page's
 *  docking rules carry !important), remembering what was there */
function put(el: HTMLElement, k: Prop, v: string): void {
  const saved = readSaved(el) ?? {};
  if (!saved[k]) saved[k] = { v: el.style.getPropertyValue(k), p: el.style.getPropertyPriority(k) };
  el.style.setProperty(k, v, "important");
  saved[k]!.ours = el.style.getPropertyValue(k);
  el.setAttribute(DISPLACED, JSON.stringify(saved));
}

/** shift a panel by the visual delta: right whatever its anchor, transform
 *  origin or scale. Its width is frozen first (a panel held by both side
 *  edges — the phone Legend — would otherwise collapse); its height only for
 *  a panel held by top and bottom (the full-height nav column): a panel sized
 *  by its content must keep growing with it. */
function shiftBy(el: HTMLElement, dx: number, dy: number, freezeHeight: boolean, fit = false): void {
  const ol = el.offsetLeft, ot = el.offsetTop, ow = el.offsetWidth, oh = el.offsetHeight;
  if (!fit) put(el, "width", `${ow}px`);
  if (freezeHeight) put(el, "height", `${oh}px`);
  put(el, "left", `${ol + dx}px`);
  put(el, "top", `${ot + dy}px`);
  put(el, "right", "auto");
  put(el, "bottom", "auto");
}

/**
 * The height `box` may keep at its top so it ends `gap` above everything
 * placed that it overlaps BELOW it (and inside the bounds), or null when an
 * overlap is not below it (shrinking cannot clear that). Pure.
 */
export function shrinkToClear(box: Box, placed: readonly Box[], bounds: Box, gap = PANEL_GAP, min = SHRINK_MIN_PX): number | null {
  let bottom = Math.min(box.top + box.height, bounds.top + bounds.height);
  for (const o of placed) {
    if (!boxesIntersect(box, o)) continue;
    if (o.top <= box.top + min) return null;
    bottom = Math.min(bottom, o.top - gap);
  }
  const h = bottom - box.top;
  return h >= min ? h : null;
}

/** make the panel end at `box.top + h`, keeping its top (a bottom-anchored
 *  sheet is lifted by what it would still overhang) */
function shrinkTo(el: HTMLElement, box: Box, h: number): Box {
  put(el, "max-height", `${Math.floor(h)}px`);
  const r = el.getBoundingClientRect();
  const over = r.top - box.top;
  if (over > 0.5) {
    // bottom-anchored: it kept its bottom; put its top back where it was
    const ot = el.offsetTop;
    put(el, "top", `${ot - over}px`);
    put(el, "bottom", "auto");
  }
  const f = el.getBoundingClientRect();
  return { left: f.left, top: f.top, width: f.width, height: f.height };
}

/** The boxes the user opened take the room in the order they were raised; every other panel keeps its rank. Pure. */
export function floatOrder<T extends { float?: boolean }>(panels: readonly T[], raisedAt: (i: number) => number): number[] {
  const order = panels.map((_, i) => i);
  const slots = order.filter((i) => panels[i].float);
  const byRaise = [...slots].sort((x, y) => raisedAt(y) - raisedAt(x) || x - y);
  slots.forEach((slot, k) => { order[slot] = byRaise[k]; });
  return order;
}

/** one pass over the page's panels; returns how many were moved, shrunk or hidden */
export function arbitratePanels(root: HTMLElement, panels: readonly ArbitratedPanel[] = DATA_PANELS): number {
  if (isPanelDragging()) return 0;
  // With no room for one of the user's boxes, the others end a bar's height higher and it folds into that room.
  let r = pass(root, panels, 0);
  if (r.opened.length) {
    // the box just opened is the one wanted: it gets the room and an older one folds
    r.opened.forEach(raisePanel);
    r = pass(root, panels, 0);
  }
  for (let bars = 1; r.homeless && bars <= 2; bars++) r = pass(root, panels, bars * (FOLD_PX + PANEL_GAP));
  root.querySelectorAll(panels.filter((p) => p.float).map((p) => p.selector).join(", ") || "none").forEach((el) => seen.add(el));
  return r.acted;
}

function pass(root: HTMLElement, panels: readonly ArbitratedPanel[], reserve: number): { acted: number; homeless: boolean; opened: Element[] } {
  const phone = window.innerWidth < PANEL_DRAG_MIN_W;
  const rootBox = root.getBoundingClientRect();
  // the part of the map page inside the window
  const left = Math.max(0, rootBox.left), top = Math.max(0, rootBox.top);
  const bounds: Box = {
    left, top,
    width: Math.min(window.innerWidth, rootBox.right) - left,
    height: Math.min(window.innerHeight, rootBox.bottom) - top,
  };
  const out = { acted: 0, homeless: false, opened: [] as Element[] };
  if (!(bounds.width > 0 && bounds.height > 0)) return out;
  const here = (p: ArbitratedPanel) => !p.only || (p.only === "phone") === phone;
  const els = panels.map((p) => (here(p) ? root.querySelector<HTMLElement>(p.selector) : null));
  const groups = panels.map((p) => (p.group && here(p) ? [...root.querySelectorAll<HTMLElement>(p.selector)] : []));
  // every pass starts from home
  els.forEach((el) => { if (el) restoreHome(el); });
  groups.forEach((g) => g.forEach(restoreHome));
  const placed: Box[] = [];
  for (const i of floatOrder(panels, (k) => (els[k] ? raised.get(els[k]!) ?? 0 : 0))) {
    const p = panels[i];
    if (p.group) {
      const bs = groups[i].map((e) => visibleBox(e)).filter((b): b is Box => !!b);
      if (!bs.length) continue;
      const l = Math.min(...bs.map((b) => b.left)), t = Math.min(...bs.map((b) => b.top));
      const u = { left: l, top: t, width: Math.max(...bs.map((b) => b.left + b.width)) - l, height: Math.max(...bs.map((b) => b.top + b.height)) - t };
      if (p.hide && (!phone || !!p.phone) && placed.some((o) => boxesIntersect(u, o))) {
        groups[i].forEach((e) => e.setAttribute(CROWDED, "true"));
        out.acted++;
        continue;
      }
      placed.push(u);
      continue;
    }
    const el = els[i];
    if (!el) continue;
    const box = visibleBox(el, p.partsSelector);
    if (!box) continue;
    if (settle(el, p, box, placed, bounds, phone, p.float && !phone ? reserve : 0, out)) out.acted++;
  }
  return out;
}

/** Find the place for one panel and put it there; true when it was not simply left at home. */
function settle(el: HTMLElement, p: ArbitratedPanel, box: Box, placed: Box[], bounds: Box, phone: boolean, below: number,
  out: { homeless: boolean; opened: Element[] }): boolean {
  // `below`: room kept free under it for the bar of a box that has none
  const with_ = (b: Box): Box => (below ? { ...b, height: b.height + below } : b);
  const least = SHRINK_MIN_PX + below;
  const clears = (b: Box) => !placed.some((o) => boxesIntersect(b, o));
  const take = (b: Box) => { placed.push(b); return true; };
  const clash = !clears(with_(box)) || !boxInside(with_(box), bounds);
  if (!clash || (phone && !p.phone)) { placed.push(box); return false; }
  // 1. shorter, in place (it scrolls inside)
  if (p.shrink) {
    const h = shrinkToClear(with_(box), placed, bounds, PANEL_GAP, least);
    if (h != null) {
      const nb = shrinkTo(el, box, h - below);
      if (clears(nb)) return take(nb);
      restoreHome(el);
    }
  }
  // 2. the nearest clear spot
  if (p.move) {
    const spot = placeClear(with_(box), placed, bounds);
    if (spot) {
      shiftBy(el, spot.left - box.left, spot.top - box.top, !!p.partsSelector, !!p.fit);
      return take({ ...box, left: spot.left, top: spot.top });
    }
  }
  // 3. the nearest spot with room for it shorter, then as tall as that spot allows
  if (p.move && p.shrink && box.height > SHRINK_MIN_PX) {
    const spot = placeClear({ ...box, height: least }, placed, bounds);
    const at = spot ? { ...box, left: spot.left, top: spot.top } : null;
    const h = at ? shrinkToClear(with_(at), placed, bounds, PANEL_GAP, least) : null;
    if (at && h != null) {
      shiftBy(el, at.left - box.left, at.top - box.top, !!p.partsSelector);
      const nb = shrinkTo(el, at, h - below);
      if (clears(nb)) return take(nb);
      restoreHome(el);
    }
  }
  // 4. the same, narrower (a pane beside a card and the layers sheet on a small screen)
  if (p.move && p.shrink && p.narrowTo) {
    for (let w = box.width - 24; w >= p.narrowTo; w -= 24) {
      const spot = placeClear({ ...box, width: w, height: Math.min(box.height + below, least) }, placed, bounds);
      if (!spot) continue;
      shiftBy(el, spot.left - box.left, spot.top - box.top, false);
      put(el, "width", `${w}px`);
      const r = el.getBoundingClientRect();
      const at = { left: spot.left, top: spot.top, width: r.width, height: r.height }; // narrower may be taller
      const h = shrinkToClear(with_(at), placed, bounds, PANEL_GAP, least);
      const nb = h != null ? shrinkTo(el, at, h - below) : at;
      if (clears(nb)) return take(nb);
      restoreHome(el);
      break;
    }
  }
  // 5. a box of the user's folds to its bar
  if (p.float && !phone) {
    if (!seen.has(el)) out.opened.push(el);
    for (let w = box.width; w >= Math.min(box.width, p.narrowTo ?? box.width); w -= 24) {
      const spot = placeClear({ ...box, width: w, height: FOLD_PX }, placed, bounds);
      if (!spot) continue;
      shiftBy(el, spot.left - box.left, spot.top - box.top, false);
      put(el, "width", `${w}px`);
      put(el, "max-height", `${FOLD_PX}px`);
      el.setAttribute(FOLDED, "");
      return take({ left: spot.left, top: spot.top, width: w, height: FOLD_PX });
    }
    out.homeless = true;
    el.setAttribute(CROWDED, "true");
    return true;
  }
  // 6. step aside
  if (p.hide) { el.setAttribute(CROWDED, "true"); return true; }
  placed.push(box);
  return false;
}

/** what watchPanels needs from the browser (injectable: the unit test runs it
 *  against a counting fake DOM) */
export interface WatchEnv {
  MO: typeof MutationObserver;
  RO: typeof ResizeObserver | null;
  raf: (cb: FrameRequestCallback) => number;
  caf: (id: number) => void;
  win: Pick<Window, "addEventListener" | "removeEventListener">;
  arbitrate: (root: HTMLElement, panels: readonly ArbitratedPanel[]) => unknown;
}

function browserEnv(): WatchEnv {
  const g = globalThis as unknown as {
    MutationObserver: typeof MutationObserver; ResizeObserver?: typeof ResizeObserver; window: Window;
    requestAnimationFrame: (cb: FrameRequestCallback) => number; cancelAnimationFrame: (id: number) => void;
  };
  return {
    MO: g.MutationObserver,
    RO: g.ResizeObserver ?? null,
    raf: (cb) => g.requestAnimationFrame(cb),
    caf: (id) => g.cancelAnimationFrame(id),
    win: g.window,
    arbitrate: arbitratePanels,
  };
}

/**
 * Keep the map page's panels apart. A pass runs only when a PANEL changes —
 * never because something else on the page did (labels and the compass
 * change every frame while the camera moves; reading a panel's box then
 * would force a layout per frame):
 *  - a panel appears or goes: one subtree childList observer on the page,
 *    acting only when an added or removed node is or contains a panel
 *    (selector matching on those nodes; no layout read);
 *  - a panel changes size: a ResizeObserver on each panel (and its parts);
 *  - a panel docks or is placed: an attribute observer (class, style, open)
 *    on the panel elements themselves, and on the page root (its data-*
 *    flags move the docking rules);
 *  - a panel slides in: transitionend / animationend on the panel;
 *  - a drag ends: pointerup; the window resizes: resize.
 * Passes coalesce to one per animation frame; the observers are disconnected
 * while a pass writes. Returns the teardown.
 */
export function watchPanels(root: HTMLElement, panels: readonly ArbitratedPanel[] = DATA_PANELS, envIn: Partial<WatchEnv> = {}): () => void {
  const env: WatchEnv = { ...browserEnv(), ...envIn } as WatchEnv;
  const anyPanel = panels.map((p) => p.selector).join(", ");
  let raf = 0;
  let watched = new Set<Element>();
  const schedule = () => { if (!raf) raf = env.raf(run); };
  const isPanelNode = (n: Node): boolean =>
    n.nodeType === 1 && ((n as Element).matches(anyPanel) || !!(n as Element).querySelector(anyPanel));
  const tree = new env.MO((recs) => {
    for (const r of recs) {
      for (const n of Array.from(r.addedNodes)) if (isPanelNode(n)) { schedule(); return; }
      for (const n of Array.from(r.removedNodes)) if (isPanelNode(n)) { schedule(); return; }
    }
  });
  const attrs = new env.MO(schedule);
  const ro = env.RO ? new env.RO(schedule) : null;
  /** the panel elements (and parts) present now */
  const present = (): Set<Element> => {
    const out = new Set<Element>();
    for (const p of panels) {
      const els = p.group ? Array.from(root.querySelectorAll(p.selector)) : [root.querySelector(p.selector)];
      for (const el of els) {
        if (!el) continue;
        out.add(el);
        if (p.partsSelector) el.querySelectorAll(p.partsSelector).forEach((c) => out.add(c));
      }
    }
    return out;
  };
  const observeAttrs = () => {
    attrs.observe(root, { attributes: true });
    watched.forEach((el) => attrs.observe(el, { attributes: true, attributeFilter: ["class", "style", "open"] }));
  };
  /** follow the panels present now: size and attribute observers on exactly them */
  const sync = () => {
    const now = present();
    if (ro) {
      watched.forEach((el) => { if (!now.has(el)) ro.unobserve(el); });
      now.forEach((el) => { if (!watched.has(el)) ro.observe(el); });
    }
    watched = now;
  };
  const onEnd = (e: Event) => { if (watched.has(e.target as Element)) schedule(); };
  const run = () => {
    raf = 0;
    attrs.disconnect();
    try { env.arbitrate(root, panels); } finally {
      // its own writes are not news
      tree.takeRecords();
      sync();
      observeAttrs();
    }
  };
  // a hand on a moved panel takes it from where it is now
  const grab = (e: PointerEvent) => {
    const el = (e.target as Element | null)?.closest?.(`[${DISPLACED}]`) as HTMLElement | null;
    if (!el || !root.contains(el)) return;
    // a phone's selection bar is pressed, never dragged: let go of, it shrank to its text and its x slid under the
    // finger, so the press did not open the card (page check `detailcard`, 2026-12-28)
    if (el.classList.contains("vt-card-bar")) return;
    if (el.hasAttribute(FOLDED)) { raisePanel(el); return; } // pressed: it opens where it belongs (the pass on pointerup)
    handOver(el);
  };
  tree.observe(root, { childList: true, subtree: true });
  sync();
  observeAttrs();
  env.win.addEventListener("resize", schedule);
  env.win.addEventListener("pointerup", schedule);
  root.addEventListener("pointerdown", grab, true);
  root.addEventListener("transitionend", onEnd);
  root.addEventListener("animationend", onEnd);
  schedule();
  return () => {
    tree.disconnect();
    attrs.disconnect();
    ro?.disconnect();
    env.win.removeEventListener("resize", schedule);
    env.win.removeEventListener("pointerup", schedule);
    root.removeEventListener("pointerdown", grab, true);
    root.removeEventListener("transitionend", onEnd);
    root.removeEventListener("animationend", onEnd);
    if (raf) env.caf(raf);
    root.querySelectorAll<HTMLElement>(`[${DISPLACED}], [${CROWDED}]`).forEach(restoreHome);
  };
}
