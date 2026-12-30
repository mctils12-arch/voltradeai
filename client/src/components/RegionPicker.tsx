// REGION PICKER — the floating "Choose regions" window for a layer family the
// registry splits by region (power grid: US states, Canadian provinces, the
// countries of South America, Europe, Asia, and whatever continent the
// registry adds next). Mike, 2026-12-15: "tap North Carolina, South Carolina
// — click, click, click — and click it off. And have off, on, all-on. And for
// the global ones, by continent, by state, by country".
//
// · a small map of the regions: tap one to switch it (lit when on); levels
//   Continent → Country → State/Province by breadcrumb; a tap on a continent
//   (top level) or a country with states switches everything in it;
// · a checklist beside the map (the accessible path: real checkboxes with
//   all / some / none, counts per continent, ≥44px rows on a phone);
// · All on / All off / Invert (for the level shown), "Regions in my current
//   view" (exactly the regions the main map shows), and a search box.
//
// State: every change goes straight to the panel's `enabled` map through
// lib/regionPicker.ts — no parallel state, so it applies instantly, the map
// view memory persists it, and only the regions that are on fetch tiles.
// Shapes (lib/regionShapes.json, ~47 KB gzipped) load only when the picker
// opens.
//
// Placement follows the floating-panel conventions of lib/panelLayout.ts
// (position remembered per browser, proportional on a new screen size,
// double-click the title bar to reset), with one stricter rule: the WHOLE
// picker stays inside the map at every width (clampPicker), never just its
// grip. Phones (<768px) get a bottom sheet with the map visible above it.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { X, Search, ChevronRight } from "lucide-react";
import {
  familyTree, regionIds, nodeState, toggleNode, setNodes, invertNodes, selectExactly, onIds,
  searchRegions, searchMembers, regionsInView, inScope, wholeOver, familyStatus, decodeShape, clampPicker, readPickerPrefs, writePickerPrefs,
  PICKER_DEFAULT_W, PICKER_MIN_W, PICKER_MIN_H, PICKER_DEFAULT_H, HEAVY_REGION_COUNT,
  type RegionFamily, type ShapeAsset, type ViewBounds, type ContinentNode, type CountryNode, type Region,
} from "@/lib/regionPicker";
import { getPanelPrefs, savePanelPrefs, PANEL_DRAG_MIN_W } from "@/lib/panelLayout";

type Enabled = Record<string, boolean>;

export interface RegionPickerProps {
  family: RegionFamily;
  enabled: Enabled;
  setEnabled: (fn: (s: Enabled) => Enabled) => void;
  /** the main map's current bounds (null when the map is not ready) */
  getViewBounds: () => ViewBounds | null;
  onClose: () => void;
  /** what the light alternative is called, for the heavy note */
  lightAlternative?: string;
  /** the layers panel is open (it owns the right column; the picker stays left of it) */
  panelOpen?: boolean;
}

const PANEL_ID = "region-picker";
/** 72px in (the inset the map's left rail needed: 12px + 44px + a gap; the rail left the page 2026-12-16 and the
 *  picker keeps its default spot); the search box under the top edge ends ~112px down */
const DEFAULT_LEFT = 72;
const DEFAULT_TOP = 124;

let shapesPromise: Promise<ShapeAsset> | null = null;
const loadShapes = () => {
  if (!shapesPromise) {
    shapesPromise = import("@/lib/regionShapes.json").then((m) => ((m as { default?: unknown }).default ?? m) as ShapeAsset);
    shapesPromise.catch(() => { shapesPromise = null; });
  }
  return shapesPromise;
};

// ── mini-map geometry ──────────────────────────────────────────────────────

/** One tappable thing on the mini-map. */
interface MapItem {
  key: string;
  name: string;
  ids: string[];
  shapeKeys: readonly string[];
}

const wrapNear = (lon: number, ref: number) => {
  let x = lon;
  while (x - ref > 180) x -= 360;
  while (x - ref < -180) x += 360;
  return x;
};

/** US insets at the country level: Alaska and Hawaii moved under the lower
 *  48 (not to scale — the picker says so), the usual way a US map fits. */
const US_INSETS: Record<string, (lon: number, lat: number) => [number, number]> = {
  "us-ak": (lon, lat) => [-118 + (wrapNear(lon, -150) + 152) * 0.36, 25 + (lat - 63) * 0.36],
  "us-hi": (lon, lat) => [-104.5 + (lon + 157.5), 24.5 + (lat - 20.5)],
};

interface Drawn {
  key: string;
  name: string;
  ids: string[];
  d: string;
  /** a dot for a point-only region, or a hit circle for a tiny polygon */
  dot: { x: number; y: number; r: number; visible: boolean } | null;
}

interface Geometry {
  viewBox: string;
  items: Drawn[];
  context: string;
  inset: boolean;
}

function buildGeometry(asset: ShapeAsset, items: MapItem[], level: "world" | "continent" | "country", countryCode?: string): Geometry {
  const insets = level === "country" && countryCode === "us" ? US_INSETS : {};
  // reference longitude: the median ring centre, so a region that crosses the
  // antimeridian (Alaska, Chukotka) is drawn next to its neighbours
  const centers: number[] = [];
  const decoded = items.map((it) => ({ it, shapes: it.shapeKeys.map((k) => [k, decodeShape(asset, k)] as const) }));
  for (const { shapes } of decoded) for (const [, s] of shapes) {
    if (!s) continue;
    if (s.point) centers.push(s.point[0]);
    for (const r of s.rings) centers.push((r[0]?.[0] ?? 0));
  }
  centers.sort((a, b) => a - b);
  const ref = level === "world" ? 10 : (centers.length ? centers[Math.floor(centers.length / 2)] : 0);
  const pts: Array<[number, number]> = [];
  // a whole ring moves by one 360° shift (chosen from its first point), so a
  // ring is never torn into a line across the map at the wrap seam
  const ringShift = (r: ReadonlyArray<readonly [number, number]>) => (r.length ? wrapNear(r[0][0], ref) - r[0][0] : 0);
  const proj = (key: string, lon: number, lat: number, shift: number): [number, number] => {
    const t = insets[key];
    return t ? t(lon, lat) : [lon + shift, lat];
  };
  // first pass: extent in lon/lat (after wrap + insets)
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const raw = decoded.map(({ it, shapes }) => {
    const rings: Array<Array<[number, number]>> = [];
    let point: [number, number] | null = null;
    for (const [k, s] of shapes) {
      if (!s) continue;
      if (s.point) point = proj(k, s.point[0], s.point[1], wrapNear(s.point[0], ref) - s.point[0]);
      for (const r of s.rings) { const sh = ringShift(r); rings.push(r.map(([x, y]) => proj(k, x, y, sh))); }
    }
    for (const r of rings) for (const p of r) { pts.push(p); }
    if (point) pts.push(point);
    return { it, rings, point };
  });
  for (const [x, y] of pts) { if (x < minX) minX = x; if (y < minY) minY = y; if (x > maxX) maxX = x; if (y > maxY) maxY = y; }
  if (level === "world") { minX = -170; maxX = 190; minY = -56; maxY = 80; }
  if (!Number.isFinite(minX)) { minX = -180; maxX = 180; minY = -60; maxY = 80; }
  const midLat = Math.max(-70, Math.min(70, (minY + maxY) / 2));
  const cos = level === "world" ? 0.8 : Math.max(0.35, Math.cos((midLat * Math.PI) / 180));
  const X = (x: number) => (x - minX) * cos;
  const Y = (y: number) => maxY - y;
  const w = Math.max(1e-3, (maxX - minX) * cos), h = Math.max(1e-3, maxY - minY);
  const pad = Math.max(w, h) * 0.04;
  const f = (n: number) => Math.round(n * 100) / 100;
  const ringPath = (r: Array<[number, number]>) =>
    r.length < 3 ? "" : "M" + r.map(([x, y]) => `${f(X(x))} ${f(Y(y))}`).join("L") + "Z";
  const size = Math.max(w, h);
  const drawn: Drawn[] = raw.map(({ it, rings, point }) => {
    const d = rings.map(ringPath).join("");
    let dot: Drawn["dot"] = null;
    if (point && !d) dot = { x: f(X(point[0])), y: f(Y(point[1])), r: f(size * 0.012), visible: true };
    else if (rings.length) {
      let a = Infinity, b = Infinity, c = -Infinity, e = -Infinity;
      for (const r of rings) for (const [x, y] of r) { const px = X(x), py = Y(y); if (px < a) a = px; if (py < b) b = py; if (px > c) c = px; if (py > e) e = py; }
      if (Math.max(c - a, e - b) < size * 0.02) dot = { x: f((a + c) / 2), y: f((b + e) / 2), r: f(size * 0.014), visible: false };
    }
    return { key: it.key, name: it.name, ids: it.ids, d, dot };
  });
  // faint context: every other country inside the frame
  const inFrame = new Set(items.flatMap((i) => i.shapeKeys));
  let context = "";
  for (const [k, c] of Object.entries(asset.c)) {
    if (inFrame.has(k)) continue;
    for (const flat of c.p) {
      const ring: Array<[number, number]> = [];
      let inside = false;
      const sh = flat.length > 1 ? wrapNear(flat[0] / asset.qc, ref) - flat[0] / asset.qc : 0;
      for (let i = 0; i + 1 < flat.length; i += 2) {
        const lon = flat[i] / asset.qc + sh, lat = flat[i + 1] / asset.qc;
        ring.push([lon, lat]);
        if (lon >= minX - 5 && lon <= maxX + 5 && lat >= minY - 5 && lat <= maxY + 5) inside = true;
      }
      if (inside) context += ringPath(ring);
    }
  }
  // at the country level, the country's neighbours are context too; the US
  // insets mean Canada would sit under Alaska's inset — leave context out there
  if (Object.keys(insets).length) context = "";
  return {
    viewBox: `${f(-pad)} ${f(-pad)} ${f(w + pad * 2)} ${f(h + pad * 2)}`,
    items: drawn, context, inset: Object.keys(insets).length > 0,
  };
}

// ── the component ──────────────────────────────────────────────────────────

/** The width the picker may use: the map, minus the layers panel's right
 *  column while that panel is open (Standing UI Law: no popup covers
 *  another element). */
function usableBox(el: HTMLElement | null): { width: number; height: number } | null {
  const parent = el?.offsetParent as HTMLElement | null;
  if (!parent) return null;
  const box = parent.getBoundingClientRect();
  const panel = parent.querySelector(".vt-layer-panel") as HTMLElement | null;
  const pr = panel?.getBoundingClientRect();
  const reserve = pr && pr.width > 0 ? Math.max(0, box.right - pr.left) : 0;
  const width = box.width - reserve >= 316 ? box.width - reserve : box.width;
  return { width, height: box.height };
}

export default function RegionPicker({ family, enabled, setEnabled, getViewBounds, onClose, lightAlternative, panelOpen }: RegionPickerProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [asset, setAsset] = useState<ShapeAsset | null>(null);
  const [shapeError, setShapeError] = useState(false);
  const [path, setPath] = useState<string[]>([]); // [] | [continent] | [continent, country]
  const [query, setQuery] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [phone, setPhone] = useState(() => typeof window !== "undefined" && window.innerWidth < PANEL_DRAG_MIN_W);
  const [rect, setRect] = useState<{ left: number; top: number; w: number; h: number } | null>(null);

  useEffect(() => {
    let live = true;
    loadShapes().then((a) => { if (live) setAsset(a); }).catch(() => { if (live) setShapeError(true); });
    return () => { live = false; };
  }, []);

  const countryName = useCallback((code: string) => asset?.c[code]?.n, [asset]);
  const tree = useMemo(() => familyTree(family, countryName), [family, countryName]);
  const allIds = useMemo(() => family.regions.map((r) => r.id), [family]);
  const onList = onIds(enabled, family);

  // the level shown
  const cont: ContinentNode | undefined = path[0] ? tree.find((c) => c.id === path[0]) : undefined;
  const ctry: CountryNode | undefined = cont && path[1] ? cont.countries.find((k) => k.code === path[1]) : undefined;
  const level: "world" | "continent" | "country" = ctry ? "country" : cont ? "continent" : "world";
  const scopeIds = ctry ? regionIds(ctry) : cont ? regionIds(cont) : allIds;
  const scopeName = ctry ? ctry.name : cont ? cont.label : "all regions";

  // one light picture of the level shown, and the other maps of it
  const wholes = inScope(family.wholes, cont?.id, ctry?.code);
  const options = inScope(family.options, cont?.id, ctry?.code);

  // a stale path (registry changed under us) falls back to the top
  useEffect(() => {
    if ((path[0] && !cont) || (path[1] && !ctry)) setPath([]);
  }, [path, cont, ctry]);

  // ── placement (desktop/tablet float, phone sheet) ──
  const moved = useRef(false);
  const place = useCallback((fresh = false) => {
    const el = rootRef.current;
    const box = usableBox(el);
    const isPhone = window.innerWidth < PANEL_DRAG_MIN_W;
    setPhone(isPhone);
    if (isPhone || !box) { setRect(null); return; }
    setRect((prev) => {
      const cur = fresh ? null : prev;
      const prefs = readPickerPrefs();
      let w = cur?.w ?? prefs.size?.w ?? PICKER_DEFAULT_W;
      let h = cur?.h ?? prefs.size?.h ?? PICKER_DEFAULT_H;
      let left: number, top: number;
      if (cur) { left = cur.left; top = cur.top; }
      else {
        const saved = getPanelPrefs(PANEL_ID).pos;
        if (saved) {
          const sx = saved.cw ? box.width / saved.cw : 1, sy = saved.ch ? box.height / saved.ch : 1;
          left = saved.left * sx; top = saved.top * sy;
        } else {
          // default: under the map search box — clear of the search, the
          // nav cluster and the layers panel
          left = DEFAULT_LEFT; top = DEFAULT_TOP;
          if (!cur && !prefs.size) {
            w = Math.min(w, box.width - left - 8);
            h = Math.min(h, box.height - top - 8);
            // first placement steps around the map's other floating controls
            // (the nav cluster, the Legend): shorter if one sits below it,
            // narrower if one sits beside it
            const parent = el?.offsetParent as HTMLElement | null;
            const pb = parent?.getBoundingClientRect();
            if (parent && pb) {
              const obstacles = [...parent.querySelectorAll(".vt-nav-cluster > *, .vt-legend-float")]
                .map((o) => o.getBoundingClientRect()).filter((o) => o.width > 0 && o.height > 0)
                .map((o) => ({ l: o.left - pb.left, t: o.top - pb.top, r: o.right - pb.left, b: o.bottom - pb.top }));
              for (const o of obstacles) {
                const hOverlap = o.l < left + w && o.r > left;
                const vOverlap = o.t < top + h && o.b > top;
                if (!hOverlap || !vOverlap) continue;
                if (o.t - top - 8 >= PICKER_MIN_H) h = o.t - top - 8;
                else if (o.l - left - 8 >= PICKER_MIN_W) w = o.l - left - 8;
              }
            }
          }
        }
      }
      return clampPicker({ left, top, w, h }, box.width, box.height);
    });
  }, []);
  useLayoutEffect(() => {
    // re-placed when the layers panel opens or closes beside it
    place();
    // …and once more after the map's controls have finished sliding (the nav
    // cluster follows the panel with a 0.2s transition), unless moved by hand
    const again = () => { if (!moved.current) place(true); };
    const settle = window.setTimeout(again, 280);
    // a busy page starts that slide late and ends it after the timer: the slide's own end says when, too
    const page = (rootRef.current?.offsetParent ?? null) as HTMLElement | null;
    const onSlid = (e: TransitionEvent) => { if (e.propertyName === "right" && (e.target as Element).matches(".vt-nav-cluster")) again(); };
    page?.addEventListener("transitionend", onSlid);
    const onResize = () => place();
    window.addEventListener("resize", onResize);
    return () => { window.clearTimeout(settle); page?.removeEventListener("transitionend", onSlid); window.removeEventListener("resize", onResize); };
  }, [place, panelOpen]);

  // focus the dialog (not the search box: on a phone that would raise the keyboard)
  useEffect(() => { rootRef.current?.focus({ preventScroll: true }); }, []);

  // Escape closes
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") { e.stopPropagation(); if (query) setQuery(""); else onClose(); }
  };

  // drag (title bar) + resize (corner): the whole picker stays on-screen
  const gesture = useRef<{ kind: "move" | "size"; x: number; y: number; r: { left: number; top: number; w: number; h: number } } | null>(null);
  const startGesture = (kind: "move" | "size") => (e: React.PointerEvent) => {
    if (phone || !rect) return;
    if (kind === "move" && (e.target as Element).closest("button, input")) return;
    gesture.current = { kind, x: e.clientX, y: e.clientY, r: rect };
    moved.current = true;
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    e.preventDefault();
  };
  const moveGesture = (e: React.PointerEvent) => {
    const g = gesture.current;
    const box = usableBox(rootRef.current);
    if (!g || !box) return;
    const dx = e.clientX - g.x, dy = e.clientY - g.y;
    const next = g.kind === "move"
      ? { ...g.r, left: g.r.left + dx, top: g.r.top + dy }
      : { ...g.r, w: g.r.w + dx, h: g.r.h + dy };
    setRect(clampPicker(next, box.width, box.height));
  };
  const endGesture = () => {
    const g = gesture.current;
    gesture.current = null;
    const box = usableBox(rootRef.current);
    if (!g || !rect || !box) return;
    if (g.kind === "move") savePanelPrefs(PANEL_ID, { pos: { left: rect.left, top: rect.top, cw: box.width, ch: box.height } });
    else writePickerPrefs({ size: { w: Math.round(rect.w), h: Math.round(rect.h) } });
  };
  const resetPlace = (e: React.MouseEvent) => {
    if ((e.target as Element).closest("button, input")) return;
    savePanelPrefs(PANEL_ID, { pos: undefined });
    moved.current = false;
    setRect(null);
    requestAnimationFrame(() => place(true));
  };

  // ── actions ──
  const apply = (fn: (s: Enabled) => Enabled, msg?: string) => { setEnabled(fn); setNote(msg ?? null); };
  const tapIds = (ids: string[]) => apply((s) => toggleNode(s, ids));
  const inView = () => {
    const v = getViewBounds();
    if (!v || !asset) { setNote("The map is not ready yet."); return; }
    const ids = regionsInView(family, asset, v);
    apply((s) => selectExactly(s, allIds, ids),
      ids.length ? `${ids.length} region${ids.length === 1 ? "" : "s"} in view — the rest are off.` : "No region of this layer is in view; everything is off.");
  };

  // ── mini-map items for the level shown ──
  const items: MapItem[] = useMemo(() => {
    if (level === "world") {
      return tree.map((c) => ({ key: c.id, name: c.label, ids: regionIds(c), shapeKeys: c.countries.flatMap((k) => k.leaf ? k.leaf.shapeKeys : (asset?.c[k.code] ? [k.code] : k.regions.flatMap((r) => r.shapeKeys))) }));
    }
    if (level === "continent" && cont) {
      return cont.countries.map((k) => ({
        key: k.code, name: k.name, ids: regionIds(k),
        shapeKeys: k.leaf ? k.leaf.shapeKeys : k.regions.flatMap((r) => r.shapeKeys),
      }));
    }
    return (ctry?.regions ?? []).map((r) => ({ key: r.id, name: r.name, ids: [r.id], shapeKeys: r.shapeKeys }));
  }, [level, tree, cont, ctry, asset]);
  const geom = useMemo(() => (asset ? buildGeometry(asset, items, level, ctry?.code) : null), [asset, items, level, ctry]);

  // ── checklist rows ──
  const results = query.trim() ? searchRegions(family, query, countryName) : null;
  const rowState = (ids: string[]) => nodeState(enabled, ids);
  // a place whose regions are off is still on the map while a picture that covers it is on: the small map and the list say so
  const covered = (key: string) => (level === "world" ? wholeOver(enabled, family, key)
    : wholeOver(enabled, family, cont?.id ?? "", level === "continent" ? key : ctry?.code));
  const LIGHT = <span className="vt-rp-sub">one light picture</span>;
  const inLight = (key: string) => (covered(key) ? <span className="vt-rp-sub">on in the light picture</span> : undefined);
  const wholeRow = (list: typeof wholes) => (list.length === 0 ? null : checkbox(list.map((w) => w.id),
    level === "world" ? "Everything" : `All of ${list.length === 1 ? list[0].name : cont?.label ?? ""}`, LIGHT, undefined, `whole:${ctry?.code ?? cont?.id ?? "world"}`, "whole"));
  const optionRows = (list: typeof options) => list.map((o) => checkbox([o.id], o.name, <span className="vt-rp-sub">{o.sub}</span>, undefined, o.id, o.id));
  const heading = (key: string, text: string) => <li key={key} className="vt-rp-divider">{text}</li>;
  const checkbox = (ids: string[], label: string, extra?: React.ReactNode, drill?: () => void, testId?: string, key?: string) => {
    const st = rowState(ids);
    const n = ids.filter((id) => enabled[id]).length;
    return (
      <li key={key ?? label} className="vt-rp-row" data-vt-rp-row={testId} data-state={st}>
        <button type="button" role="checkbox" aria-checked={st === "all" ? true : st === "some" ? "mixed" : false}
                className={`vt-rp-check vt-rp-${st}`} onClick={() => tapIds(ids)}
                aria-label={`${label}${ids.length > 1 ? `, ${n} of ${ids.length} on` : ""}`}>
          <span className="vt-rp-box" aria-hidden><i /></span>
          <span className="vt-rp-label">{label}{extra}</span>
          {ids.length > 1 && <span className="vt-rp-count">{n}/{ids.length}</span>}
        </button>
        {drill && (
          <button type="button" className="vt-rp-drill" aria-label={`Open ${label}`} onClick={drill}>
            <ChevronRight size={16} aria-hidden />
          </button>
        )}
      </li>
    );
  };

  let rows: React.ReactNode;
  if (results) {
    const more = searchMembers(family, query);
    rows = results.length + more.wholes.length + more.options.length === 0
      ? <li className="vt-rp-empty">No region matches “{query.trim()}”.</li>
      : <>{more.wholes.map((w) => checkbox([w.id], `All of ${w.name}`, LIGHT, undefined, w.id, w.id))}{optionRows(more.options)}{results.slice(0, 60).map((r: Region) =>
          checkbox([r.id], r.name,
            <span className="vt-rp-sub">{r.level === "subdivision" ? (countryName(r.country) ?? (r.country === "us" ? "United States" : r.country === "ca" ? "Canada" : r.country.toUpperCase())) : (tree.find((c) => c.id === r.continent)?.label ?? "")}</span>,
            undefined, r.id, r.id))}</>;
  } else if (level === "world") {
    rows = tree.map((c) => checkbox(regionIds(c), c.label, inLight(c.id), () => setPath([c.id]), `continent:${c.id}`, c.id));
  } else if (level === "continent" && cont) {
    rows = cont.countries.map((k) => k.leaf
      ? checkbox([k.leaf.id], k.name, inLight(k.code), undefined, k.leaf.id, k.code)
      : checkbox(regionIds(k), k.name, inLight(k.code), () => setPath([cont.id, k.code]), `country:${k.code}`, k.code));
  } else {
    rows = (ctry?.regions ?? []).map((r) => checkbox([r.id], r.name, undefined, undefined, r.id, r.id));
  }

  if (!results && (wholes.length > 0 || options.length > 0)) {
    rows = <>
      {wholeRow(wholes)}
      {wholes.length > 0 && heading("by-region", "Region by region, in detail")}
      {rows}
      {options.length > 0 && heading("official", "Official US map")}
      {optionRows(options)}
    </>;
  }

  const heavy = onList.length > HEAVY_REGION_COUNT;
  // the level breadcrumb: its own row on a float; the head's title on a
  // phone (the room goes to the map and the list)
  const crumbs = (
      <nav className="vt-rp-crumbs" aria-label="Region level">
        <button type="button" className={level === "world" ? "on" : ""} onClick={() => setPath([])} aria-current={level === "world" ? "page" : undefined}
                aria-label="All regions">{phone && level !== "world" ? "All" : "All regions"}</button>
        {cont && <><ChevronRight size={12} aria-hidden /><button type="button" className={level === "continent" ? "on" : ""} onClick={() => setPath([cont.id])} aria-current={level === "continent" ? "page" : undefined}>{cont.label}</button></>}
        {ctry && <><ChevronRight size={12} aria-hidden /><button type="button" className="on" aria-current="page">{ctry.name}</button></>}
        {!results && <span className="vt-rp-scope">{scopeIds.filter((id) => enabled[id]).length}/{scopeIds.length} on</span>}
      </nav>
  );
  const style: React.CSSProperties | undefined = !phone && rect
    ? { left: rect.left, top: rect.top, width: rect.w, height: rect.h }
    : undefined;

  return (
    <div ref={rootRef} className={`vt-region-picker${phone ? " vt-rp-sheet" : rect && rect.w < 520 ? " vt-rp-narrow" : ""}`} style={style}
         role="dialog" aria-modal="false" aria-label={`Choose ${family.spec.label.toLowerCase()} regions`}
         data-testid="region-picker" data-vt-rp-level={level} tabIndex={-1} onKeyDown={onKeyDown}
         onPointerMove={moveGesture} onPointerUp={endGesture} onPointerCancel={endGesture}>
      <div className="vt-rp-head" onPointerDown={startGesture("move")} onDoubleClick={resetPlace}
           title={phone ? undefined : "Drag to move · double-click to put it back"}>
        {phone ? crumbs : <span className="vt-rp-title">Choose regions <span className="vt-rp-fam">{family.spec.label}</span></span>}
        <button type="button" className="vt-icon-btn" aria-label="Close region picker" onClick={onClose}><X size={16} /></button>
      </div>

      <div className="vt-rp-tools">
        <label className="vt-rp-search">
          <Search size={14} aria-hidden />
          <input type="search" value={query} placeholder="Find a state or country…" aria-label="Find a region"
                 onChange={(e) => setQuery(e.target.value)} data-testid="region-picker-search" />
        </label>
        <div className="vt-rp-actions" role="group" aria-label={`Bulk actions for ${scopeName}`}>
          <button type="button" className="vt-rp-btn" onClick={() => apply((s) => setNodes(s, scopeIds, true), scopeIds.length > HEAVY_REGION_COUNT ? `${scopeIds.length} regions on — the heavy option.` : undefined)} data-vt-rp-action="all-on">All on</button>
          <button type="button" className="vt-rp-btn" onClick={() => apply((s) => setNodes(s, [...scopeIds, ...wholes.map((w) => w.id), ...options.map((o) => o.id)], false))} data-vt-rp-action="all-off">All off</button>
          <button type="button" className="vt-rp-btn" onClick={() => apply((s) => invertNodes(s, scopeIds))} data-vt-rp-action="invert">Invert</button>
          <button type="button" className="vt-rp-btn vt-rp-btn-accent" onClick={inView} disabled={!asset} data-vt-rp-action="in-view"
                  aria-label="Regions in my current view">{phone ? "In my view" : "Regions in my current view"}</button>
        </div>
      </div>

      {!phone && crumbs}

      <div className="vt-rp-body">
        <div className="vt-rp-map" data-testid="region-picker-map">
          {geom ? (
            <svg viewBox={geom.viewBox} preserveAspectRatio="xMidYMid meet" role="img"
                 aria-label={`Map of ${scopeName}: tap a region to switch it`}>
              {geom.context && <path className="vt-rp-ctx" d={geom.context} />}
              {geom.items.map((it) => {
                const own = rowState(it.ids), light = own === "none" && covered(it.key);
                const st = light ? "some" : own;
                const tap = () => tapIds(it.ids);
                return (
                  <g key={it.key} className={`vt-rp-shape vt-rp-${st}`} data-vt-rp-shape={it.key} onClick={tap}>
                    <title>{`${it.name} — ${st === "all" ? "on" : light ? "on in the light picture" : st === "some" ? "partly on" : "off"}`}</title>
                    {it.d && <path d={it.d} />}
                    {it.dot && <circle cx={it.dot.x} cy={it.dot.y} r={it.dot.r} className={it.dot.visible ? "vt-rp-dot" : "vt-rp-hit"} />}
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="vt-rp-mapwait" role="status">{shapeError ? "The map shapes did not load — the list works." : "Loading map…"}</div>
          )}
          {geom?.inset && <span className="vt-rp-inset">Alaska and Hawaii moved, not to scale</span>}
        </div>
        <ul className="vt-rp-list" aria-label={results ? "Search results" : `Regions in ${scopeName}`}>{rows}</ul>
      </div>

      <div className="vt-rp-foot" role="status" data-testid="region-picker-status">
        <span>{familyStatus(enabled, family)}</span>
        {note && <span className="vt-rp-note">{note}</span>}
        {heavy && (
          <span className="vt-rp-heavy">Heavy: {onList.length} separate tile sets.{lightAlternative ? ` For a light overview use ${lightAlternative}.` : ""}</span>
        )}
      </div>
      {!phone && <div className="vt-rp-resize" aria-hidden onPointerDown={startGesture("size")} title="Drag to resize" />}
    </div>
  );
}
