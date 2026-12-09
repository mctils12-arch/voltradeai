// OVERLAY AVOIDANCE (human 2026-12-08: "the controls shoot to the side when
// the layers tab is open, but the legend doesn't … nothing to block and move
// over when needed and move back when needed … when it's extended it move
// around"). Standing UI law (2026-08-11): nothing that pops up on the map may
// cover anything else.
//
// The nav cluster already slides inboard when the layers panel opens (CSS
// right:348px), but a legend the user dragged to the top-right stayed put and
// sat on the panel, and an expanded legend could cover the compass / pan /
// tilt cards. This module resolves both, ONE layout pass for all three:
//   1. legend vs layers panel -> the legend slides left, just clear of the
//      panel; it slides back when the panel closes;
//   2. legend vs nav cluster cards -> the cluster moves the shortest way
//      out (down, up, left or right, whichever fits and moves least); it
//      moves back when the legend collapses or leaves.
// Offsets go through the CSS `translate` property (custom properties
// --vt-avoid-x/-y), never `left/top` (the user's remembered spot stays the
// user's) and never `transform` (panelLayout owns that for scale). The
// stylesheet animates `translate`, so everything moves together.
//
// No map events drive this (Rendering Law I): ResizeObserver +
// MutationObserver on the three elements, coalesced to one pass per frame.
// Phones (<768px) are exempt: the stylesheet already lays out the bottom
// sheets there, the same rule as panelLayout.
//
// Pure core (solveAvoid) is unit-tested:
//   npx tsx --test client/src/lib/overlayAvoid.test.ts

export interface Rect { left: number; top: number; right: number; bottom: number }
export interface AvoidInput {
  /** the map page (container) */
  box: Rect;
  /** each rect is the element's BASE placement — without any avoid offset */
  legend: Rect | null;
  panel: Rect | null;
  cluster: Rect | null;
}
export interface AvoidResult { legendDx: number; clusterDx: number; clusterDy: number }

/** clearance kept between any two avoiding elements (px) */
export const AVOID_GAP = 8;
/** below this viewport width the stylesheet owns layout (bottom sheets) */
export const AVOID_MIN_W = 768;

const overlaps = (a: Rect, b: Rect, gap = 0) =>
  a.left < b.right + gap && b.left < a.right + gap &&
  a.top < b.bottom + gap && b.top < a.bottom + gap;

const shift = (r: Rect, dx: number, dy: number): Rect =>
  ({ left: r.left + dx, right: r.right + dx, top: r.top + dy, bottom: r.bottom + dy });

const isReal = (r: Rect | null): r is Rect => !!r && r.right > r.left && r.bottom > r.top;

/** Pure. Decide how far the legend slides (x only) and how far the nav
 *  cluster moves so that legend, panel and cluster never overlap. */
export function solveAvoid({ box, legend, panel, cluster }: AvoidInput, gap = AVOID_GAP): AvoidResult {
  const out: AvoidResult = { legendDx: 0, clusterDx: 0, clusterDy: 0 };
  const pan = isReal(panel) ? panel : null;
  let leg = isReal(legend) ? legend : null;

  // 1. legend clears the layers panel by sliding left (never off the page)
  if (leg && pan && leg.top < pan.bottom && pan.top < leg.bottom && leg.right + gap > pan.left) {
    const want = pan.left - gap - leg.right;           // negative
    out.legendDx = Math.round(Math.max(want, box.left - leg.left));
    leg = shift(leg, out.legendDx, 0);
  }

  // 2. nav cluster gets out of the (possibly slid) legend's way
  const cl = isReal(cluster) ? cluster : null;
  if (leg && cl && overlaps(leg, cl, gap)) {
    const rightWall = pan ? pan.left : box.right;
    const options: Array<{ dx: number; dy: number }> = [];
    const down = leg.bottom + gap - cl.top;
    if (cl.bottom + down <= box.bottom - gap) options.push({ dx: 0, dy: down });
    const up = cl.bottom + gap - leg.top;
    if (cl.top - up >= box.top + gap) options.push({ dx: 0, dy: -up });
    const left = cl.right + gap - leg.left;
    if (cl.left - left >= box.left + gap) options.push({ dx: -left, dy: 0 });
    const right = leg.right + gap - cl.left;
    if (cl.right + right <= rightWall - gap) options.push({ dx: right, dy: 0 });
    // nothing fits cleanly: take the left move clamped to the page edge —
    // the least-bad spot that keeps the cluster on screen
    if (!options.length) options.push({ dx: Math.max(-left, box.left + gap - cl.left), dy: 0 });
    options.sort((a, b) => Math.abs(a.dx) + Math.abs(a.dy) - (Math.abs(b.dx) + Math.abs(b.dy)));
    out.clusterDx = Math.round(options[0].dx);
    out.clusterDy = Math.round(options[0].dy);
  }
  return out;
}

// ── DOM wrapper ─────────────────────────────────────────────────────────────

/** the element's current `translate` (mid-animation value included) */
function currentTranslate(el: HTMLElement): [number, number] {
  const t = getComputedStyle(el).translate;
  if (!t || t === "none") return [0, 0];
  const [x, y] = t.split(/\s+/).map((v) => parseFloat(v) || 0);
  return [x ?? 0, y ?? 0];
}

/** visible rect relative to the container, minus any avoid offset */
function baseRect(el: HTMLElement, box: DOMRect, moved: HTMLElement): Rect | null {
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return null;
  const [tx, ty] = currentTranslate(moved);
  return { left: r.left - box.left - tx, right: r.right - box.left - tx,
           top: r.top - box.top - ty, bottom: r.bottom - box.top - ty };
}

/** the cluster root spans the full column (pointer-events: none) — what can
 *  be covered is its cards, so use the union of its visible children */
function clusterRect(root: HTMLElement, box: DOMRect): Rect | null {
  let u: Rect | null = null;
  for (const c of Array.from(root.children) as HTMLElement[]) {
    const r = baseRect(c, box, root);
    if (!r) continue;
    u = u ? { left: Math.min(u.left, r.left), top: Math.min(u.top, r.top),
              right: Math.max(u.right, r.right), bottom: Math.max(u.bottom, r.bottom) } : r;
  }
  return u;
}

function setOffset(el: HTMLElement | null, dx: number, dy: number) {
  if (!el) return;
  const key = `${dx},${dy}`;
  if (el.dataset.vtAvoid === key) return;            // idempotent: no observer loop
  el.dataset.vtAvoid = key;
  el.style.setProperty("--vt-avoid-x", `${dx}px`);
  el.style.setProperty("--vt-avoid-y", `${dy}px`);
}

/** Wire the avoidance pass onto the map page. Returns a disposer. No-throw. */
export function attachOverlayAvoid(page: HTMLElement): () => void {
  let raf = 0;
  const watched = new Set<Element>();
  const ro = new ResizeObserver(() => schedule());
  const mo = new MutationObserver(() => schedule());

  const find = () => ({
    legend: page.querySelector<HTMLElement>("[data-vt-legend-float]"),
    panel: page.querySelector<HTMLElement>(".vt-map-controls > .vt-layer-panel"),
    cluster: page.querySelector<HTMLElement>(".vt-nav-cluster"),
  });

  const watch = (els: Array<HTMLElement | null>) => {
    for (const el of els) {
      if (!el || watched.has(el)) continue;
      watched.add(el);
      ro.observe(el);
      // drag writes left/top into style; the cluster swaps its card variants
      mo.observe(el, { attributes: true, attributeFilter: ["style", "class"], childList: true });
    }
  };

  const run = () => {
    raf = 0;
    try {
      const { legend, panel, cluster } = find();
      if (window.innerWidth < AVOID_MIN_W) { setOffset(legend, 0, 0); setOffset(cluster, 0, 0); return; }
      watch([legend, panel, cluster]);
      if (cluster) {
        watch(Array.from(cluster.children) as HTMLElement[]);
        // the cluster renders separate root nodes per variant (full / mini /
        // space view) — watch its parent so a swap re-runs the pass
        const parent = cluster.parentElement;
        if (parent && !watched.has(parent)) { watched.add(parent); mo.observe(parent, { childList: true }); }
      }
      const b = page.getBoundingClientRect();
      const res = solveAvoid({
        box: { left: 0, top: 0, right: b.width, bottom: b.height },
        legend: legend ? baseRect(legend, b, legend) : null,
        panel: panel ? baseRect(panel, b, panel) : null,
        cluster: cluster ? clusterRect(cluster, b) : null,
      });
      setOffset(legend, res.legendDx, 0);
      setOffset(cluster, res.clusterDx, res.clusterDy);
    } catch { /* layout helper must never break the page */ }
  };
  function schedule() { if (!raf) raf = requestAnimationFrame(run); }

  // panel open/close flips this attribute and mounts/unmounts the panel;
  // the legend and space-view cluster mount/unmount as page children
  mo.observe(page, { attributes: true, attributeFilter: ["data-vt-panel-open", "data-vt-timescrub-open"], childList: true });
  const controls = page.querySelector(".vt-map-controls");
  if (controls) mo.observe(controls, { childList: true });
  ro.observe(page);
  window.addEventListener("resize", schedule);
  schedule();

  return () => {
    if (raf) cancelAnimationFrame(raf);
    ro.disconnect();
    mo.disconnect();
    window.removeEventListener("resize", schedule);
  };
}
