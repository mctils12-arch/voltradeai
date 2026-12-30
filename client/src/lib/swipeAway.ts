// A PUSH TO THE RIGHT PUTS A SHEET AWAY (owner 2026-12-29: "slide it back to the side or something and get rid of it").
// A finger that sets off sideways moves the sheet with it; let go past a third of its width, or flicked, it is gone,
// else it springs back. Up and down stay the list's own scroll (touch-action: pan-y), and anything that itself moves
// sideways, a slider or a text field, keeps the finger. Mouse and pen never start it.

const START_PX = 12;
const FLICK_PX_MS = 0.5;

/** which way a finger set off: null while it cannot be told. Pure. */
export function swipeWay(dx: number, dy: number): "right" | "other" | null {
  if (Math.hypot(dx, dy) < START_PX) return null;
  return dx > 0 && dx > 1.6 * Math.abs(dy) ? "right" : "other";
}
/** gone, or back where it was. Pure. */
export function swipeGone(dx: number, width: number, pxPerMs: number): boolean {
  return dx > 24 && (dx > width / 3 || pxPerMs > FLICK_PX_MS);
}

const KEEPS = 'input, textarea, select, [role="slider"], [data-vt-sideways]';

export function swipeAway(el: HTMLElement, away: () => void): () => void {
  let s: { id: number; x: number; y: number; on: boolean; lx: number; lt: number; v: number } | null = null;
  let swallow = false;
  const back = () => {
    const from = el.style.transform;
    el.style.transform = "";
    if (from) el.animate?.([{ transform: from }, { transform: "none" }], { duration: 160, easing: "ease-out" });
  };
  const down = (e: PointerEvent) => {
    swallow = false;
    if (e.pointerType !== "touch" || !e.isPrimary || (e.target as Element).closest(KEEPS)) { if (s?.on) back(); s = null; return; }
    s = { id: e.pointerId, x: e.clientX, y: e.clientY, on: false, lx: e.clientX, lt: e.timeStamp, v: 0 };
  };
  const move = (e: PointerEvent) => {
    if (!s || e.pointerId !== s.id) return;
    const dx = e.clientX - s.x;
    if (!s.on) {
      const way = swipeWay(dx, e.clientY - s.y);
      if (!way) return;
      if (way === "other") { s = null; return; }
      s.on = true;
      try { el.setPointerCapture(e.pointerId); } catch { /* the finger has gone */ }
    }
    s.v = 0.6 * s.v + (0.4 * (e.clientX - s.lx)) / Math.max(1, e.timeStamp - s.lt);
    s.lx = e.clientX; s.lt = e.timeStamp;
    el.style.transform = `translateX(${Math.max(0, dx)}px)`;
  };
  const up = (e: PointerEvent) => {
    if (!s || e.pointerId !== s.id) return;
    const was = s;
    s = null;
    if (!was.on) return;
    swallow = true;
    if (e.type === "pointerup" && swipeGone(e.clientX - was.x, el.offsetWidth, e.timeStamp - was.lt > 80 ? 0 : was.v)) away();
    else back();
  };
  // the press that began the push is not a press on the row it began on
  const click = (e: Event) => { if (swallow) { swallow = false; e.preventDefault(); e.stopPropagation(); } };
  el.addEventListener("pointerdown", down);
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
  el.addEventListener("click", click, true);
  return () => {
    el.removeEventListener("pointerdown", down);
    el.removeEventListener("pointermove", move);
    el.removeEventListener("pointerup", up);
    el.removeEventListener("pointercancel", up);
    el.removeEventListener("click", click, true);
  };
}
