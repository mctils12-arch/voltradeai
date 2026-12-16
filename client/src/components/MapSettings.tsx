// MAP SETTINGS — the gear in the layers sheet's header and the one popover
// behind it (owner's layout, 2026-12-16: "Style presets, fullscreen, units,
// exaggeration: one settings popover behind a gear in the layers sheet").
// The page owns `open` and the rows (it owns every setting's state); this
// file owns the popover's behaviour:
//
//   - one press on the gear opens it and keyboard focus moves to its first
//     control; a second press on the gear, Escape, or a press anywhere
//     outside closes it (rule: lib/mapSettings settingsStep);
//   - closed by the gear or Escape, focus is back on the gear; closed by a
//     press outside, the pressed control keeps the focus it took, and the
//     gear gets it only if the press left focus nowhere;
//   - an Escape that closes the popover goes no further: it does not also
//     close a card, or the sheet on a phone (the gear would go with it);
//   - it is placed from layout (lib/mapSettings placeSettingsPopover): below
//     the gear, inside the page, never over the gear, clear of the controls
//     drawn above the sheet; re-placed when the page, the sheet or its own
//     content changes size, when the sheet scrolls, and when a transition or
//     animation on the page ends (a control it stops short of may have
//     moved). Never from a map event (Law I).
//
// The popover is a sibling of the sheet inside the layers column
// (.vt-map-controls), not a child: the sheet scrolls and clips, and its
// backdrop-filter would make it the popover's containing block.

import { useEffect, useLayoutEffect, useRef, type ReactNode, type RefObject } from "react";
import { Settings as SettingsIcon } from "lucide-react";
import { placeSettingsPopover, settingsStep, type Box } from "@/lib/mapSettings";

export const MAP_SETTINGS_POP_ID = "vt-map-settings-pop";
/** everything the page draws ABOVE the layers column (a higher z-index than
 *  .vt-map-controls): the popover stops short of whichever of them shares its
 *  columns. On a phone that is the search field over the sheet's header row,
 *  the round north-lock button, and the bottom sheets (a card, the analyst,
 *  the Time Machine). */
const KEEP_CLEAR = ".vt-map-search-field, .vt-nav-fab, .vt-nav-cluster > *, .vt-analyst-panel, .vt-timescrub-panel, " +
  ".vt-site-card, .vt-legend-float, .vt-device-notice, .vt-time-axis-badge, .vt-aero-card, .vt-nuke-timebar";
const FOCUSABLE = "button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled)";

export function MapSettingsButton(props: { open: boolean; onOpenChange: (open: boolean) => void; btnRef: RefObject<HTMLButtonElement> }) {
  const { open, onOpenChange, btnRef } = props;
  return (
    <button
      ref={btnRef}
      type="button"
      className={`vt-icon-btn vt-map-settings-btn${open ? " vt-map-settings-btn-on" : ""}`}
      data-vt-map-settings
      aria-label="Map settings" title="Map settings"
      aria-haspopup="dialog" aria-expanded={open} aria-controls={open ? MAP_SETTINGS_POP_ID : undefined}
      onClick={() => {
        const step = settingsStep(open, { kind: "gear" });
        onOpenChange(step.open);
        if (step.focus === "gear") btnRef.current?.focus({ preventScroll: true });
      }}
    >
      <SettingsIcon size={15} aria-hidden />
    </button>
  );
}

export function MapSettingsPopover(props: {
  onOpenChange: (open: boolean) => void;
  btnRef: RefObject<HTMLButtonElement>;
  children: ReactNode;
}) {
  const { onOpenChange, btnRef } = props;
  const popRef = useRef<HTMLDivElement | null>(null);
  const changeRef = useRef(onOpenChange);
  changeRef.current = onOpenChange;

  // placement: measured and written before paint
  useLayoutEffect(() => {
    const pop = popRef.current;
    const btn = btnRef.current;
    if (!pop || !btn) return;
    const container: Element = pop.offsetParent ?? document.documentElement;
    const sheet = btn.closest(".vt-layer-panel");
    const place = () => {
      const c = container.getBoundingClientRect();
      const rel = (r: DOMRect): Box => ({ left: r.left - c.left, top: r.top - c.top, width: r.width, height: r.height });
      const keepClear: Box[] = [];
      for (const el of Array.from(document.querySelectorAll(KEEP_CLEAR))) {
        const cs = getComputedStyle(el);
        if (cs.display === "none" || cs.visibility === "hidden") continue;
        const r = el.getBoundingClientRect();
        if (r.width >= 1 && r.height >= 1) keepClear.push(rel(r));
      }
      // its own size with nothing limiting it (fractional box, rounded UP: a
      // 152.3px box placed flush against a control 152px away overlaps it)
      pop.style.maxHeight = "none";
      const natural = pop.getBoundingClientRect();
      const p = placeSettingsPopover({
        anchor: rel(btn.getBoundingClientRect()),
        container: { width: c.width, height: c.height },
        size: { width: Math.ceil(natural.width), height: Math.ceil(natural.height) },
        keepClear,
      });
      pop.style.left = `${p.left}px`;
      pop.style.top = `${p.top}px`;
      pop.style.maxWidth = `${p.maxWidth}px`;
      pop.style.maxHeight = `${p.maxHeight}px`;
      pop.dataset.vtSettingsSide = p.side;
      pop.dataset.vtSettingsScroll = p.scroll ? "true" : "false";
    };
    place();
    // focus moves into the popover when it opens
    pop.querySelector<HTMLElement>(FOCUSABLE)?.focus({ preventScroll: true });
    sheet?.addEventListener("scroll", place, { passive: true });
    const pageRoot = container.parentElement;
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(place);
      ro.observe(container);
      ro.observe(pop);
      if (pageRoot) ro.observe(pageRoot);
    }
    // a panel, card or notice that mounts or leaves beside the sheet changes
    // what the popover must stop short of (they are the page root's children)
    let mo: MutationObserver | null = null;
    if (pageRoot && typeof MutationObserver !== "undefined") {
      mo = new MutationObserver(place);
      mo.observe(pageRoot, { childList: true });
    }
    // a control the popover stops short of can MOVE without changing size
    // or leaving the page: the nav cluster slides inboard for 0.2 s after the
    // sheet opens (index.css: transition: right). A gear pressed inside that
    // slide placed the popover against the cluster's in-flight box and kept
    // it there: a 148 px scrolling strip at the foot of the sheet at 1440
    // (lead review 2026-12-16, read in the harness). So: place again whenever
    // a transition or animation on the page ends. Layout events, not map
    // events (Law I).
    const settle = () => place();
    pageRoot?.addEventListener("transitionend", settle, true);
    pageRoot?.addEventListener("animationend", settle, true);
    return () => {
      sheet?.removeEventListener("scroll", place);
      pageRoot?.removeEventListener("transitionend", settle, true);
      pageRoot?.removeEventListener("animationend", settle, true);
      ro?.disconnect();
      mo?.disconnect();
    };
  }, [btnRef]);

  // Escape and a press anywhere outside close it
  useEffect(() => {
    const onDown = (e: PointerEvent) => {
      const t = e.target instanceof Node ? e.target : null;
      const step = settingsStep(true, {
        kind: "press",
        inPopover: !!t && !!popRef.current?.contains(t),
        onGear: !!t && !!btnRef.current?.contains(t),
      });
      if (step.open) return;
      changeRef.current(false);
      // the pressed control keeps the focus it takes; if the press leaves
      // focus nowhere (the popover took it away with it), the gear gets it
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const a = document.activeElement;
        if ((!a || a === document.body) && btnRef.current?.isConnected) btnRef.current.focus({ preventScroll: true });
      }));
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const step = settingsStep(true, { kind: "escape" });
      if (step.consumed) { e.stopPropagation(); e.preventDefault(); }
      if (step.focus === "gear") btnRef.current?.focus({ preventScroll: true });
      changeRef.current(step.open);
    };
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("pointerdown", onDown, true);
      document.removeEventListener("keydown", onKey, true);
    };
  }, [btnRef]);

  return (
    <div
      ref={popRef}
      id={MAP_SETTINGS_POP_ID}
      className="vt-map-settings-pop om-sb"
      role="dialog" aria-label="Map settings"
      data-vt-map-settings-pop
    >
      {props.children}
    </div>
  );
}
