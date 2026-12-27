// A panel's grip (the six dots). A mouse drags the panel by it or by the bar it
// stands in; the keyboard does the same things from it: arrows pin the panel
// to that side of the map, Shift and arrows resize it, Home puts it back.
// Below the drag width panels are sheets and the grip is not drawn.
import { useLayoutEffect, useMemo, type KeyboardEvent, type RefObject } from "react";
import { applyPanelPos, dockPanel, nudgePanelSize, panelDragProps, resetPanelSpot } from "@/lib/panelLayout";

/** A panel that opens where it was left, and the drag props for its bar. */
export function usePanelSpot(id: string, ref: RefObject<HTMLElement | null>) {
  useLayoutEffect(() => { applyPanelPos(ref.current, id); }, [id, ref]);
  return useMemo(() => panelDragProps(id, () => ref.current, () => false), [id, ref]);
}

const SIDE = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "top", ArrowDown: "bottom" } as const;
const STEP = 32;

export function PanelGrip({ id, name, getEl, resize = true, onChanged }: { id: string; name: string; getEl: () => HTMLElement | null; resize?: boolean; onChanged?: () => void }) {
  const onKeyDown = (e: KeyboardEvent) => {
    const el = getEl();
    const side = SIDE[e.key as keyof typeof SIDE];
    if (!el || (!side && e.key !== "Home")) return;
    e.preventDefault();
    e.nativeEvent.stopImmediatePropagation(); // the arrows pan the map otherwise
    if (!side) resetPanelSpot(el, id);
    else if (e.shiftKey) { if (resize) nudgePanelSize(el, id, side === "right" ? STEP : side === "left" ? -STEP : 0, side === "bottom" ? STEP : side === "top" ? -STEP : 0); }
    else dockPanel(el, id, side);
    onChanged?.();
  };
  return (
    <span className="vt-card-grip" role="button" tabIndex={0} onKeyDown={onKeyDown}
          aria-label={`Move ${name}: arrow keys pin it to a side,${resize ? " Shift and arrow keys resize it," : ""} Home puts it back`}>⠿</span>
  );
}
