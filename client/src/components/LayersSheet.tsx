// THE LAYERS MENU, AND ON A PHONE THE SHEET IT STANDS IN (owner 2026-12-29: "it's okay to like maybe take up the whole
// space, but then you got to be able to get rid of it. Or just push it, slide it back to the side"; "it's like halfway").
//
// Upright on a phone it comes up from the bottom, where the thumb is, over the lower half of the map, so a layer is seen
// arriving as it is switched on. Its bar pulls it up to the whole screen or down and away; a push to the right anywhere
// on it slides it off the side. Same handle, stops and flick as the cards (lib/cardSheet.ts). Everywhere else it is the
// column at the right it always was; a finger can push that away to the right too.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { LAYERS_PCT, layersRest, sheetDragProps } from "@/lib/cardSheet";
import { getPanelPrefs, savePanelPrefs } from "@/lib/panelLayout";
import { swipeAway } from "@/lib/swipeAway";

const PREF_ID = "layers-sheet";
export const LAYERS_SHEET_MEDIA = "(max-width: 639px)";
const isSheet = () => typeof window.matchMedia === "function" && window.matchMedia(LAYERS_SHEET_MEDIA).matches;
const still = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

export function LayersSheet({ onClose, children }: { onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [full, setFull] = useState(() => (getPanelPrefs(PREF_ID).size?.h ?? 0) >= 100);
  const gone = useRef(onClose);
  gone.current = onClose;

  /** off the screen, then closed: down from the bar, or to the side it was pushed */
  const leave = useCallback((way: "down" | "right") => {
    const el = ref.current;
    if (!el || still() || !el.animate) { gone.current(); return; }
    const a = el.animate([{ transform: el.style.transform || "none" }, { transform: way === "down" ? "translateY(100%)" : "translateX(100%)" }], { duration: 170, easing: "ease-in", fill: "forwards" });
    a.onfinish = () => gone.current();
  }, []);
  const rest = useCallback((to: boolean) => { setFull(to); savePanelPrefs(PREF_ID, { size: { h: to ? 100 : LAYERS_PCT } }); }, []);

  const drag = useMemo(() => sheetDragProps(() => ref.current, (r) => {
    if (r.at === "bar") leave("down"); else rest(r.at === "page");
  }, layersRest), [leave, rest]);

  // the map's other controls stand clear of it by this mark (layersSheet.css)
  useLayoutEffect(() => {
    const page = ref.current?.closest(".vt-map-page");
    page?.setAttribute("data-vt-layers-at", full ? "page" : "half");
    return () => page?.removeAttribute("data-vt-layers-at");
  }, [full]);

  useEffect(() => { const el = ref.current; return el ? swipeAway(el, () => leave("right")) : undefined; }, [leave]);

  const onDown = (e: React.PointerEvent) => {
    if (isSheet() && (e.target as Element).closest(".vt-layer-panel-head, .vt-ls-handle")) drag.onPointerDown(e);
  };
  return (
    <div ref={ref} className="vt-layer-panel om-sb" role="region" aria-label="Map layers" data-vt-at={full ? "page" : "half"}
         onPointerDown={onDown} onPointerMove={drag.onPointerMove} onPointerUp={drag.onPointerUp} onPointerCancel={drag.onPointerCancel}>
      <button type="button" className="vt-ls-handle vt-card-handle" aria-label={full ? "Show the map above the layers" : "Layers over the whole screen"}
              onClick={() => rest(!full)}><i aria-hidden /></button>
      {children}
    </div>
  );
}
