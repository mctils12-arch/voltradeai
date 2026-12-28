// The live map's put-away top bar: the hook the shell calls, the small tab at
// the top edge, and the menu button a touch screen gets in the search field.
// Rule and reasons: lib/topBanner.ts. Styles: index.css "TOP BANNER".
import { useLayoutEffect, useState, useEffect, useSyncExternalStore } from "react";
import { ChevronDown, ChevronUp, Menu } from "lucide-react";
import { armBanner, getBanner, isMapInFront, subscribeBanner, toggleBanner } from "@/lib/topBanner";

export const useBanner = () => useSyncExternalStore(subscribeBanner, getBanner, () => "off" as const);

/** Puts the bar away while the live map is in front of tab `tab`. */
export function useMapBanner(tab: string): void {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const front = isMapInFront(tab, hash);
  // before paint: the map is laid out at its full height from the first frame
  useLayoutEffect(() => (front ? armBanner() : undefined), [front]);
}

/** The tab at the middle of the window's top edge. */
export function MapBannerTab() {
  const s = useBanner();
  if (s === "off") return null;
  const open = s === "open";
  return (
    <button type="button" className="vt-banner-tab" data-vt-banner-toggle aria-expanded={open}
            aria-label={open ? "Hide the menu bar" : "Show the menu bar"} title={open ? "Hide the menu bar" : "Show the menu bar"}
            onClick={toggleBanner}>
      {open ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />}
    </button>
  );
}

/** Touch screens: the way to the bar, first in the map's search field. */
export function MapBannerButton() {
  const s = useBanner();
  if (s === "off") return null;
  return (
    <button type="button" className="vt-map-search-menu" data-vt-banner-toggle aria-expanded={s === "open"}
            aria-label={s === "open" ? "Hide the menu bar" : "Show the menu bar"} onClick={toggleBanner}>
      <Menu size={19} aria-hidden />
    </button>
  );
}
