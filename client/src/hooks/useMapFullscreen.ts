// The map's fullscreen state and its setter, for the Map settings row (lib/mapFullscreen.ts has the rule).
import { useCallback, useEffect, useRef, useState } from "react";
import { askFullscreen, FULLSCREEN_CLASS, hasRealFullscreen, isPageFullscreen } from "@/lib/mapFullscreen";
import { closeBanner } from "@/lib/topBanner";

const KEY = "vt-map-fs";

/** Only the page's own way can be taken up again after a reload: the browser's needs a press. */
function remembered(): boolean {
  if (hasRealFullscreen(document)) return false;
  try { return sessionStorage.getItem(KEY) === "1"; } catch { return false; /* storage is blocked: nothing remembered */ }
}

export function useMapFullscreen(): [boolean, (next: (on: boolean) => boolean) => void] {
  const [on, setOn] = useState<boolean>(remembered);
  const now = useRef(on);
  now.current = on;

  const set = useCallback((next: (on: boolean) => boolean) => {
    void askFullscreen(document, next(now.current)).then((r) => { if (r !== "browser") setOn(r.page); });
  }, []);

  useEffect(() => {
    const read = () => setOn(isPageFullscreen(document));
    document.addEventListener("fullscreenchange", read);
    return () => {
      document.removeEventListener("fullscreenchange", read);
      // leaving the map leaves its fullscreen too
      if (isPageFullscreen(document)) void askFullscreen(document, false);
    };
  }, []);

  useEffect(() => {
    document.body.classList.toggle(FULLSCREEN_CLASS, on);
    if (on) closeBanner();
    try { sessionStorage.setItem(KEY, on ? "1" : "0"); } catch { /* storage is blocked: it is just not remembered */ }
    return () => document.body.classList.remove(FULLSCREEN_CLASS);
  }, [on]);

  return [on, set];
}
