// Wires cables at their real depth (lib/cableDepth) into the map page. It
// comes on by itself when both the drained ocean and the cables are on; free
// otherwise: the drawing code is fetched the first time.

import { useEffect } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import type { CableDepthView } from "@/lib/cableDepth/cableDepthView";
import { versioned } from "@/lib/fileVersions";

export function useCableDepth(a: { mapRef: { readonly current: MapLibreMap | null }; mapReady: boolean; enabled: boolean }): void {
  const { mapRef, mapReady, enabled } = a;
  useEffect(() => {
    const map = mapRef.current;
    if (!enabled || !map || !mapReady) return;
    const abort = new AbortController(), seam = window as unknown as { __vtCableDepth?: CableDepthView | null };
    let view: CableDepthView | null = null;
    void (async () => {
      const [{ CableDepthView: View }, { chartedCables }, r, x] = await Promise.all([
        import("@/lib/cableDepth/cableDepthView"), import("@/lib/cableDepth/cableDepthModel"),
        // the cable layer's own two files, already held by the browser
        fetch(versioned("/cables/submarine_cables.json"), { signal: abort.signal }),
        fetch(versioned("/cables/submarine_cables_extra.json"), { signal: abort.signal }).catch(() => null),
      ]);
      if (!r.ok) throw new Error(`cable file answered ${r.status}`);
      const lines = chartedCables(await r.json(), x?.ok ? await x.json() : null);
      if (abort.signal.aborted) return;
      view = seam.__vtCableDepth = new View({ map, lines }); // harness seam (prod-inert)
      map.addLayer(view);
    })().catch((e) => { if (!abort.signal.aborted) console.warn("[VT] cables at depth:", e); }); // the flat cable lines stay as they are
    return () => {
      abort.abort();
      view?.dispose();
      if (seam.__vtCableDepth === view) seam.__vtCableDepth = null;
    };
  }, [enabled, mapReady, mapRef]);
}
