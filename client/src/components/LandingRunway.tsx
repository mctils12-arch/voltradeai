// The landing runway on the map while the plane's card is open (2026-12-28): from lining up to its
// gate the runway is lit, with the FAA airport diagram under it when it can be placed
// (lib/air/landingRunwayLayer.ts, lib/air/airportDiagram.ts). Nothing is loaded for a plane that is
// not landing, and closing the card or parking removes it all.
import { useEffect, useRef } from "react";
import { frameCore } from "@/render/frameCore";
import { loadDiagram, releaseDiagram, type Diagram } from "@/lib/air/airportDiagram";
import type { Landing } from "@/lib/air/landing";
import { LandingRunwayLayer } from "@/lib/air/landingRunwayLayer";
import type { ProcMapLike } from "@/lib/air/procedureLayer";

/** light ink for the chart: --text-secondary, as numbers because it goes into the picture's pixels */
export const DIAGRAM_INK: [number, number, number] = [179, 194, 216];
let warned = 0;
export const warnDiagram = (e: unknown): void => { if ((e as { name?: string })?.name !== "AbortError" && ++warned <= 3) console.warn("[airport diagram]", e instanceof Error ? e.message : e); };
const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "silver";

export function useLandingRunway(o: { mapRef?: { current: unknown }; mapReady?: boolean; landing: Landing | null }): void {
  const l = o.landing, live = l && (l.state === "on_final" || l.state === "taxiing") ? l : null;
  const airport = live?.airport ?? null, key = live?.line ? JSON.stringify(live.line) : null;
  const layer = useRef<LandingRunwayLayer | null>(null);
  useEffect(() => {
    const map = o.mapReady ? (o.mapRef?.current as ProcMapLike | null) : null;
    if (!map || !airport) return;
    const own = new LandingRunwayLayer(map, { loop: frameCore(), color: cssVar, onError: (_w, e) => warnDiagram(e) });
    layer.current = own;
    const ac = new AbortController();
    let pic: Diagram | null = null;
    loadDiagram(airport, DIAGRAM_INK, ac.signal).then((d) => {
      if (ac.signal.aborted) { releaseDiagram(d); return; }
      pic = d;
      if (d) own.setDiagram({ canvas: d.canvas, corners: d.place.corners });
    }, warnDiagram);
    return () => { ac.abort(); own.dispose(); layer.current = null; releaseDiagram(pic); };
    // mapRef is a ref: its object never changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [airport, o.mapReady]);
  useEffect(() => { layer.current?.setRunway(key ? JSON.parse(key) : null); }, [key, airport, o.mapReady]);
}
