/**
 * Hold a dated GIBS layer at the newest date its product actually has
 * (2026-12-05). The night-lights and vegetation layers asked Suomi NPP for
 * "yesterday" a month after that satellite's last GIBS date (2026-11-02), and
 * every tile 404'd with no message. The newest date now comes from GIBS itself
 * (`layer-time-actual` on the product's "default" tile, gibs.ts
 * gibsLatestDate): a requested date past it is moved back to it, so the
 * scrubber, the legend and the layer status all show the date the map really
 * draws. One HEAD request per enable or date change; nothing on a map event.
 */
import { useEffect } from "react";
import { gibsLatestDate, gibsServedDate, type GibsLayerSpec } from "./gibs";

export function useGibsDateClamp(spec: GibsLayerSpec, enabled: boolean, date: string,
  setDate: (d: string) => void, latestOf: (s: GibsLayerSpec) => Promise<string | null> = gibsLatestDate): void {
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    latestOf(spec).then((latest) => {
      if (!live) return;
      const served = gibsServedDate(date, latest);
      if (served.clamped) setDate(served.date);
    }); // gibsLatestDate never rejects: an unreadable newest date is null, and the request stands
    return () => { live = false; };
  }, [spec, enabled, date, setDate, latestOf]);
}
