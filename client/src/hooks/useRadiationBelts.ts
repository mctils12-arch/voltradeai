// Wires the space radiation cloud (lib/beltCloud) into the map page: the
// switch, the row's line, today's reading. Free when off: the drawing code is
// fetched on the first switch-on.

import { useEffect, useRef } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import type { BeltHidden, BeltView } from "@/lib/beltCloud/beltView";
import type { BeltReading, SpaceEarth } from "@/lib/beltCloud/beltModel";

const ID = "radiation_belts";
const POLL_MS = 10 * 60_000;
type Ref<T> = { readonly current: T };

export interface UseRadiationBeltsArgs {
  mapRef: Ref<MapLibreMap | null>;
  mapReady: boolean;
  enabled: boolean;
  spaceActiveRef: Ref<boolean>;
  spaceHandleRef: Ref<{ getState(): SpaceEarth } | null>;
  setStatus: (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;
  poll: (load: () => void, ms: number) => () => void;
}

export function useRadiationBelts(a: UseRadiationBeltsArgs): void {
  const args = useRef(a);
  args.current = a;

  useEffect(() => {
    const map = a.mapRef.current;
    const status = args.current.setStatus;
    if (!a.enabled) { status(ID, "off"); return; }
    if (!map || !a.mapReady) return;
    status(ID, "loading");
    const abort = new AbortController();
    let view: BeltView | null = null, stopPoll = (): void => {};
    const seam = window as unknown as { __vtBelts?: BeltView | null };
    void (async () => {
      const [{ BeltView: View }, { beltStatusNote }] = await Promise.all([import("@/lib/beltCloud/beltView"), import("@/lib/beltCloud/beltModel")]);
      if (abort.signal.aborted) return;
      let reading: BeltReading | null = null, hidden: BeltHidden = null;
      const report = (): void => {
        if (abort.signal.aborted) return;
        if (view?.error) status(ID, "error", undefined, "this device can't draw it");
        else status(ID, "active", undefined, beltStatusNote(reading, Date.now(), hidden));
      };
      view = new View({ map, inSpace: () => args.current.spaceActiveRef.current, spaceState: () => args.current.spaceHandleRef.current?.getState() ?? null, onHidden: (why) => { hidden = why; report(); } });
      seam.__vtBelts = view; // harness seam (prod-inert, like __vtAuroraShell)
      if (view.error) { report(); return; }
      try { map.addLayer(view); } catch (e) { console.warn("[VT] radiation belts not added:", e); }
      map.triggerRepaint();
      report();
      const load = (): void => {
        fetch("/api/data/spaceweather/belts", { signal: abort.signal })
          .then((r) => (r.ok ? r.json() : null))
          .then((d: BeltReading | null) => { if (d) { reading = d; view?.setReading(d.electrons); } report(); })
          .catch(() => report()); // drawn at the model's average, and the row says so
      };
      load();
      stopPoll = args.current.poll(load, POLL_MS);
    })().catch((e) => { console.warn("[VT] radiation belts:", e); if (!abort.signal.aborted) status(ID, "error"); });
    return () => {
      abort.abort();
      stopPoll();
      view?.dispose();
      if (seam.__vtBelts === view) seam.__vtBelts = null;
    };
  }, [a.enabled, a.mapReady, a.mapRef]);
}
