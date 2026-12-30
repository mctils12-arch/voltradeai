// Wires the 3D clouds (lib/clouds3d) into the map page: the switch, the row's
// line, the airports' cloud bases, the tap. Free when off: the drawing code and
// its worker are fetched on the first switch-on and go with the switch.

import { useEffect, useRef } from "react";
import type { Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import type { BaseReport } from "@/lib/clouds3d/bases";
import type { CloudCard } from "@/lib/clouds3d/cloudCard";
import type { CloudTimes, CloudView, WorkerLike } from "@/lib/clouds3d/view";
import { firstUndrapedId, settleOnDrape } from "@/lib/drapeOrder";
import type { TimeMode } from "@/lib/timeDisplay";
import type { UnitSystem } from "@/lib/units";

export const CLOUDS_ID = "clouds_3d";
type Ref<T> = { readonly current: T };

export interface UseClouds3dArgs {
  mapRef: Ref<MapLibreMap | null>;
  mapReady: boolean;
  enabled: boolean;
  /** the row's slider, 0..100 */
  pct: number;
  spaceActiveRef: Ref<boolean>;
  units: UnitSystem;
  clock: TimeMode;
  setStatus: (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;
  /** for a tap nothing else took: null when it belongs to something else, else it puts the card up */
  claim: (e: MapMouseEvent) => ((card: CloudCard) => void) | null;
}

/** null: this site's server has no list of bases yet (an older release) - they are estimated then */
const loadBases = async (): Promise<BaseReport | null> => {
  const r = await fetch("/api/data/cloud-bases");
  if (r.status === 404 || !/json/.test(r.headers.get("content-type") ?? "")) return null;
  if (!r.ok) throw new Error(`cloud bases: ${r.status}`);
  const d = (await r.json()) as BaseReport;
  return Array.isArray(d?.rows) ? d : null;
};
const onLittleData = (): boolean => {
  const c = (navigator as unknown as { connection?: { saveData?: boolean; type?: string } }).connection;
  return !!c?.saveData || c?.type === "cellular";
};

export function useClouds3d(a: UseClouds3dArgs): void {
  const args = useRef(a), live = useRef<{ view: CloudView; report: () => void } | null>(null);
  args.current = a;

  useEffect(() => {
    const map = a.mapRef.current, status = args.current.setStatus;
    if (!a.enabled) { status(CLOUDS_ID, "off"); return; }
    if (!map || !a.mapReady) return;
    status(CLOUDS_ID, "loading");
    let off = false, view: CloudView | null = null, undo = (): void => {};
    const seam = window as unknown as { __vtClouds?: CloudView | null };
    void (async () => {
      const [{ CloudView: View }, { cloudNote, cloudCard }] = await Promise.all([import("@/lib/clouds3d/view"), import("@/lib/clouds3d/cloudCard")]);
      if (off) return;
      const worker = new Worker(new URL("../lib/clouds3d/worker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike;
      let times: CloudTimes | null = null;
      const report = (): void => {
        if (off) return;
        if (view?.error) { status(CLOUDS_ID, "error", undefined, "this device can't draw it"); return; }
        const t = times ?? view?.times;
        if (t) status(CLOUDS_ID, t.skyMs == null ? (!t.failed.world ? "loading" : t.modelMs == null ? "error" : "active") : "active", undefined, cloudNote(t, Date.now(), { mode: args.current.clock }));
      };
      view = new View({ map, worker, loadBases, hidden: () => args.current.spaceActiveRef.current || document.hidden, onTimes: (t) => { times = t; report(); }, lean: onLittleData() });
      view.setStrength(args.current.pct / 100);
      seam.__vtClouds = view; // harness seam (prod-inert, like __vtBelts)
      live.current = { view, report };
      try { map.addLayer(view, firstUndrapedId(map as never)); } catch (e) { console.warn("[VT] 3D clouds not added:", e); }
      // planes, ships and names stay on top, whatever is switched on later
      const settle = (): void => { if (view) settleOnDrape(map as never, view.id); };
      map.on("styledata", settle);
      map.triggerRepaint();
      report();
      const onClick = (e: MapMouseEvent): void => {
        window.setTimeout(() => { // last of all: whoever else wants this tap has said so by now
          const show = args.current.claim(e), { lng, lat } = e.lngLat.wrap();
          if (show && view) void view.spot(lng, lat).then((s) => { if (s && !off) show(cloudCard(s, lng, lat, args.current.units, { mode: args.current.clock })); });
        }, 0);
      };
      map.on("click", onClick);
      undo = () => { try { map.off("click", onClick); map.off("styledata", settle); } catch (e) { console.debug("[VT] 3D clouds, map already gone:", e); } };
    })().catch((e) => { console.warn("[VT] 3D clouds:", e); if (!off) status(CLOUDS_ID, "error"); });
    return () => {
      off = true;
      undo();
      view?.dispose();
      live.current = null;
      if (seam.__vtClouds === view) seam.__vtClouds = null;
    };
  }, [a.enabled, a.mapReady, a.mapRef]);

  useEffect(() => { live.current?.view.setStrength(a.pct / 100); }, [a.pct]);
  useEffect(() => { live.current?.report(); }, [a.clock]);
}
