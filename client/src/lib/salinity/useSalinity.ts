// Hooks the ocean-salinity layer into the /data page: the layer's life, its status line, and the card a tap on open
// water gives. Everything drawn is salinityLayer.ts.
import { useEffect, useRef, useState } from "react";
import type { Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import type { SalinityHeader } from "../../../../shared/salinityField.ts";
import { versioned } from "../fileVersions";
import type { PickedEvent } from "../tapPick";
import { salinityCard, salinityNote, type SalinityCard } from "./salinity.ts";
import { SalinityLayer, type SalinityLayerOptions, type SalinityStatus, type WorkerLike } from "./salinityLayer.ts";

export interface UseSalinity {
  map: MapLibreMap | null;
  maplibre: SalinityLayerOptions["maplibre"] | null;
  ready: boolean;
  on: boolean;
  /** 0-100 from the layer's intensity slider */
  pct: number;
  setStatus: (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;
  /** Called for a tap on open water that nothing else claimed; null when the tap belongs to something else, else it puts the card up. */
  claim: (e: MapMouseEvent) => ((card: SalinityCard) => void) | null;
}
const ROW = "ocean_salinity";
const abs = (p: string) => new URL(p, window.location.href).href; // a worker resolves addresses against its own file

/** Returns the dates of the field on screen, for the legend; null while nothing is loaded. */
export function useSalinity(o: UseSalinity): SalinityHeader | null {
  const layer = useRef<SalinityLayer | null>(null), latest = useRef(o);
  latest.current = o;
  const [st, setSt] = useState<SalinityStatus | null>(null);

  useEffect(() => {
    if (!o.map || !o.maplibre || !o.ready || !o.on) return;
    const map = o.map;
    const l = (layer.current = new SalinityLayer({
      map, maplibre: o.maplibre, onStatus: setSt,
      makeWorker: () => new Worker(new URL("./salinityWorker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike,
      urls: { field: abs("/api/data/ocean-salinity"), mask: abs(versioned("/ocean/sea_mask.png")) },
    }, latest.current.pct));
    // answered after every feature on the map has had its say
    const onClick = (e: MapMouseEvent) => {
      const found = l.at(e.lngLat.lng, e.lngLat.lat);
      if (e.originalEvent) (e.originalEvent as PickedEvent).__vtSea = found.then((hit) => !!hit, () => false); // the weather reading waits for this
      window.setTimeout(() => {
        found.then((hit) => { if (hit) latest.current.claim(e)?.(salinityCard(hit.point, hit.header)); }, (err) => console.debug("[salinity] tap skipped:", err));
      }, 0);
    };
    map.on("click", onClick);
    return () => {
      layer.current = null;
      try { map.off("click", onClick); } catch (e) { console.debug("[salinity] map already gone:", e); }
      l.dispose();
      setSt(null);
    };
  }, [o.map, o.maplibre, o.ready, o.on]);

  useEffect(() => { layer.current?.setOpacity(o.pct); }, [o.pct]);

  const { setStatus } = o;
  useEffect(() => {
    if (!st) setStatus(ROW, "off");
    else if (st.kind === "ok") setStatus(ROW, "active", undefined, salinityNote(st.header));
    else if (st.kind === "loading") setStatus(ROW, "loading", undefined, "getting the latest salinity from NASA and NOAA");
    else setStatus(ROW, "error", undefined, "NASA's and NOAA's salinity files did not answer; trying again");
  }, [st, setStatus]);

  return st?.kind === "ok" ? st.header : null;
}
