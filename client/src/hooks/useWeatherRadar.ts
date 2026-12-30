// Hooks the flat US weather radar (lib/weatherRadar.ts) into the /data page: its life, its intensity slider and its row.
import { useEffect, useRef } from "react";
import type { MutableRefObject } from "react";
import type { Map as MapLibreMap } from "maplibre-gl";
import { WeatherRadar, type RadarLib } from "@/lib/weatherRadar";

export function useWeatherRadar(o: {
  mapRef: MutableRefObject<MapLibreMap | null>; glRef: MutableRefObject<RadarLib | null>; mapReady: boolean; enabled: boolean;
  /** 0-100 from the layer's intensity slider */
  pct: number;
  setStatus: (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;
}): void {
  const { mapRef, glRef, mapReady, enabled, pct, setStatus } = o;
  const radar = useRef<WeatherRadar | null>(null), first = useRef(pct);
  first.current = pct;
  useEffect(() => {
    const map = mapRef.current, maplibre = glRef.current;
    if (!map || !maplibre || !mapReady) return;
    if (!enabled) { setStatus("weather", "off"); return; }
    const r = (radar.current = new WeatherRadar({ map, maplibre, onRow: (row) => setStatus("weather", row.status, undefined, row.note) }, first.current));
    return () => { radar.current = null; r.dispose(); };
  }, [mapRef, glRef, mapReady, enabled, setStatus]);
  useEffect(() => { radar.current?.setOpacity(pct); }, [pct]);
}
