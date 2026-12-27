// useWeather — hooks the wind and temperature layers into the /data page:
// one controller for the life of the map, the rows' status lines, and the
// card a tap on open ground gives. Everything drawn is weatherLayers.ts.

import { useEffect, useRef, useState } from "react";
import type { Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import type { ClockOpts } from "../timeDisplay";
import type { UnitSystem } from "../units";
import type { TileKind } from "./fieldEngine";
import type { GfsStep } from "./gfs";
import type { WorkerLike } from "./fieldClient";
import { WeatherLayers, type WeatherLayersOptions, type WeatherState, type WeatherStatus } from "./weatherLayers";
import { tempLabel, weatherCard, weatherNote, windLabel, type WeatherCard } from "./weatherCard";

const ROW = { wind: "weather_wind", temp: "weather_temp" } as const;
const KINDS = ["wind", "temp"] as const;

export interface UseWeather extends Pick<WeatherState, "wind" | "temp" | "windLabels" | "tempLabels" | "windPct" | "tempPct" | "terrain" | "hidden"> {
  map: MapLibreMap | null;
  maplibre: WeatherLayersOptions["maplibre"] | null;
  ready: boolean;
  units: UnitSystem;
  /** the site's clock setting; a new value rewrites the times */
  clock: ClockOpts["mode"];
  setStatus: (id: string, status: "off" | "loading" | "active" | "error", count?: number, note?: string) => void;
  /** Called for a tap nothing else claimed. `claim` is null when the tap belongs to something else; else it puts the card up. */
  claim: (e: MapMouseEvent) => ((card: WeatherCard) => void) | null;
  /** set while a field is loaded: the card for a place, for a tap that another layer answers (3D clouds) */
  readRef?: { current: ((lon: number, lat: number) => Promise<WeatherCard | null>) | null };
}

/** Returns the hour on screen (for the legend), or null while nothing is loaded. */
export function useWeather(o: UseWeather): GfsStep | null {
  const ctl = useRef<WeatherLayers | null>(null);
  const latest = useRef(o);
  latest.current = o;
  const [st, setSt] = useState<Record<TileKind, WeatherStatus>>({ wind: { kind: "off" }, temp: { kind: "off" } });
  const any = o.wind || o.temp;

  useEffect(() => {
    if (!o.map || !o.ready || !any || !o.maplibre) return;
    const map = o.map;
    const layers = (ctl.current = new WeatherLayers({
      map, maplibre: o.maplibre,
      makeWorker: () => new Worker(new URL("./fieldWorker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike,
      onStatus: (k, s) => setSt((prev) => ({ ...prev, [k]: s })),
    }));
    const read = async (lon: number, lat: number): Promise<WeatherCard | null> => {
      const step = layers.step, p = step && (await layers.at(lon, lat));
      return p ? weatherCard(p, step, latest.current.units, { mode: latest.current.clock }) : null;
    };
    const readRef = latest.current.readRef;
    if (readRef) readRef.current = read;
    // a tap is answered AFTER every feature on the map has had its say, the 3D clouds included (they wait one turn)
    const onClick = (e: MapMouseEvent) => {
      window.setTimeout(() => window.setTimeout(() => {
        const show = latest.current.claim(e);
        if (show) read(e.lngLat.lng, e.lngLat.lat).then((card) => { if (card) show(card); }, (err) => console.debug("[weather] reading skipped:", err));
      }, 0), 0);
    };
    map.on("click", onClick);
    return () => {
      ctl.current = null;
      if (readRef?.current === read) readRef.current = null;
      try { map.off("click", onClick); } catch (e) { console.debug("[weather] map already gone:", e); }
      layers.dispose();
      setSt({ wind: { kind: "off" }, temp: { kind: "off" } });
    };
  }, [o.map, o.maplibre, o.ready, any]);

  useEffect(() => {
    ctl.current?.set({
      wind: o.wind, temp: o.temp, windLabels: o.windLabels, tempLabels: o.tempLabels, windPct: o.windPct, tempPct: o.tempPct,
      windText: windLabel, tempText: (c) => tempLabel(c, o.units), unitsKey: o.units,
      terrain: o.terrain, hidden: o.hidden,
    });
  }, [o.map, o.maplibre, o.ready, o.wind, o.temp, o.windLabels, o.tempLabels, o.windPct, o.tempPct, o.units, o.terrain, o.hidden]);

  const { setStatus, units, clock } = o;
  useEffect(() => {
    for (const k of KINDS) {
      const s = st[k];
      if (s.kind === "ok") setStatus(ROW[k], "active", undefined, weatherNote(k, s.step, units, { mode: clock }));
      else if (s.kind === "error") setStatus(ROW[k], "error", undefined, "NOAA's forecast files did not answer; trying again every few minutes");
      else if (s.kind === "loading") setStatus(ROW[k], "loading", undefined, "getting NOAA's latest forecast");
      else setStatus(ROW[k], "off");
    }
  }, [st, units, clock, setStatus]);

  const w = st.wind.kind === "ok" ? st.wind.step : st.temp.kind === "ok" ? st.temp.step : null;
  return w;
}
