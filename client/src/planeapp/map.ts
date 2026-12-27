// The globe and its layers, set up as the website's own map: the same imagery and
// colours, borders, planes, 3D track and filed route.
import maplibregl, { type Map as MlMap } from "maplibre-gl";
import { AirLayer, AIR_3D_MIN_ZOOM, pickNearestAircraftScreen, pickNearestAircraftScreenMercator } from "@/lib/air/airLayer";
import { FlightTrackLayer } from "@/lib/air/flightTrackLayer";
import { ESRI_IMAGERY_TILES } from "@/lib/baseImagery";
import { DEFAULT_SKY } from "@/lib/globeAtmosphere";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { IMAGERY_PIN_MAXZOOM, baseMapMotionOptions, baseRasterPaint } from "@/render/mapBaseConfig";
import { FleetLayer } from "./fleetLayer";
import type { FleetFrame } from "./fleetCore";

export const CREDIT = "Imagery © Esri, Maxar, Earthstar Geographics. Planes: adsb.lol, adsb.fi. Routes: FAA. Borders: Natural Earth. Time zones: timezone-boundary-builder";
export type Pick = { seq: number; kind: "fleet" | "air"; i: number };

export interface MapView {
  map: MlMap;
  track: FlightTrackLayer;
  setFleet(f: FleetFrame): void;
  fleetEasing(): boolean;
  showZones(on: boolean): void;
  /** the stretches without signal, joined by a dashed line on the ground */
  setGaps(lines: [number, number][][]): void;
  /** the filed route from far out, where its 3D line is too thin to see */
  setRoute(points: [number, number][]): void;
  /** a plane is selected: the others step back */
  focus(on: boolean): void;
  onPick(fn: (p: Pick | null) => void): void;
  onStyle(fn: () => void): void;
}
export interface MapOpts { tiles?: boolean; ratio?: number; base?: string; now?: () => number }

export function createMap(container: HTMLElement, { tiles = true, ratio = 2, base = "", now = () => Date.now() / 1000 }: MapOpts = {}): MapView {
  const paint = baseRasterPaint({ "raster-saturation": 0.18, "raster-contrast": 0.12 }) as any;
  const map = new maplibregl.Map({
    container, maxPitch: 84, renderWorldCopies: false, maxTileCacheZoomLevels: 8, ...baseMapMotionOptions(),
    // three device pixels per point cost the phone 2.25 times the work of two, for no visible gain
    pixelRatio: Math.min(window.devicePixelRatio || 1, ratio),
    center: [-96.77, 37.5], zoom: 3, attributionControl: false,
    style: {
      version: 8, projection: { type: "globe" }, sky: DEFAULT_SKY,
      sources: {
        ...(tiles ? {
          imagery: { type: "raster", tiles: [ESRI_IMAGERY_TILES], tileSize: 256 },
          "imagery-pin": { type: "raster", tiles: [ESRI_IMAGERY_TILES], tileSize: 256, maxzoom: IMAGERY_PIN_MAXZOOM },
        } : {}),
        // fetched and cut into tiles by the map's own worker
        borders: { type: "geojson", data: `${base}/api/data/boundaries` },
        gaps: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
        route: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
      },
      layers: [
        { id: "bg", type: "background", paint: { "background-color": tiles ? "#050a13" : "#0a1628" } },
        ...(tiles ? ["imagery-pin", "imagery"].map((id) => ({ id, type: "raster" as const, source: id, paint })) : []),
        { id: "borders", type: "line", source: "borders", paint: { "line-color": "rgba(179,194,216,0.55)", "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.7, 8, 1.6] } },
        { id: "gaps", type: "line", source: "gaps", layout: { "line-cap": "round" }, paint: { "line-color": "rgba(238,243,251,0.8)", "line-width": 2, "line-dasharray": [1.2, 2.2] } },
        { id: "route", type: "line", source: "route", maxzoom: 6.5, layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "rgba(179,194,216,0.95)", "line-width": 2, "line-opacity": ["interpolate", ["linear"], ["zoom"], 5.5, 1, 6.5, 0] } },
      ],
    },
  });
  map.touchZoomRotate.enableRotation();
  map.touchPitch.enable();

  const fleet = new FleetLayer(now), air = new AirLayer({ id: "aircraft-3d" }), track = new FlightTrackLayer({ id: "flight-track-3d" });
  let zonesOn = false, ready = false, seq = 0, gaps: [number, number][][] = [], route: [number, number][][] = [];
  const put = (id: string, lines: [number, number][][]) => { if (ready) (map.getSource(id) as any)?.setData({ type: "FeatureCollection", features: lines.map((coordinates) => ({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates } })) }); };
  const zones = () => {
    if (!ready) return;
    if (zonesOn && !map.getSource("zones")) {
      map.addSource("zones", { type: "geojson", data: `${base}/tz/timezone_lines.json` });
      map.addLayer({ id: "zones", type: "line", source: "zones", paint: { "line-color": "rgba(251,178,76,0.75)", "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.8, 8, 1.8] } }, map.getLayer(fleet.id) ? fleet.id : undefined);
    } else if (map.getLayer("zones")) map.setLayoutProperty("zones", "visibility", zonesOn ? "visible" : "none");
  };
  // fires as soon as the style is in, and again when the phone gives back a graphics
  // context that it dropped while the app was in the background
  const again: (() => void)[] = [];
  map.on("style.load", () => {
    ready = true;
    for (const l of [fleet, air, track]) if (!map.getLayer(l.id)) map.addLayer(l);
    // the selected plane's lines lie over the other planes and under its own track
    for (const id of ["route", "gaps"]) map.moveLayer(id, track.id);
    zones(); put("gaps", gaps); put("route", route); again.forEach((f) => f());
  });
  return {
    map, track, onStyle: (fn) => { again.push(fn); }, fleetEasing: () => fleet.easing(),
    setFleet(f) { seq = f.seq; fleet.setFrame(f); air.setInstances(f.air, f.airGroups); air.setTickTime(); },
    setGaps(l) { if (!l.length && !gaps.length) return; gaps = l; put("gaps", l); }, setRoute(p) { route = p.length > 1 ? [p] : []; put("route", route); }, focus(on) { fleet.stepBack(on); },
    showZones(on) { zonesOn = on; zones(); },
    onPick(fn) {
      map.on("click", (e) => {
        const { x, y } = e.point, tol = 26;
        if (map.getZoom() < AIR_3D_MIN_ZOOM) { const i = fleet.pick(x, y, tol); return fn(i < 0 ? null : { seq: fleet.seq, kind: "fleet", i }); }
        const cv = map.getCanvas(), w = cv.clientWidth || 1, h = cv.clientHeight || 1, dt = air.getGlideDtSec();
        const globe = air.getGlobeProjection(), merc = air.getMercatorProjection();
        const i = globe ? pickNearestAircraftScreen(air.getInstances(), globe, x, y, w, h, tol, dt)
          : merc ? pickNearestAircraftScreenMercator(air.getInstances(), merc, 1, x, y, w, h, tol, dt) : -1;
        fn(i < 0 ? null : { seq, kind: "air", i });
      });
    },
  };
}

export const mercOf = (lon: number, lat: number) => lonLatToMercator(lon, lat);
