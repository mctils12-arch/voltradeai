// The globe and its layers, set up as the website's own map: the same imagery and
// colours, borders, planes, 3D track and filed route.
import maplibregl, { type GeoJSONSource, type Map as MlMap, type RasterLayerSpecification } from "maplibre-gl";
import { AirLayer, AIR_3D_MIN_ZOOM, pickNearestAircraftScreen, pickNearestAircraftScreenMercator } from "@/lib/air/airLayer";
import { FlightTrackLayer } from "@/lib/air/flightTrackLayer";
import { ESRI_IMAGERY_TILES } from "@/lib/baseImagery";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { installGroundFill } from "@/lib/groundFill";
import { createMatcher, installPhotoTone } from "@/lib/photoTone";
import { DEFAULT_SKY } from "@/lib/globeAtmosphere";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { IMAGERY_PIN_MAXZOOM, baseMapMotionOptions, baseRasterPaint } from "@/render/mapBaseConfig";
import type { AirportRow } from "./airports";
import { GLYPHS, coverNames, hideAirports, showDetails, type Box } from "./details";
import { tokenColor } from "@/lib/designTokens";
import { FleetLayer } from "./fleetLayer";
import type { FleetFrame } from "./fleetCore";

export type Pick = { seq: number; kind: "fleet" | "air"; i: number };
export type Spot = { x: number; y: number };

/** an airport at one end of the shown flight */
export interface Port { code: string; name: string; lat: number; lon: number }

export interface MapView {
  map: MlMap;
  track: FlightTrackLayer;
  setFleet(f: FleetFrame): void;
  fleetEasing(): boolean;
  /** where a spot on the ground is on the screen, or null; mercator in, points out */
  spot(mx: number, my: number, w: number, h: number): { x: number; y: number } | null;
  showZones(on: boolean): void;
  /** place names, state lines, roads and airports */
  showDetails(on: boolean): void;
  /** the airports at the ends of the shown flight */
  setPorts(p: Port[]): void;
  /** the stretches without signal, joined by a dashed line on the ground */
  setGaps(lines: [number, number][][]): void;
  /** the filed route from far out, where its 3D line is too thin to see */
  setRoute(points: [number, number][]): void;
  /** where the page's own labels and buttons are, so that the map's names stay out from under them */
  setCover(boxes: Box[]): void;
  /** the fleet's past flights, end to end, behind the Fleet screen */
  setPast(lines: [number, number][][]): void;
  /** the site's large and medium airports, fetched once */
  airports(): Promise<readonly AirportRow[]>;
  /** its small fields, for the search */
  fields(): Promise<readonly AirportRow[]>;
  /** a plane is selected: the others step back */
  focus(on: boolean): void;
  onPick(fn: (p: Pick | null, at: Spot) => void): void;
  onStyle(fn: () => void): void;
}
export interface MapOpts { tiles?: boolean; ratio?: number; base?: string; now?: () => number }

export function createMap(container: HTMLElement, { tiles = true, ratio = 2, base = "", now = () => Date.now() / 1000 }: MapOpts = {}): MapView {
  const paint = baseRasterPaint({ "raster-saturation": 0.18, "raster-contrast": 0.12 }) as RasterLayerSpecification["paint"];
  const map = new maplibregl.Map({
    container, maxPitch: 84, renderWorldCopies: false, maxTileCacheZoomLevels: 8, ...baseMapMotionOptions(),
    // three device pixels per point cost the phone 2.25 times the work of two, for no visible gain
    pixelRatio: Math.min(surfacePixelRatio(), ratio),
    center: [-81.8, 34.8], zoom: container.clientWidth > 900 ? 4.4 : 3.35, pitch: 40, attributionControl: false,
    style: {
      version: 8, glyphs: GLYPHS, projection: { type: "globe" }, sky: DEFAULT_SKY,
      sources: {
        ...(tiles ? {
          imagery: { type: "raster", tiles: [ESRI_IMAGERY_TILES], tileSize: 256 },
          "imagery-pin": { type: "raster", tiles: [ESRI_IMAGERY_TILES], tileSize: 256, maxzoom: IMAGERY_PIN_MAXZOOM },
        } : {}),
        // fetched and cut into tiles by the map's own worker
        borders: { type: "geojson", data: `${base}/api/data/boundaries` },
        gaps: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
        past: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
        route: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
        ports: { type: "geojson", data: { type: "FeatureCollection", features: [] } },
      },
      layers: [
        { id: "bg", type: "background", paint: { "background-color": tiles ? "rgb(5,10,19)" : "rgb(10,22,40)" } },
        ...(tiles ? ["imagery-pin", "imagery"].map((id) => ({ id, type: "raster" as const, source: id, paint })) : []),
        { id: "borders", type: "line", source: "borders", paint: { "line-color": "rgba(179,194,216,0.55)", "line-width": ["interpolate", ["linear"], ["zoom"], 2, 0.7, 8, 1.6], "line-opacity": ["interpolate", ["linear"], ["zoom"], 5, 1, 6, 0] } },
        { id: "past", type: "line", source: "past", layout: { "line-cap": "round" }, paint: { "line-color": tokenColor("--accent-bright"), "line-width": 1.8, "line-opacity": 0.85 } },
        { id: "past-dot", type: "circle", source: "past", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-radius": 3.2, "circle-color": tokenColor("--accent-bright") } },
        { id: "gaps", type: "line", source: "gaps", layout: { "line-cap": "round" }, paint: { "line-color": "rgba(238,243,251,0.8)", "line-width": 2, "line-dasharray": [1.2, 2.2] } },
        { id: "route", type: "line", source: "route", maxzoom: 6.5, layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": "rgba(179,194,216,0.95)", "line-width": 2, "line-opacity": ["interpolate", ["linear"], ["zoom"], 5.5, 1, 6.5, 0] } },
        { id: "ports", type: "circle", source: "ports", paint: { "circle-radius": 5, "circle-color": "rgb(5,10,19)", "circle-stroke-color": "rgb(238,243,251)", "circle-stroke-width": 2 } },
      ],
    },
  });
  // as on the website's map: coarse ground first, then the sharp tiles, all in one tone
  if (tiles) installGroundFill(map, "imagery", (tm) => installPhotoTone(tm, createMatcher((map as unknown as { painter?: { context?: Parameters<typeof createMatcher>[0] } }).painter?.context)));
  // Seen from far, the sea is a shade darker in each finer level of the photo, so two levels side by side
  // drew a straight edge across it. While that costs few tiles, the whole view takes one level.
  const oneLevel = () => { const s = map.getSource("imagery") as { calculateTileZoom?: (middle: number) => number } | undefined; if (s) s.calculateTileZoom = map.getZoom() < 7.5 && map.getPitch() <= 45 ? (middle) => middle : undefined; };
  map.on("move", oneLevel); map.on("style.load", oneLevel);
  map.touchZoomRotate.enableRotation();
  map.touchPitch.enable();

  const fleet = new FleetLayer(now), air = new AirLayer({ id: "aircraft-3d" }), track = new FlightTrackLayer({ id: "flight-track-3d" });
  let zonesOn = false, detailsOn = false, ports: Port[] = [], ready = false, seq = 0, gaps: [number, number][][] = [], route: [number, number][][] = [], past: [number, number][][] = [], list: Promise<readonly AirportRow[]> | null = null;
  const put = (id: string, lines: [number, number][][]) => { if (ready) (map.getSource(id) as GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: lines.flatMap((c) => [...(id === "past" ? [c[0], c[c.length - 1]].map((coordinates) => ({ type: "Feature" as const, properties: {}, geometry: { type: "Point" as const, coordinates } })) : []), { type: "Feature" as const, properties: {}, geometry: { type: "LineString" as const, coordinates: c } }]) }); };
  const airports = () => (list ??= fetch(`${base}/planeapp/airports.json`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() as Promise<AirportRow[]>; }).catch((e) => { list = null; throw e; }));
  const fields = async (): Promise<readonly AirportRow[]> => { const r = await fetch(`${base}/planeapp/fields.json`); if (!r.ok) throw new Error(`HTTP ${r.status}`); return ((await r.json()) as { features: { properties: { c: string; n: string; o?: string }; geometry: { coordinates: [number, number] } }[] }).features.map((f): AirportRow => [f.properties.o ?? f.properties.c, f.properties.n, f.geometry.coordinates[1], f.geometry.coordinates[0], 0, f.properties.o && f.properties.c]); };
  const putPorts = () => { if (!ready) return; hideAirports(map, ports.map((p) => p.code)); (map.getSource("ports") as GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: ports.map((p) => ({ type: "Feature", properties: { code: p.code }, geometry: { type: "Point", coordinates: [p.lon, p.lat] } })) }); };
  const details = () => { if (!ready || (!detailsOn && !map.getLayer("states"))) return; showDetails(map, detailsOn, base, map.getLayer("zones") ? "zones" : fleet.id, air.id, airports); hideAirports(map, ports.map((p) => p.code)); };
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
    for (const id of ["past", "past-dot", "route", "gaps", "ports"]) map.moveLayer(id, track.id);
    details(); zones(); put("gaps", gaps); put("route", route); put("past", past); putPorts(); again.forEach((f) => f());
  });
  return {
    map, track, onStyle: (fn) => { again.push(fn); }, fleetEasing: () => fleet.easing(), spot: (mx, my, w, h) => fleet.spot(mx, my, w, h),
    setFleet(f) { seq = f.seq; fleet.setFrame(f); air.setInstances(f.air, f.airGroups); air.setTickTime(); },
    setGaps(l) { if (!l.length && !gaps.length) return; gaps = l; put("gaps", l); }, setRoute(p) { route = p.length > 1 ? [p] : []; put("route", route); }, focus(on) { fleet.stepBack(on); },
    setPast(l) { if (!l.length && !past.length) return; past = l; put("past", l); }, airports, fields,
    showDetails(on) { detailsOn = on; details(); },
    setCover(boxes) { if (ready && detailsOn) coverNames(map, boxes); },
    setPorts(p) { ports = p.filter((q, i) => q.code && p.findIndex((r) => r.code === q.code) === i); putPorts(); },
    showZones(on) { zonesOn = on; zones(); },
    onPick(fn) {
      map.on("click", (e) => {
        const { x, y } = e.point, tol = 26;
        if (map.getZoom() < AIR_3D_MIN_ZOOM) { const i = fleet.pick(x, y, tol); return fn(i < 0 ? null : { seq: fleet.seq, kind: "fleet", i }, { x, y }); }
        const cv = map.getCanvas(), w = cv.clientWidth || 1, h = cv.clientHeight || 1, dt = air.getGlideDtSec();
        const globe = air.getGlobeProjection(), merc = air.getMercatorProjection();
        const i = globe ? pickNearestAircraftScreen(air.getInstances(), globe, x, y, w, h, tol, dt)
          : merc ? pickNearestAircraftScreenMercator(air.getInstances(), merc, 1, x, y, w, h, tol, dt) : -1;
        fn(i < 0 ? null : { seq, kind: "air", i }, { x, y });
      });
    },
  };
}

export const mercOf = (lon: number, lat: number) => lonLatToMercator(lon, lat);
