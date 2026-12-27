// The wind and temperature layers on a stand-in map. Run: npx tsx --test client/src/lib/weather/weatherLayers.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// the hourly check uses the page's timers
Object.assign(globalThis, { window: { setInterval, clearInterval } });

import type { WorkerReply, WorkerRequest } from "./fieldWorker.ts";
import type { WorkerLike } from "./fieldClient.ts";
import { WX_LABELS, WX_LAYER, WX_PROTOCOL, WeatherLayers, fieldOpacity, labelFeatures, type WeatherState, type WeatherStatus } from "./weatherLayers.ts";

const NOW = Date.UTC(2026, 11, 27, 21, 5);
const STEP = { runMs: Date.UTC(2026, 11, 27, 12), fhour: 9, validMs: Date.UTC(2026, 11, 27, 21) };

class FakeWorker implements WorkerLike {
  onmessage: ((e: MessageEvent<WorkerReply>) => void) | null = null;
  onerror: ((e: ErrorEvent) => void) | null = null;
  asked: WorkerRequest[] = [];
  stopped = false;
  constructor(private readonly fail = false) {}
  postMessage(m: WorkerRequest): void {
    this.asked.push(m);
    const reply: WorkerReply = m.type === "load" ? (this.fail ? { id: m.id, ok: false, error: "HTTP 503" } : { id: m.id, ok: true, step: STEP, host: "h" })
      : m.type === "point" ? { id: m.id, ok: true, point: { lon: m.lon, lat: m.lat, windMs: 5, windFrom: 225, tempC: 3 } }
      : { id: m.id, ok: true };
    queueMicrotask(() => { if (!this.stopped) this.onmessage?.({ data: reply } as MessageEvent<WorkerReply>); });
  }
  terminate(): void { this.stopped = true; }
}

class FakeMap {
  layers: any[] = [{ id: "imagery", type: "raster" }, { id: "borders", type: "line" }, { id: "aircraft-sym", type: "symbol" }];
  sources = new Map<string, any>();
  events: string[] = [];
  handlers = new Map<string, Set<() => void>>();
  getCanvas() { return { parentElement: null, nextElementSibling: null }; }
  getStyle() { return { layers: this.layers }; }
  getLayer(id: string) { return this.layers.find((l) => l.id === id); }
  addLayer(l: any, before?: string) { const i = before ? this.layers.findIndex((x) => x.id === before) : -1; this.layers.splice(i < 0 ? this.layers.length : i, 0, l); }
  removeLayer(id: string) { this.layers = this.layers.filter((l) => l.id !== id); }
  addSource(id: string, s: any) { this.sources.set(id, { ...s, setTiles(t: string[]) { this.tiles = t; }, setData(d: any) { this.data = d; } }); }
  getSource(id: string) { return this.sources.get(id); }
  removeSource(id: string) { this.sources.delete(id); }
  setPaintProperty(id: string, k: string, v: unknown) { this.getLayer(id).paint[k] = v; }
  on(e: string, f: () => void) { this.events.push(e); (this.handlers.get(e) ?? this.handlers.set(e, new Set()).get(e)!).add(f); }
  off(e: string, f: () => void) { this.handlers.get(e)?.delete(f); }
  fire(e: string) { this.handlers.get(e)?.forEach((f) => f()); }
  triggerRepaint() {}
}

function rig(fail = false) {
  const map = new FakeMap(), worker = new FakeWorker(fail), status: Array<[string, WeatherStatus["kind"]]> = [], protocols = new Set<string>(), frames = new Set<unknown>();
  const w = new WeatherLayers({
    map: map as never,
    maplibre: { addProtocol: (n) => void protocols.add(n), removeProtocol: (n) => void protocols.delete(n) },
    makeWorker: () => worker,
    onStatus: (k, s) => void status.push([k, s.kind]),
    loop: { register: (f: unknown) => { frames.add(f); return () => void frames.delete(f); } } as never,
    now: () => NOW,
  });
  const base: WeatherState = {
    wind: false, temp: false, windLabels: true, tempLabels: true, windPct: 85, tempPct: 75,
    windText: (ms) => `${Math.round(ms)}`, tempText: (c) => `${Math.round(c)}`, unitsKey: "imperial", terrain: false, hidden: false,
  };
  return { map, worker, status, protocols, frames, w, base };
}
const settle = () => new Promise((r) => setTimeout(r, 5));

test("nothing is created until a layer is switched on", () => {
  const r = rig();
  r.w.set(r.base);
  assert.equal(r.worker.asked.length, 0);
  assert.equal(r.map.sources.size + r.protocols.size + r.frames.size, 0);
  r.w.dispose();
});

test("both on: fields under everything live, one hour for both, numbers on their own layers", async () => {
  const r = rig();
  r.w.set({ ...r.base, wind: true, temp: true });
  await settle();
  const order = r.map.layers.map((l) => l.id);
  assert.ok(order.indexOf(WX_LAYER.wind) > order.indexOf("imagery") && order.indexOf(WX_LAYER.wind) < order.indexOf("borders"));
  assert.ok(order.indexOf(WX_LAYER.temp) < order.indexOf("aircraft-sym"));
  assert.ok(order.includes(WX_LABELS.wind) && order.includes(WX_LABELS.temp));
  assert.match(r.map.getSource(WX_LAYER.wind).tiles[0], new RegExp(`^${WX_PROTOCOL}://wind/\\d+-9/`));
  const loads = r.worker.asked.filter((m) => m.type === "load") as Array<Extract<WorkerRequest, { type: "load" }>>;
  assert.deepEqual(loads.map((l) => l.step), [null, STEP], "the second layer joins the first one's hour and run");
  assert.deepEqual(r.status.filter(([, k]) => k === "ok").map(([k]) => k), ["wind", "temp"]);
  r.w.dispose();
});

test("the arrows are fixed to the MAP and point where the air goes: turning or tilting the map keeps them right", async () => {
  const r = rig();
  r.w.set({ ...r.base, wind: true });
  await settle();
  const l = r.map.getLayer(WX_LABELS.wind).layout;
  assert.equal(l["icon-rotation-alignment"], "map");
  assert.equal(l["icon-pitch-alignment"], "map");
  assert.equal(l["icon-ignore-placement"], true);
  assert.equal(l["icon-allow-overlap"], true);
  const f = labelFeatures("wind", [{ lon: 1, lat: 2, windMs: 6, windFrom: 225, tempC: null }, { lon: 1, lat: 2, windMs: null, windFrom: null, tempC: 1 }], r.base).features;
  assert.equal(f.length, 1, "no reading, no arrow");
  assert.equal((f[0].properties as { rot: number }).rot, 45, "a southwest wind blows toward the northeast");
  r.w.dispose();
});

test("no camera event redraws anything; a style rebuild puts the layers back", async () => {
  const r = rig();
  r.w.set({ ...r.base, wind: true, temp: true });
  await settle();
  for (const e of ["zoomend", "moveend", "move", "idle", "rotate", "pitch", "dragend", "zoom"]) assert.ok(!r.map.events.includes(e), e);
  r.map.layers = r.map.layers.slice(0, 1); r.map.sources.clear();
  r.map.fire("styledata");
  assert.ok(r.map.getLayer(WX_LAYER.wind) && r.map.getLayer(WX_LAYER.temp) && r.map.getLayer(WX_LABELS.wind));
  r.w.dispose();
});

test("the sliders and the number switches act on the layers in place", async () => {
  const r = rig();
  r.w.set({ ...r.base, wind: true });
  await settle();
  r.w.set({ ...r.base, wind: true, windPct: 40, windLabels: false });
  assert.deepEqual(r.map.getLayer(WX_LAYER.wind).paint["raster-opacity"], fieldOpacity(40));
  assert.equal(fieldOpacity(40)[4], 0.4);
  assert.equal(r.map.getLayer(WX_LABELS.wind), undefined);
  assert.equal(r.worker.asked.filter((m) => m.type === "load").length, 1, "nothing is downloaded again");
  r.w.dispose();
});

test("off gives everything back", async () => {
  const r = rig();
  r.w.set({ ...r.base, wind: true, temp: true });
  await settle();
  assert.equal(r.frames.size, 2);
  r.w.set({ ...r.base, wind: true });
  assert.equal(r.map.getLayer(WX_LAYER.temp), undefined);
  assert.ok(r.map.getLayer(WX_LAYER.wind));
  r.w.set(r.base);
  assert.deepEqual(r.map.layers.map((l) => l.id), ["imagery", "borders", "aircraft-sym"]);
  assert.equal(r.map.sources.size + r.protocols.size + r.frames.size + (r.map.handlers.get("styledata")?.size ?? 0), 0);
  assert.ok(r.worker.stopped);
  assert.deepEqual(r.status.slice(-1), [["wind", "off"]]);
  r.w.dispose();
});

test("NOAA not answering is said plainly, with nothing half-drawn", async () => {
  const r = rig(true);
  r.w.set({ ...r.base, temp: true });
  await settle();
  assert.deepEqual(r.status, [["temp", "loading"], ["temp", "error"]]);
  assert.equal(r.map.getLayer(WX_LAYER.temp), undefined);
  assert.equal(await r.w.at(0, 0), null);
  r.w.dispose();
});

test("wiring: the page uses it, and the old picture tiles and shared sampling are gone", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const weatherStep = useWeather\(\{/);
  assert.match(page, /<WeatherLegend wind=/);
  assert.doesNotMatch(page, /wxtile|weather\/grid|wx-wind_new|OpenWeatherMap (free|GLOBAL)/);
  const routes = readFileSync(new URL("../../../../server/routes.ts", import.meta.url), "utf8");
  assert.doesNotMatch(routes, /OPENWEATHERMAP_KEY/);
  const reg = JSON.parse(readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8")) as { layers: Array<{ id: string; field?: boolean; source: string; description: string; requiresEnv?: string[] }> };
  for (const id of ["weather_wind", "weather_temp"]) {
    const l = reg.layers.find((x) => x.id === id)!;
    assert.ok(l.field && l.source.includes("NOAA") && !l.requiresEnv);
    assert.match(l.description, /forecast.*not station readings/, `${id} says it is a forecast`);
    assert.match(l.description, /above the ground/, `${id} says its height`);
  }
});

test("page wiring: arrows rest with every other mark when the Earth is far away, and a reading never moves the map", () => {
  const src = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(src, /hidden: spaceActive \|\| earthFar/);
  assert.match(src, /if \(isFar !== wasFar\) setEarthFar\(isFar\);/);
  assert.match(src, /OWN_CAMERA_KINDS = new Set<string>\(\[[^\]]*"weather"/);
});

test("page wiring: the weather comes last on a tap", () => {
  const src = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  const claim = src.slice(src.indexOf("const claimWeatherTap ="), src.indexOf("const weatherStep = useWeather("));
  assert.match(claim, /if \(taken\(oe\) \|\| spaceActiveRef\.current\) return null;/, "what was picked, or a list to choose from");
  assert.match(claim, /oe\?\.__vtSea\)\.then\(\(sea\) => \{\s+if \(sea \|\| taken\(oe\)/, "a sea reading here, or anything that answered meanwhile");
  assert.match(readFileSync(new URL("../salinity/useSalinity.ts", import.meta.url), "utf8"), /__vtSea = found\.then/);
});

test("page wiring: switching both layers off closes an open reading", () => {
  const src = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(src, /if \(!weatherOn && detailRef\.current\?\.kind === "weather"\) \{ setDetail\(null\); setDetailMin\(false\); \}/);
});

test("page wiring: with the 3D clouds on, one tap gives one card with both", () => {
  const src = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  const cloud = src.slice(src.indexOf("const claimCloudTap ="), src.indexOf("useClouds3d({"));
  assert.match(cloud, /const read = weatherReadRef\.current;\s+if \(!read\) return setDetail\(card\);/);
  assert.match(cloud, /setDetail\(w \? withSky\(w, card\) : card\)/);
  assert.match(src, /claim: claimWeatherTap, readRef: weatherReadRef/);
  assert.match(readFileSync(new URL("./useWeather.ts", import.meta.url), "utf8"), /setTimeout\(\(\) => window\.setTimeout\(/, "the clouds answer one turn after the tap, the weather one later");
});
