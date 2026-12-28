// mapViewMemory.test.ts — brief A1: the /data map opens with the view it was
// left in; first visit gets aircraft, ships, imagery, borders (country and state) and time zone lines.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  bootMapView, CAMERA_WRITE_DEBOUNCE_MS, FIRST_VISIT_LAYERS, LAYERS_WRITE_DEBOUNCE_MS, layersToSave,
  MAP_VIEW_KEY, MAP_VIEW_VERSION, MapViewWriter, onPageLeave, parseMapView, readCamera, readMapView, reconcileLayers,
  sanitizeCamera, serializeMapView, type KVStore, type TimerApi,
} from "./mapViewMemory";

function memStore(init: Record<string, string> = {}): KVStore & { data: Map<string, string>; sets: number } {
  const data = new Map(Object.entries(init));
  const s = {
    data, sets: 0,
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => { s.sets++; data.set(k, v); },
  };
  return s;
}

/** Manual clock: timers fire only when advance() passes them. */
function fakeTimers(): TimerApi & { advance(ms: number): void; pending(): number } {
  let now = 0;
  let seq = 0;
  const q = new Map<number, { at: number; fn: () => void }>();
  return {
    set(fn, ms) { const id = ++seq; q.set(id, { at: now + ms, fn }); return id; },
    clear(h) { q.delete(h as number); },
    advance(ms) {
      now += ms;
      for (const [id, t] of Array.from(q.entries()).sort((a, b) => a[1].at - b[1].at)) {
        if (t.at <= now && q.has(id)) { q.delete(id); t.fn(); }
      }
    },
    pending: () => q.size,
  };
}

const CAM = { lng: 30.5, lat: 50.4, zoom: 6.25, bearing: -20, pitch: 45 };

test("first visit: aircraft, ships, satellite imagery, country and state borders, time zone lines — and nothing else", () => {
  const b = bootMapView(null, { allOff: false, safe: false });
  assert.deepEqual(Object.keys(b.layers).sort(), ["aircraft", "boundaries", "boundaries_admin1", "imagery", "timezones", "vessels"]);
  assert.deepEqual([...FIRST_VISIT_LAYERS].sort(), ["aircraft", "boundaries", "boundaries_admin1", "imagery", "timezones", "vessels"]);
  assert.equal(b.camera, null);
  assert.equal(b.restored, false);
  assert.equal(b.persist, true);
});

test("every first-visit layer is live in the registry, and the reference lines are light", () => {
  const reg = JSON.parse(readFileSync(new URL("../../../datacore/layers.json", import.meta.url), "utf8")).layers as { id: string; status: string; costTier: string }[];
  for (const id of FIRST_VISIT_LAYERS) assert.equal(reg.find((l) => l.id === id)?.status, "live", id);
  for (const id of ["boundaries", "boundaries_admin1", "timezones"]) assert.equal(reg.find((l) => l.id === id)?.costTier, "light", id);
});

test("a browser that was here before the state borders became a default keeps its own set", () => {
  const rec = parseMapView(JSON.stringify({ v: MAP_VIEW_VERSION, layers: ["imagery", "aircraft", "vessels", "boundaries"], camera: null }));
  assert.deepEqual(Object.keys(bootMapView(rec, { allOff: false, safe: false }).layers).sort(), ["aircraft", "boundaries", "imagery", "vessels"]);
});

test("a stored record restores exactly its layers and camera", () => {
  const rec = parseMapView(JSON.stringify({ v: MAP_VIEW_VERSION, layers: ["terrain", "imagery", "trains"], camera: CAM }));
  assert.ok(rec);
  const b = bootMapView(rec, { allOff: false, safe: false });
  assert.deepEqual(b.layers, { imagery: true, terrain: true, trains: true });
  assert.deepEqual(b.camera, CAM);
  assert.equal(b.restored, true);
});

test("only the layers that were ON are named — an off layer can never be started by a restore", () => {
  const ids = layersToSave({ aircraft: true, vessels: false, sites: false, imagery: true }, []);
  assert.deepEqual(ids, ["aircraft", "imagery"]);
  const b = bootMapView({ v: MAP_VIEW_VERSION, layers: ids, camera: null }, { allOff: false, safe: false });
  assert.equal(b.layers.vessels, undefined);
  assert.equal(b.layers.sites, undefined);
});

test("harness all-off escape: imagery only, nothing restored, nothing persisted", () => {
  const rec = { v: MAP_VIEW_VERSION as 1, layers: ["aircraft", "terrain"], camera: CAM };
  const b = bootMapView(rec, { allOff: true, safe: false });
  assert.deepEqual(b.layers, { imagery: true });
  assert.equal(b.camera, null);
  assert.equal(b.persist, false);
});

test("safe mode (previous start crashed): stored view is not trusted — defaults, default camera", () => {
  const rec = { v: MAP_VIEW_VERSION as 1, layers: ["terrain", "weather"], camera: CAM };
  const b = bootMapView(rec, { allOff: false, safe: true });
  assert.deepEqual(Object.keys(b.layers).sort(), [...FIRST_VISIT_LAYERS].sort());
  assert.equal(b.camera, null);
  assert.equal(b.restored, false);
});

test("corrupt or foreign storage falls back to the defaults, never throws", () => {
  const bad = [
    "{not json", "null", "42", "[]", '"x"',
    JSON.stringify({ v: 2, layers: ["imagery"], camera: null }),            // another version
    JSON.stringify({ layers: ["imagery"] }),                                  // no version
    JSON.stringify({ v: 1, layers: "imagery" }),                              // wrong shape
    JSON.stringify({ v: 1, layers: ["imagery", 7] }),                         // non-string id
    JSON.stringify({ v: 1, layers: ["<script>"] }),                           // not an id
    JSON.stringify({ v: 1, layers: Array.from({ length: 401 }, (_, i) => `l${i}`) }), // absurd size
  ];
  for (const raw of bad) {
    assert.equal(parseMapView(raw), null, raw.slice(0, 40));
    const b = bootMapView(readMapView(memStore({ [MAP_VIEW_KEY]: raw })), { allOff: false, safe: false });
    assert.deepEqual(Object.keys(b.layers).sort(), [...FIRST_VISIT_LAYERS].sort(), raw.slice(0, 40));
  }
  // a store that throws on read (storage blocked) is a first visit
  const throwing: KVStore = { getItem: () => { throw new Error("SecurityError"); }, setItem: () => {} };
  assert.equal(readMapView(throwing), null);
});

test("a broken camera drops only the camera; the layers still restore", () => {
  for (const camera of [{ lng: "x", lat: 1, zoom: 2, bearing: 0, pitch: 0 }, { lng: NaN }, { lng: 1, lat: 2 }, 5]) {
    const rec = parseMapView(JSON.stringify({ v: 1, layers: ["aircraft"], camera }));
    assert.ok(rec, JSON.stringify(camera));
    assert.deepEqual(rec!.layers, ["aircraft"]);
    assert.equal(rec!.camera, null);
  }
  // Infinity does not survive JSON, but a direct call must still refuse it
  assert.equal(sanitizeCamera({ lng: Infinity, lat: 0, zoom: 1, bearing: 0, pitch: 0 }), null);
});

test("camera values are clamped into what the map accepts", () => {
  assert.deepEqual(sanitizeCamera({ lng: 190, lat: 89, zoom: 40, bearing: 270, pitch: 120 }),
    { lng: -170, lat: 85, zoom: 24, bearing: -90, pitch: 84 });
  assert.deepEqual(sanitizeCamera({ lng: -190, lat: -89, zoom: -9, bearing: -180, pitch: -3 }),
    { lng: 170, lat: -85, zoom: -2, bearing: 180, pitch: 0 });
});

test("removed layer ids are dropped once the registry loads; held ids are kept but not started", () => {
  const registry = [
    { id: "imagery", status: "live" }, { id: "aircraft", status: "live" },
    { id: "vessels", status: "awaiting_key" }, { id: "boundaries", status: "live" }, { id: "trains", status: "down" },
  ];
  const opening = { imagery: true, aircraft: true, vessels: true, boundaries: true, trains: true, retired_layer: true, sites: false };
  const r = reconcileLayers(opening, registry);
  assert.deepEqual(r.enabled, { imagery: true, aircraft: true, boundaries: true, sites: false });
  assert.deepEqual(r.held, ["trains", "vessels"]);
  // saving keeps the held wishes (they come back when the feed is live) and not the removed id
  const ids = new Set(registry.map((x) => x.id));
  assert.deepEqual(layersToSave(r.enabled, r.held, ids), ["aircraft", "boundaries", "imagery", "trains", "vessels"]);
  // nothing to change → the same object (React bails out of the re-render)
  const clean = { imagery: true, aircraft: true };
  assert.equal(reconcileLayers(clean, registry).enabled, clean);
  // an empty registry (not loaded) changes nothing
  assert.equal(reconcileLayers(opening, []).enabled, opening);
});

test("writer: first visit writes the defaults once, after the debounce", () => {
  const store = memStore();
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: FIRST_VISIT_LAYERS, camera: null }, t);
  w.setLayers([...FIRST_VISIT_LAYERS]);
  assert.equal(store.sets, 0, "nothing written before the debounce");
  t.advance(LAYERS_WRITE_DEBOUNCE_MS);
  assert.equal(store.sets, 1);
  assert.deepEqual(readMapView(store)?.layers, [...FIRST_VISIT_LAYERS].sort());
  w.setLayers([...FIRST_VISIT_LAYERS]);
  t.advance(LAYERS_WRITE_DEBOUNCE_MS);
  assert.equal(store.sets, 1, "same bytes are not written again");
});

test("writer: a restored boot that changes nothing writes nothing", () => {
  const rec = { v: MAP_VIEW_VERSION as 1, layers: ["aircraft", "imagery"], camera: CAM };
  const store = memStore({ [MAP_VIEW_KEY]: serializeMapView(rec) });
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: rec.layers, camera: rec.camera }, t);
  w.setLayers(["imagery", "aircraft"]);
  w.setCamera({ ...CAM });
  t.advance(10_000);
  w.flush();
  assert.equal(store.sets, 0);
});

test("writer: rapid toggles coalesce into one write", () => {
  const store = memStore();
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: ["imagery"], camera: null }, t);
  w.setLayers(["imagery", "aircraft"]);
  t.advance(100);
  w.setLayers(["imagery", "aircraft", "terrain"]);
  t.advance(100);
  w.setLayers(["imagery", "terrain"]);
  t.advance(LAYERS_WRITE_DEBOUNCE_MS);
  assert.equal(store.sets, 1);
  assert.deepEqual(readMapView(store)?.layers, ["imagery", "terrain"]);
});

test("writer: a moving camera is written once it stops, not once per sample", () => {
  const store = memStore();
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: ["imagery"], camera: null }, t);
  w.setLayers(["imagery"]);
  t.advance(LAYERS_WRITE_DEBOUNCE_MS);
  const base = store.sets;
  // a 5 s pan sampled every second: each sample moves
  for (let i = 0; i < 5; i++) { w.setCamera({ ...CAM, lng: CAM.lng + i }); t.advance(1000); }
  assert.equal(store.sets, base, "no write while the camera keeps moving");
  t.advance(CAMERA_WRITE_DEBOUNCE_MS);
  assert.equal(store.sets, base + 1);
  assert.equal(readMapView(store)?.camera?.lng, CAM.lng + 4);
});

test("writer: flush (page hide) writes a pending change immediately; dispose stops later writes", () => {
  const store = memStore();
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: ["imagery"], camera: null }, t);
  w.setCamera(CAM);
  w.flush();
  assert.equal(store.sets, 1);
  assert.deepEqual(readMapView(store)?.camera, CAM);
  assert.equal(t.pending(), 0);
  w.dispose();
  w.setLayers(["imagery", "aircraft"]);
  t.advance(10_000);
  assert.equal(store.sets, 1);
});

test("writer: storage that throws on write never breaks the map", () => {
  const store: KVStore = { getItem: () => null, setItem: () => { throw new Error("QuotaExceededError"); } };
  const t = fakeTimers();
  const w = new MapViewWriter(store, { layers: [], camera: null }, t);
  w.setLayers(["imagery"]);
  assert.doesNotThrow(() => t.advance(LAYERS_WRITE_DEBOUNCE_MS));
  assert.doesNotThrow(() => w.flush());
  assert.equal(w.writes, 0);
  assert.equal(w.failures, 2, "each refused write is counted, not silently dropped");
});

test("readCamera reads a MapLibre-shaped camera and survives a throwing map", () => {
  const map = { getCenter: () => ({ lng: 10, lat: 20 }), getZoom: () => 4.5, getBearing: () => 12, getPitch: () => 30 };
  assert.deepEqual(readCamera(map), { lng: 10, lat: 20, zoom: 4.5, bearing: 12, pitch: 30 });
  const broken = { ...map, getZoom: () => { throw new Error("map removed"); } };
  assert.equal(readCamera(broken), null);
});

test("onPageLeave saves on pagehide and on the tab going hidden (not on becoming visible); unsubscribe is total", () => {
  type L = Map<string, Set<() => void>>;
  const winL: L = new Map();
  const docL: L = new Map();
  const add = (m: L) => (t: string, f: () => void) => { if (!m.has(t)) m.set(t, new Set()); m.get(t)!.add(f); };
  const rm = (m: L) => (t: string, f: () => void) => { m.get(t)?.delete(f); };
  const doc = { visibilityState: "visible", addEventListener: add(docL), removeEventListener: rm(docL) };
  const win = { addEventListener: add(winL), removeEventListener: rm(winL) };
  let calls = 0;
  const off = onPageLeave(() => { calls++; }, { win, doc });
  winL.get("pagehide")!.forEach((f) => f());
  assert.equal(calls, 1);
  docL.get("visibilitychange")!.forEach((f) => f()); // still visible: no save
  assert.equal(calls, 1);
  doc.visibilityState = "hidden";
  docL.get("visibilitychange")!.forEach((f) => f());
  assert.equal(calls, 2);
  off();
  assert.equal(winL.get("pagehide")!.size, 0);
  assert.equal(docL.get("visibilitychange")!.size, 0);
});
