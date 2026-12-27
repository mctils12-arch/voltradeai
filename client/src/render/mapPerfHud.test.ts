// mapPerfHud.test.ts — the `?perf=1` HUD on /data (GridVision A.5: the A.5
// frame-time gate cannot be measured under SwiftShader; the owner's S24 is the
// instrument, and a reading must come back as pasteable text).
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "./frameCore.ts";
import { mountPerfHud, type HudRow } from "./perfHud.ts";
import {
  attachMapPerfHud, deviceLines, glLossesFromStored, FrameGapMeter, FRAME_GAP_PAUSE_MS, FRAME_GAP_SAMPLES, layersOnFromStored, MAP_HUD_SHOWN, RenderRateMeter, LongTaskMeter, LONG_TASK_WINDOW_MS, mapPerfRows, perfReadingText, readDevice, sourceTileCounts,
  type DeviceReading,
} from "./mapPerfHud.ts";

function manualLoop(): { loop: FrameLoop; step: (ms: number, n?: number) => void } {
  let clock = 1000;
  const host: FrameHost = {
    now: () => clock,
    scheduler: { request: () => 0, cancel: () => {} },
    visibility: { isHidden: () => false, subscribe: () => () => {} },
  };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}

test("tiles by state from MapLibre's tile manager (v5) or source cache (v4); null when the source is absent", () => {
  const tiles = { a: { state: "loaded" }, b: { state: "loaded" }, c: { state: "loading" }, d: { state: "reloading" }, e: { state: "errored" } };
  assert.deepEqual(sourceTileCounts({ style: { tileManagers: { imagery: { _tiles: tiles } } } }, "imagery"), { loaded: 2, pending: 2, errored: 1 });
  assert.deepEqual(sourceTileCounts({ style: { sourceCaches: { imagery: { _tiles: tiles } } } }, "imagery"), { loaded: 2, pending: 2, errored: 1 });
  assert.equal(sourceTileCounts({ style: { tileManagers: {} } }, "terrain-dem"), null);
  assert.equal(sourceTileCounts({}, "imagery"), null);
});

test("long tasks: counted, summed and worst over the last minute only", () => {
  const m = new LongTaskMeter(LONG_TASK_WINDOW_MS, false);
  m.record(1_000, 80);
  m.record(30_000, 250);
  m.record(61_500, 60);
  assert.deepEqual(m.read(61_500), { count: 2, totalMs: 310, worstMs: 250 }, "the first fell out of the 60 s window");
  assert.deepEqual(m.read(200_000), { count: 0, totalMs: 0, worstMs: 0 });
  m.dispose();
});

test("map rows: tile counts, long tasks and heap, honest when the browser cannot say", () => {
  const rows = mapPerfRows({
    imagery: { loaded: 40, pending: 3, errored: 2 }, dem: { loaded: 0, pending: 6, errored: 0 },
    longTasks: { count: 3, totalMs: 410, worstMs: 260 }, heapMB: 52.34,
  });
  const by = (l: string) => rows.find((r) => r.label === l)!;
  assert.equal(by("imagery tiles").value, "40 / 3 pend / 2 404");
  assert.equal(by("DEM tiles").level, "warn", "a mesh with nothing loaded yet is flagged");
  assert.equal(by("long tasks 60s").value, "3 · max 260 ms");
  assert.equal(by("long task total").value, "410 ms");
  assert.equal(by("long tasks 60s").level, "bad", "a task over 200 ms is red");
  assert.equal(by("JS heap").value, "52.3 MB");
  const none = mapPerfRows({ imagery: null, dem: null, longTasks: null, heapMB: null });
  assert.equal(none.find((r) => r.label === "imagery tiles")!.value, "off");
  assert.equal(none.find((r) => r.label === "long tasks 60s")!.value, "n/a (browser)");
  assert.equal(none.find((r) => r.label === "JS heap")!.value, "n/a (browser)", "Safari has no heap reading: say so, never 0");
});

test("the copied reading: device, viewport, camera and every row, one per line", () => {
  const rows: HudRow[] = [
    { label: "fps", value: "58", level: "ok" },
    { label: "frame p95", value: "21.4 ms", level: "warn" },
  ];
  const txt = perfReadingText(rows, {
    atIso: "2026-12-07T00:00:00.000Z", url: "https://x/app?perf=1#/data", userAgent: "Mozilla/5.0 (Linux; Android 15; SM-S921B)",
    viewport: "412x915", dpr: 3, camera: { lng: 12, lat: 24, zoom: 16.48, pitch: 0 }, terrain: true, projection: "globe",
  });
  const lines = txt.split("\n");
  assert.match(lines[0], /^voltrade \/data perf reading · 2026-12-07T00:00:00\.000Z$/);
  assert.ok(lines.includes("viewport: 412x915 @ DPR 3"));
  assert.ok(lines.some((l) => l.includes("SM-S921B")));
  assert.ok(lines.includes("camera: 24.0000,12.0000 z16.48 pitch 0 · projection globe · terrain on"));
  assert.ok(lines.includes("fps: 58"));
  assert.ok(lines.includes("frame p95: 21.4 ms (warn)"));
});

test("zero cost without the flag: nothing registers, nothing mounts", () => {
  const { loop } = manualLoop();
  const off = attachMapPerfHud({ getZoom: () => 3, getPitch: () => 0, getCenter: () => ({ lng: 0, lat: 0 }) }, { loop, enabled: false });
  assert.equal(loop.registrationCount, 0);
  off();
  loop.dispose();
});

// a DOM just big enough for the overlay
interface FakeStyle { cssText: string; props: Record<string, string>; right?: string; bottom?: string; setProperty(k: string, v: string): void }
interface FakeEl {
  tag: string; children: FakeEl[]; attrs: Record<string, string>; textContent: string; innerHTML: string; type: string; value: string;
  listeners: Record<string, Array<() => void>>; removed: boolean; style: FakeStyle;
  setAttribute(k: string, v: string): void; appendChild(c: FakeEl): FakeEl; addEventListener(t: string, fn: () => void): void;
  remove(): void; select(): void;
}
function fakeDom(): { doc: { createElement(tag: string): FakeEl; body: FakeEl; execCommand(c: string): boolean }; made: FakeEl[] } {
  const made: FakeEl[] = [];
  const mk = (tag: string): FakeEl => {
    const props: Record<string, string> = {};
    const style: FakeStyle = {
      cssText: "", props,
      setProperty(k: string, v: string) { props[k] = v; },
      set right(v: string) { props.right = v; }, get right() { return props.right; },
      set bottom(v: string) { props.bottom = v; }, get bottom() { return props.bottom; },
    };
    const el: FakeEl = {
      tag, children: [], attrs: {}, textContent: "", innerHTML: "", type: "", value: "", listeners: {}, removed: false, style,
      setAttribute(k, v) { el.attrs[k] = v; },
      appendChild(c) { el.children.push(c); return c; },
      addEventListener(ty, fn) { (el.listeners[ty] ||= []).push(fn); },
      remove() { el.removed = true; },
      select() { /* the fallback path selects before copying */ },
    };
    made.push(el);
    return el;
  };
  return { doc: { createElement: mk, body: mk("body"), execCommand: () => true }, made };
}

test("the HUD with page rows, a corner placement and a working copy button; teardown is complete", async () => {
  const g = globalThis as unknown as { document?: unknown };
  const prevDoc = g.document;
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const { doc, made } = fakeDom();
  let clipboard = "";
  g.document = doc;
  Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: async (t: string) => { clipboard = t; } } }, configurable: true });
  try {
    const { loop, step } = manualLoop();
    const hud = mountPerfHud(loop, {
      enabled: true,
      placement: { top: "64px", left: "72px" },
      extraRows: () => [{ label: "imagery tiles", value: "12 / 0 pend", level: "ok" }],
      shownLabels: ["frame p95", "imagery tiles"],
      copyText: (rows) => rows.map((r) => `${r.label}=${r.value}`).join(";"),
    });
    const el = hud.element as unknown as FakeEl;
    assert.equal(el.style.props.top, "64px");
    assert.equal(el.style.props.right, "auto", "the default corner is released");
    step(16, 40);
    const content = el.children[0];
    assert.match(content.innerHTML, /imagery tiles/);
    assert.match(content.innerHTML, /frame p95/);
    assert.doesNotMatch(content.innerHTML, /draw calls/, "only the shown rows are drawn");
    const btn = el.children.find((c) => c.attrs["data-vt-perf-copy"] === "1");
    assert.ok(btn, "a copy button");
    assert.match(btn.style.cssText, /pointer-events:auto/, "only the button takes the pointer");
    btn.listeners.click[0]();
    await new Promise((r) => setTimeout(r, 0));
    assert.match(clipboard, /^fps=\d+;frame p50=/);
    assert.match(clipboard, /imagery tiles=12 \/ 0 pend/);
    assert.match(clipboard, /draw calls=/, "the copy carries every row");
    assert.equal(btn.textContent, "copied");
    const regs = loop.registrationCount;
    hud.dispose();
    assert.equal(loop.registrationCount, regs - 1);
    assert.equal(el.removed, true);
    assert.ok(made.length >= 3);
    loop.dispose();
  } finally {
    g.document = prevDoc;
    if (prevNav) Object.defineProperty(globalThis, "navigator", prevNav);
    else Reflect.deleteProperty(globalThis, "navigator");
  }
});

// ── the machine's lines (owner report 2026-12-07 12:01 ET, "the system is very
// slow": the lab has no GPU, so the reading has to say what the owner's
// machine is and what the page decided about it) ──

const fullDevice: DeviceReading = {
  gpu: "ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0, D3D11)",
  canvas: { width: 3840, height: 1958 }, mapPixelRatio: 2, tier: "full", tierReasons: [],
  overloaded: false, governorRatio: null, cores: 8, memoryGB: 8,
  layersOn: ["aircraft", "imagery", "powergrid", "terrain"], styleLayers: 24, sources: 12,
  glLosses: { count: 0, lastAt: null, lastReason: null },
};

test("device lines: the GPU, the pixels drawn per frame, the page's device class and the layers that are on", () => {
  const lines = deviceLines(fullDevice);
  assert.equal(lines[0], "gpu: ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0, D3D11)");
  assert.equal(lines[1], "canvas: 3840x1958 (7.5 MP drawn per frame) · map pixel ratio 2");
  assert.equal(lines[2], "device class: full · overloaded no · governor ratio not stepped");
  assert.equal(lines[3], "cpu cores: 8 · device memory: 8 GB");
  assert.equal(lines[4], "layers on (4): aircraft, imagery, powergrid, terrain");
  assert.equal(lines[5], "style layers: 24 · sources: 12");
});

test("device lines: a field the browser will not give reads n/a, never a guess; a lowered ratio and its reason are shown", () => {
  const lines = deviceLines({
    gpu: null, canvas: null, mapPixelRatio: null, tier: "reduced", tierReasons: ["integrated GPU", "4 GB memory"],
    overloaded: true, governorRatio: 1.25, cores: null, memoryGB: null, layersOn: null, styleLayers: null, sources: null,
    glLosses: null,
  });
  assert.equal(lines[0], "gpu: n/a");
  assert.equal(lines[1], "canvas: n/a · map pixel ratio n/a");
  assert.equal(lines[2], "device class: reduced (integrated GPU; 4 GB memory) · overloaded yes · governor ratio 1.25");
  assert.equal(lines[3], "cpu cores: n/a · device memory: n/a");
  assert.equal(lines[4], "layers on (n/a): n/a");
  assert.equal(lines[5], "style layers: n/a · sources: n/a");
  assert.equal(deviceLines({ ...fullDevice, layersOn: [] })[4], "layers on (0): none");
});

test("layers on come from the page's own stored record; anything else is null, not an empty list", () => {
  assert.deepEqual(layersOnFromStored(JSON.stringify({ v: 1, layers: ["aircraft", "terrain"], camera: null })), ["aircraft", "terrain"]);
  assert.deepEqual(layersOnFromStored(JSON.stringify({ v: 1, layers: ["a", 7, null] })), ["a"]);
  assert.equal(layersOnFromStored(null), null);
  assert.equal(layersOnFromStored("{not json"), null);
  assert.equal(layersOnFromStored(JSON.stringify({ v: 1 })), null);
});

test("the copied reading carries the device lines between the camera and the rows", () => {
  const txt = perfReadingText([{ label: "frame p95", value: "41.0 ms", level: "bad" }], {
    atIso: "2026-12-07T17:01:00.000Z", url: "https://voltradeai.com/app?perf=1#/data", userAgent: "UA", viewport: "1920x979", dpr: 2,
    camera: { lng: -74.02, lat: 40.42, zoom: 11.5, pitch: 60 }, terrain: true, projection: "globe", device: fullDevice,
  });
  const lines = txt.split("\n");
  assert.equal(lines[4], "camera: 40.4200,-74.0200 z11.50 pitch 60 · projection globe · terrain on");
  assert.equal(lines[5], "gpu: ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0, D3D11)");
  assert.equal(lines[10], "style layers: 24 · sources: 12");
  assert.equal(lines[11], "graphics context losses recorded here: none");
  assert.equal(lines[12], "frame p95: 41.0 ms (bad)");
  // without a device reading the text is exactly what it was before
  const bare = perfReadingText([], { atIso: "t", url: "u", userAgent: "UA", viewport: "1x1", dpr: 1, camera: null, terrain: null, projection: null });
  assert.equal(bare.split("\n").length, 5);
});

test("readDevice: reads the map's own context and canvas; each blocked read leaves the rest", () => {
  const g = globalThis as unknown as Record<string, unknown>;
  const saved = { tier: g.__vtDeviceTier, over: g.__vtOverloaded, gov: g.__vtGovRatio };
  try {
    g.__vtDeviceTier = { tier: "full", reasons: [] };
    delete g.__vtOverloaded;
    g.__vtGovRatio = 1.5;
    let contexts = 0;
    const gl = { RENDERER: 0x1f01, getExtension: (n: string) => (n === "WEBGL_debug_renderer_info" ? { UNMASKED_RENDERER_WEBGL: 0x9246 } : null), getParameter: (p: number) => (p === 0x9246 ? "ANGLE (Test GPU)" : "masked") };
    const map = {
      getZoom: () => 11, getPitch: () => 60, getCenter: () => ({ lng: 0, lat: 0 }),
      getCanvas: () => ({ width: 2560, height: 1300, getContext: (k: string) => { contexts++; return k === "webgl2" ? gl : null; } }),
      getPixelRatio: () => 1.5,
      getStyle: () => ({ layers: [1, 2, 3], sources: { a: {}, b: {} } }),
    };
    const d = readDevice(map);
    assert.equal(d.gpu, "ANGLE (Test GPU)");
    assert.deepEqual(d.canvas, { width: 2560, height: 1300 });
    assert.equal(d.mapPixelRatio, 1.5);
    assert.equal(d.tier, "full");
    assert.equal(d.overloaded, false, "a classified device with no overload flag yet is not overloaded");
    assert.equal(d.governorRatio, 1.5);
    assert.equal(d.styleLayers, 3);
    assert.equal(d.sources, 2);
    assert.equal(contexts, 1, "one context lookup on the map's own canvas");
    // a canvas that throws and a style that throws: the other fields survive
    const broken = readDevice({
      getZoom: () => 0, getPitch: () => 0, getCenter: () => ({ lng: 0, lat: 0 }),
      getCanvas: () => { throw new Error("context lost"); }, getPixelRatio: () => 1, getStyle: () => { throw new Error("style gone"); },
    });
    assert.equal(broken.gpu, null);
    assert.equal(broken.canvas, null);
    assert.equal(broken.mapPixelRatio, 1);
    assert.equal(broken.styleLayers, null);
    assert.equal(broken.tier, "full");
  } finally {
    if (saved.tier === undefined) delete g.__vtDeviceTier; else g.__vtDeviceTier = saved.tier;
    if (saved.over === undefined) delete g.__vtOverloaded; else g.__vtOverloaded = saved.over;
    if (saved.gov === undefined) delete g.__vtGovRatio; else g.__vtGovRatio = saved.gov;
  }
});

// ── what a slow map feels like: the gap between frames, and how often the map repaints ──

test("frame gaps: p50, p95 and worst over the last frames; a resumed tab is not a frame", () => {
  const m = new FrameGapMeter();
  assert.equal(m.read(), null, "nothing until two frames are in");
  let t = 1000;
  m.frame(t);
  assert.equal(m.read(), null);
  for (let i = 0; i < 90; i++) { t += 16; m.frame(t); }   // 90 frames at 16 ms
  for (let i = 0; i < 10; i++) { t += 70; m.frame(t); }   // 10 frames at 70 ms
  const r = m.read()!;
  assert.equal(r.frames, 100);
  assert.equal(r.p50, 16);
  assert.equal(r.p95, 70);
  assert.equal(r.worst, 70);
  t += FRAME_GAP_PAUSE_MS; m.frame(t);                     // the tab was hidden: not a frame
  t -= 5; m.frame(t);                                      // a clock that went backwards: ignored
  assert.equal(m.read()!.frames, 100);
  assert.equal(m.read()!.worst, 70);
});

test("frame gaps keep only the newest window", () => {
  const m = new FrameGapMeter();
  let t = 0; m.frame(t);
  for (let i = 0; i < FRAME_GAP_SAMPLES; i++) { t += 100; m.frame(t); }
  assert.equal(m.read()!.p50, 100);
  for (let i = 0; i < FRAME_GAP_SAMPLES; i++) { t += 16; m.frame(t); }
  const r = m.read()!;
  assert.equal(r.frames, FRAME_GAP_SAMPLES);
  assert.equal(r.worst, 16, "the slow frames have aged out");
});

test("map repaints per second over a sliding window", () => {
  const r = new RenderRateMeter(5000);
  assert.equal(r.read(10_000), 0);
  for (let i = 0; i < 300; i++) r.mark(10_000 + i * 16.7);   // about 5 s of 60 fps
  assert.equal(Math.round(r.read(15_010)), 60);
  assert.equal(r.read(21_000), 0, "a map at rest reads zero once the window has passed");
});

test("map rows: the felt frame gap leads, with its rate; slow gaps are flagged; rows are absent for a caller that does not measure them", () => {
  const base = { imagery: null, dem: null, longTasks: null, heapMB: null };
  assert.deepEqual(mapPerfRows(base).map((r) => r.label), ["imagery tiles", "DEM tiles", "long tasks 60s", "long task total", "JS heap"]);
  const rows = mapPerfRows({ ...base, frameGap: { frames: 300, p50: 66.7, p95: 120, worst: 410 }, rendersPerSec: 14.96 });
  assert.deepEqual(rows.slice(0, 4), [
    { label: "frame gap p50", value: "66.7 ms (15 fps)", level: "bad" },
    { label: "frame gap p95", value: "120.0 ms", level: "bad" },
    { label: "frame gap worst", value: "410 ms", level: "ok" },
    { label: "map repaints/s", value: "15.0", level: "ok" },
  ]);
  const smooth = mapPerfRows({ ...base, frameGap: { frames: 300, p50: 16.7, p95: 25, worst: 40 }, rendersPerSec: 0 });
  assert.equal(smooth[0].value, "16.7 ms (60 fps)");
  assert.equal(smooth[0].level, "ok");
  assert.equal(smooth[1].level, "warn", "25 ms at p95 is one late frame in twenty");
  const waiting = mapPerfRows({ ...base, frameGap: null, rendersPerSec: null });
  assert.equal(waiting[0].value, "measuring");
  assert.equal(waiting[3].value, "n/a");
  for (const label of MAP_HUD_SHOWN) assert.ok(rows.some((r) => r.label === label), `the overlay shows "${label}", so a row must carry that label`);
});

test("the map HUD counts the map's repaints and frame gaps, and teardown removes both hooks", () => {
  const { loop, step } = manualLoop();
  const handlers = new Map<string, Set<() => void>>();
  const map = {
    getZoom: () => 11, getPitch: () => 60, getCenter: () => ({ lng: 0, lat: 0 }),
    on: (ev: string, fn: () => void) => { if (!handlers.has(ev)) handlers.set(ev, new Set()); handlers.get(ev)!.add(fn); },
    off: (ev: string, fn: () => void) => { handlers.get(ev)?.delete(fn); },
  };
  const before = loop.registrations().length;
  const dispose = attachMapPerfHud(map, { loop, enabled: true });
  assert.equal(handlers.get("render")?.size, 1, "one render listener, for counting only");
  assert.ok(loop.registrations().some((r) => r.label === "perf-hud-frame-gap"));
  step(16, 5);
  for (const fn of handlers.get("render") ?? []) fn();
  dispose();
  assert.equal(handlers.get("render")?.size, 0, "the render listener is gone");
  assert.equal(loop.registrations().length, before, "every frame callback is gone");
});

test("graphics context losses: the page's own stored record, summarized; absent is none, corrupt is n/a", () => {
  assert.deepEqual(glLossesFromStored(null), { count: 0, lastAt: null, lastReason: null });
  assert.deepEqual(glLossesFromStored("[]"), { count: 0, lastAt: null, lastReason: null });
  const two = JSON.stringify([{ at: "2026-07-22T14:00:00.000Z", reason: "webglcontextlost" }, { at: "2026-12-07T16:40:00.000Z", reason: "webglcontextlost", fatalFrameMs: 953 }]);
  assert.deepEqual(glLossesFromStored(two), { count: 2, lastAt: "2026-12-07T16:40:00.000Z", lastReason: "webglcontextlost" });
  assert.equal(glLossesFromStored("{not json"), null);
  assert.equal(glLossesFromStored(JSON.stringify({ at: "x" })), null, "not a list: not ours");
  assert.equal(deviceLines({ ...fullDevice, glLosses: glLossesFromStored(two) })[6],
    "graphics context losses recorded here: 2 of the last 5 kept (last 2026-12-07T16:40:00.000Z, webglcontextlost)");
  assert.equal(deviceLines({ ...fullDevice, glLosses: null })[6], "graphics context losses recorded here: n/a");
  assert.equal(deviceLines(fullDevice)[6], "graphics context losses recorded here: none");
});
