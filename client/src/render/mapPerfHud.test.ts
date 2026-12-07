// mapPerfHud.test.ts — the `?perf=1` HUD on /data (GridVision A.5: the A.5
// frame-time gate cannot be measured under SwiftShader; the owner's S24 is the
// instrument, and a reading must come back as pasteable text).
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "./frameCore.ts";
import { mountPerfHud, type HudRow } from "./perfHud.ts";
import {
  attachMapPerfHud, LongTaskMeter, LONG_TASK_WINDOW_MS, mapPerfRows, perfReadingText, sourceTileCounts,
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
