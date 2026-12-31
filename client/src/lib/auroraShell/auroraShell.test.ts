import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./auroraShellLayer.ts";
import { AuroraShellLayer, SETTLE_MS } from "./auroraShellLayer.ts";
import {
  auroraCard, auroraCellsOf, auroraLook, cellIndex, cellPicture, chartSpan, litBox, litPatches, magMatrix, pickCell, projectGlow, shellStatusNote, worstCaseBytes,
  AURORA_CEIL_M, AURORA_FLOOR_M, AURORA_LAYER_ID, AURORA_LEGEND, AURORA_LOD, EARTH_KM, AURORA_POLE, maxFeatures, vramBudget, type AuroraCell, type GlowPose,
} from "./auroraShellModel.ts";
import { AURORA_COVER, CHART_FRAG, CURTAIN_FRAG, GLOW_FRAG, GLOW_JOIN, GLOW_SMOOTH } from "./auroraGlowShader.ts";
import { BELT_FADE, BELT_LOD } from "../beltCloud/beltModel.ts";
import { dirOf, type V3 } from "../clouds3d/geo.ts";
import { lodOpacity } from "../lod.ts";
import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";

// the shape /api/data/spaceweather serves (server/spaceWeather.ts parseOvation)
function payload(cells: Array<[number, number, number]>, aggDeg = 2) {
  return {
    kind: "raw", kp_recent: [{ t: "2026-12-17T18:00:00", kp: 4.33 }],
    scales: { current: { r: "0", s: "0", g: "1" } },
    wind: { speedKms: 512, bzNt: -6 },
    xray_flare: { label: "C2.1" },
    aurora: { obs: "x", forecast: "2026-12-17T19:30:00Z", max: 60, aggDeg, minVal: 2, cells },
  };
}

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("auroraShell", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
});

test("cells: read from the served tuples; junk rows are skipped, never guessed", () => {
  const r = auroraCellsOf(payload([[-160, 62, 12], [-158, 62, 25], [Number.NaN, 1, 1], [1, 2] as unknown as [number, number, number]]));
  assert.equal(r.cells.length, 2);
  assert.deepEqual(r.cells[0], { west: -160, south: 62, deg: 2, p: 12 });
  assert.equal(r.capped, false);
  assert.deepEqual(auroraCellsOf({}), { cells: [], total: 0, capped: false }, "the harness's {} is no aurora");
  assert.deepEqual(auroraCellsOf(null).cells, []);
});

test("cells: above the cap the faintest go first and the cap is reported", () => {
  const many: Array<[number, number, number]> = [];
  for (let i = 0; i < maxFeatures + 50; i++) many.push([(i % 180) * 2 - 180, 50 + Math.floor(i / 180) * 0.01, i < 50 ? 1 : 30]);
  const r = auroraCellsOf(payload(many));
  assert.equal(r.cells.length, maxFeatures);
  assert.equal(r.total, maxFeatures + 50);
  assert.equal(r.capped, true);
  assert.ok(r.cells.every((c) => c.p === 30), "the 50 faintest cells were the ones dropped");
});

// ── cameras for the tests: like the map's, looking at a place on the ground ──
const rad = Math.PI / 180;
function camera(o: { lon: number; lat: number; km: number; pitch?: number; bearing?: number; flat?: boolean; w?: number; h?: number }): GlowPose {
  const half = Math.tan(18.435 * rad), th = (o.pitch ?? 0) * rad, be = (o.bearing ?? 0) * rad, wide = (o.w ?? 1280) / (o.h ?? 720);
  const add = (...v: V3[]): V3 => [0, 1, 2].map((i) => v.reduce((t, x) => t + x[i], 0)) as unknown as V3, mul = (v: V3, k: number): V3 => [v[0] * k, v[1] * k, v[2] * k];
  const a = Math.asinh(Math.tan(o.lat * rad)), u: V3 = o.flat ? [0, 0, 1] : dirOf(o.lon, o.lat), e: V3 = o.flat ? [1, 0, 0] : [-Math.sin(o.lon * rad), Math.cos(o.lon * rad), 0];
  const n: V3 = o.flat ? [0, -1, 0] : [u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]];
  const f = add(mul(n, Math.cos(be)), mul(e, Math.sin(be))), r = add(mul(e, Math.cos(be)), mul(n, -Math.sin(be)));
  const fwd = add(mul(u, -Math.cos(th)), mul(f, Math.sin(th))), up = add(mul(u, Math.sin(th)), mul(f, Math.cos(th)));
  const rest = { fwd, right: mul(r, half * wide), up: mul(up, half), z: [0, 0, 0, 0] as const, w: [0, 0, 0, 0] as const };
  const world = 2 * Math.PI * EARTH_KM;
  if (o.flat) {
    const eye = add([o.lon / 360 + 0.5, 0.5 - a / 2 / Math.PI, 0], mul(fwd, (-o.km * Math.cosh(a)) / world)), scale = world / Math.cosh(Math.PI * (1 - 2 * eye[1]));
    return { flat: true, at: [eye[0], eye[1], 0], heightKm: eye[2] * scale, scale, ...rest };
  }
  const eye = add(mul(u, EARTH_KM), mul(fwd, -o.km)), l = Math.hypot(...eye);
  return { flat: false, at: mul(eye, 1 / l), heightKm: l - EARTH_KM, scale: 1, ...rest };
}
/** both ovals, a ring of cells each */
const ovals: AuroraCell[] = [];
for (let w = -180; w < 180; w += 2) for (const s of [60, 62, 64, 66, 68, -62, -64, -66, -68]) ovals.push({ west: w, south: s, deg: 2, p: 5 + ((w + 180) % 40) + (s > 0 ? 10 : 0) });

test("the forecast's picture: one dot a cell at its own place, nothing added", () => {
  const p = cellPicture([{ west: -160, south: 62, deg: 2, p: 40 }, { west: 178, south: -90, deg: 2, p: 100 }, { west: -180, south: 88, deg: 2, p: 2 }]);
  assert.deepEqual([p.w, p.h], [180, 90]);
  assert.equal(p.dots[76 * 180 + 10], 102);
  assert.equal(p.dots[179], 255);
  assert.equal(p.dots[89 * 180], 5);
  assert.equal(p.dots.reduce((n, v) => n + (v ? 1 : 0), 0), 3);
  assert.deepEqual(cellPicture([]).dots.reduce((a, b) => a + b, 0), 0);
});

test("the smoothing hands light on and takes none away: its four weights are never below 0 and add up to 1", () => {
  const body = /return vec4\((.+)\) \/ 6\.0; ?/.exec(CHART_FRAG)![1];
  const weights = new Function("s", "t", "s2", "t2", `return [${body}].map((x) => x / 6)`) as (...v: number[]) => number[];
  for (let t = 0; t <= 1; t += 0.05) {
    const w = weights(1 - t, t, (1 - t) ** 2, t * t);
    assert.equal(w.length, 4);
    assert.ok(Math.abs(w.reduce((a, b) => a + b, 0) - 1) < 1e-9, `t=${t}`);
    assert.ok(w.every((x) => x >= 0));
  }
});

test("the chart reaches past the farthest cell of either pole, and no farther than it must", () => {
  const rim = (cells: AuroraCell[]) => 90 - (2 * Math.atan(chartSpan(cells))) / rad; // latitude of the disc's edge
  assert.ok(rim(ovals) <= 60 - 4 && rim(ovals) > 50, `${rim(ovals)}`);
  assert.ok(rim([{ west: 0, south: -42, deg: 2, p: 9 }]) <= 36);
  assert.ok(chartSpan([{ west: 0, south: 0, deg: 2, p: 9 }]) <= 1, "never past the equator: the other disc is there");
});

test("the curtains follow the same tilted pole as the radiation cloud", async () => {
  const fs = await import("node:fs");
  const field = JSON.parse(fs.readFileSync(new URL("../beltCloud/beltField.json", import.meta.url), "utf8"));
  assert.deepEqual([...AURORA_POLE], field.pole);
  const m = magMatrix(), at = (v: V3) => [0, 1, 2].map((r) => m[r] * v[0] + m[3 + r] * v[1] + m[6 + r] * v[2]);
  const top = at(AURORA_POLE);
  assert.ok(Math.abs(top[2] - 1) < 1e-4 && Math.abs(top[0]) < 1e-4 && Math.abs(top[1]) < 1e-4, `${top}`);
  assert.ok(Math.abs(Math.hypot(...at([0.6, 0, 0.8])) - 1) < 1e-4, "a turn, no stretch");
});

test("colour: the legend's chips are the glow's own colours, brighter with every step; the glow stays see-through", () => {
  const light = (h: string) => [1, 3, 5].reduce((n, i, k) => n + parseInt(h.slice(i, i + 2), 16) * [0.3, 0.59, 0.11][k], 0);
  assert.equal(AURORA_LEGEND.length, 4);
  for (const [, c] of AURORA_LEGEND) assert.match(c, /^#[0-9a-f]{6}$/);
  for (let i = 1; i < 4; i++) assert.ok(light(AURORA_LEGEND[i][1]) > light(AURORA_LEGEND[i - 1][1]) + 8, JSON.stringify(AURORA_LEGEND));
  let last = -1;
  for (let p = 0; p <= 100; p += 5) { const [, g, , a] = auroraLook(p); assert.ok(a >= last && g >= 0); last = a; }
  assert.deepEqual(auroraLook(0), [0, 0, 0, 0], "no forecast, no light");
  assert.ok(auroraLook(100)[3] * AURORA_COVER < 0.65, "the map under the strongest lights is still read");
});

test("the drawn part of the screen holds every lit cell in view, and nothing is drawn when none is", () => {
  const patches = litPatches(ovals);
  let seen = 0, small = 0;
  for (const lon of [-100, 20, 175]) for (const lat of [-75, -20, 45, 66, 89]) for (const km of [900, 2500, 9000, 60000]) for (const pitch of [0, 45, 70]) for (const [w, h] of [[1280, 720], [384, 824], [824, 384]]) {
    const pose = camera({ lon, lat, km, pitch, bearing: lon, w, h }), box = litBox(pose, patches);
    if (box && (box.x1 - box.x0) * (box.y1 - box.y0) < 3) small++;
    for (const c of ovals) for (const up of [100, 290]) {
      const p = projectGlow(pose, c.west + 1, c.south + 1, up);
      if (!p || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) continue;
      seen++;
      assert.ok(box && p.x >= box.x0 && p.x <= box.x1 && p.y >= box.y0 && p.y <= box.y1, `cell ${c.west},${c.south} from ${lon},${lat} ${km} km tilted ${pitch}: ${JSON.stringify(p)} outside ${JSON.stringify(box)}`);
    }
  }
  assert.ok(seen > 10_000 && small > 50, `${seen} ${small}`);
  assert.equal(litBox(camera({ lon: 0, lat: 0, km: 2000 }), patches), null, "over the equator, close in: no lights in view, no work");
  assert.equal(litBox(camera({ lon: 0, lat: 70, km: 2000 }), litPatches([])), null);
});

test("pick: a tap on a cell's light finds a lit cell there, on the globe and the flat map, tilted or not", () => {
  const index = cellIndex(ovals);
  for (const flat of [false, true]) for (const pitch of [0, 50]) {
    const pose = camera({ lon: -100, lat: 60, km: 5000, pitch, flat });
    let n = 0;
    for (const c of ovals) {
      const p = projectGlow(pose, c.west + 1, c.south + 1, 150);
      if (!p || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) continue;
      const k = pickCell(ovals, index, pose, p.x, p.y);
      assert.ok(k >= 0, `flat ${flat} tilt ${pitch}: no cell under ${c.west},${c.south}`);
      assert.ok(ovals[k].p >= c.p, `the strongest the look passes through: ${JSON.stringify([flat, pitch, c, ovals[k]])}`);
      n++;
    }
    assert.ok(n > 30, `${n}`);
    const dark = projectGlow(pose, -100, 45, 150)!;
    assert.equal(pickCell(ovals, index, pose, dark.x, dark.y), -1, "south of the oval: nothing");
  }
  const sky = camera({ lon: 0, lat: 0, km: 60000 });
  assert.equal(pickCell(ovals, index, sky, 0.98, 0.98), -1, "past the Earth: nothing");
});

test("pick: the world's edge at 180 is no edge", () => {
  const cells: AuroraCell[] = [{ west: 178, south: 64, deg: 2, p: 20 }, { west: -180, south: 64, deg: 2, p: 30 }], pose = camera({ lon: 180, lat: 65, km: 3000 });
  for (const [lon, want] of [[179, 0], [-179, 1]] as const) { const p = projectGlow(pose, lon, 65, 150)!; assert.equal(pickCell(cells, cellIndex(cells), pose, p.x, p.y), want); }
});

test("shaders: whole numbers get 32 bits (a phone's fragment shader has 16 by default, and the curtains' hash dies)", () => {
  for (const src of [CURTAIN_FRAG, CHART_FRAG]) assert.match(src, /precision highp int;/);
  for (const flat of [false, true]) for (const src of [GLOW_FRAG(flat), GLOW_JOIN(flat)]) { assert.match(src, /^#version 300 es\n/); assert.equal(/#define FLAT/.test(src), flat); assert.doesNotMatch(src, /NaN|undefined/); }
  assert.match(GLOW_SMOOTH, /u_part/);
  assert.doesNotMatch(CURTAIN_FRAG + CHART_FRAG + GLOW_FRAG(false), /sampler3D/, "nothing here needs 3D pictures");
});

test("card: forecast labelled, height labelled modelled, observed readings carried, no filler", () => {
  const c = auroraCard({ west: -158, south: 62, deg: 2, p: 25 }, payload([[-158, 62, 25]]));
  const text = JSON.stringify(c);
  assert.match(c.subtitle, /25% viewing probability/);
  assert.match(c.body, /MODEL FORECAST/);
  assert.match(c.body, /modelled height/);
  assert.ok(c.facts.some((f) => f.label === "Height (modelled)" && /100–300 km/.test(f.value)));
  assert.ok(c.facts.some((f) => f.label === "Cell" && f.value === "62°N 158°W, 2° square"));
  for (const want of ["Kp", "G", "SW KM/S", "Bz", "X-ray flare"]) assert.ok(c.stats.some((s) => s.label === want), want);
  assert.doesNotMatch(text, /NaN|undefined/);
  const bare = auroraCard({ west: 0, south: -70, deg: 2, p: 5 }, {});
  assert.equal(bare.stats.length, 0, "no reading -> no chip, never a placeholder");
  assert.doesNotMatch(JSON.stringify(bare), /NaN|undefined/);
});

test("status note: says the shell is hidden below the envelope, silent above", () => {
  assert.match(shellStatusNote(500) ?? "", /hidden below 800 km/);
  assert.equal(shellStatusNote(5000), null);
  assert.equal(shellStatusNote(null), null);
});

test("the registry row is the one source: band, lod and renderKind held equal", async () => {
  const fs = await import("node:fs");
  const reg = JSON.parse(fs.readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const row = reg.layers.find((l: { id: string }) => l.id === "spaceweather");
  assert.equal(row.renderKind, "volume");
  assert.deepEqual(row.lod, { ...AURORA_LOD });
  assert.equal(row.band.floorM, AURORA_FLOOR_M);
  assert.equal(row.band.ceilM, AURORA_CEIL_M);
  assert.equal(row.band.basis, "modelled");
  assert.equal(row.kind, "raw");
});

// ── the layer, with a fake map, a fake graphics chip and a manual frame loop ──
/** WebGL2 that draws nothing and counts what is made and given back */
function fakeGl(o: { parallel?: { done: boolean }; fails?: RegExp } = {}) {
  const alive = new Set<object>(), calls: Record<string, number> = {}, state = { lost: false };
  const known: Record<string, unknown> = {
    drawingBufferWidth: 1000, drawingBufferHeight: 800, isContextLost: () => state.lost,
    getExtension: (n: string) => (o.parallel && n === "KHR_parallel_shader_compile" ? { COMPLETION_STATUS_KHR: 0x91b1 } : null),
    shaderSource: (s: { src: string }, src: string) => { s.src = src; }, attachShader: (p: { src: string }, s: { src: string }) => { p.src = (p.src ?? "") + s.src; },
    getProgramParameter: (p: { src: string }, k: number) => (k === 0x91b1 ? o.parallel!.done : !o.fails?.test(p.src)),
    getProgramInfoLog: () => "broken on purpose", getShaderInfoLog: () => "", getUniformLocation: () => ({}),
  };
  const gl = new Proxy({}, {
    has: () => true,
    get: (_t, k: string) => known[k] ?? (/^[A-Z]/.test(k) ? [...k].reduce((n, c) => (n * 31 + c.charCodeAt(0)) & 0xffff, 7) : /^create/.test(k) ? () => { const x = {}; alive.add(x); return x; } : /^delete/.test(k) ? (x: object) => { alive.delete(x); } : () => { calls[k] = (calls[k] ?? 0) + 1; }),
  });
  return { gl: gl as unknown as WebGL2RenderingContext, alive, calls, state };
}
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>(), heard = new Map<string, () => void>();
  const impl = {
    getCenter: () => ({ lng: -150, lat: 65 }),
    getZoom: () => 2, getPitch: () => 0, getBearing: () => 0,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getCanvas: () => ({ height: 800, addEventListener: (n: string, f: () => void) => heard.set(n, f), removeEventListener: (n: string) => heard.delete(n) }),
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    removeLayer: (id: string) => { layers.delete(id); },
    triggerRepaint: onRepaint,
  };
  return { layers, heard, map: impl as unknown as MapLibreMap };
}
function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}
/** the globe's matrix over (lon, lat) from `far` Earth radii, as MapLibre lays it out (x to 90E, y north, z to 0E) */
function globeFrame(lon: number, lat: number, far = 2.5): CustomRenderMethodInput {
  const p = camera({ lon, lat, km: (far - 1) * EARTH_KM, w: 1000, h: 800 }), swap = (v: V3): V3 => [v[1], v[2], v[0]], unit = (v: V3): V3 => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
  const r = unit(swap(p.right)), u = unit(swap(p.up)), f = unit(swap(p.fwd)), eye = swap([p.at[0] * far, p.at[1] * far, p.at[2] * far]), fx = 1 / Math.hypot(...p.right), fy = 1 / Math.hypot(...p.up);
  const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], m = new Float64Array(16), n = 0.01, z = 100;
  for (let c = 0; c < 3; c++) { m[c * 4] = r[c] * fx; m[c * 4 + 1] = u[c] * fy; m[c * 4 + 2] = (f[c] * (z + n)) / (z - n); m[c * 4 + 3] = f[c]; }
  m[12] = -dot(r, eye) * fx; m[13] = -dot(u, eye) * fy; m[14] = (-dot(f, eye) * (z + n) - 2 * z * n) / (z - n); m[15] = -dot(f, eye);
  return { defaultProjectionData: { mainMatrix: m, fallbackMatrix: m, projectionTransition: 1 } } as unknown as CustomRenderMethodInput;
}
/** a layer that is on, with a forecast, over the northern lights */
function running(o: Parameters<typeof fakeGl>[0] = {}) {
  const g = fakeGl(o), t = manualLoop(), said: boolean[] = [], count = { repaints: 0 }, fm = fakeMap(() => { count.repaints++; });
  const layer = new AuroraShellLayer({ map: fm.map, loop: t.loop, onHiddenChange: (h) => said.push(h) });
  const frame = (lon: number, lat = 66) => { const f = globeFrame(lon, lat); layer.prerender(g.gl, f); layer.render(g.gl); };
  layer.setPayload(payload(ovals.map((c) => [c.west, c.south, c.p])));
  t.step(16, 120);
  layer.onAdd(fm.map, g.gl);
  return { ...g, ...t, fm, layer, frame, said, count };
}
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

test("layer: worked out when the camera moves, once more at rest, and then never again while others redraw the map", async () => {
  const r = running();
  r.frame(-100); r.frame(-101); r.frame(-102);
  assert.deepEqual([r.layer.getWork().walks, r.layer.getWork().draws, r.layer.getWork().charts], [3, 3, 1]);
  await wait(SETTLE_MS + 30);
  r.step(16);
  assert.equal(r.layer.getWork().sharp, true);
  for (let i = 0; i < 20; i++) r.frame(-102);
  assert.equal(r.layer.getWork().walks, 4, "one full picture at rest");
  assert.equal(r.layer.getWork().draws, 23, "and laid on every frame of the map");
  const before = r.count.repaints;
  r.step(16, 50);
  assert.equal(r.count.repaints, before, "at rest it asks for no frame of its own");
  // the same forecast again (it is asked for every five minutes): no work
  r.layer.setPayload(payload(ovals.map((c) => [c.west, c.south, c.p])));
  r.step(16, 3); r.frame(-102);
  assert.deepEqual([r.layer.getWork().charts, r.layer.getWork().walks, r.count.repaints], [1, 4, before]);
  // a new one: laid out once
  r.layer.setPayload(payload(ovals.map((c) => [c.west, c.south, c.p + 1])));
  r.step(16, 3); r.frame(-102);
  assert.deepEqual([r.layer.getWork().charts, r.layer.getWork().walks], [2, 5]);
  r.layer.dispose();
});

test("layer: no lights in view, no work; a tap finds the forecast's own cell", () => {
  const r = running();
  r.layer.prerender(r.gl, globeFrame(-100, 0, 1.3)); r.layer.render(r.gl);
  assert.equal(r.layer.getWork().walks, 0, "close in over the equator");
  assert.equal(r.calls.drawArrays ?? 0, 0);
  r.frame(-100);
  assert.equal(r.layer.getWork().walks, 1);
  const k = r.layer.getCells().findIndex((c) => c.west === -100 && c.south === 64), at = r.layer.cellScreenPoint(k)!;
  assert.ok(at.x > 400 && at.x < 600, JSON.stringify(at));
  const hit = r.layer.pickAt(at.x, at.y)!;
  assert.ok(hit && Math.abs(hit.west + 100) <= 2 && Math.abs(hit.south - 64) <= 2, JSON.stringify(hit));
  assert.equal(r.layer.pickAt(500, 799), null, "the dark south of the oval");
  r.layer.dispose();
});

test("layer: programs are built in the background, never waited for", async () => {
  const parallel = { done: false }, r = running({ parallel });
  r.frame(-100);
  assert.equal(r.layer.getWork().building, true);
  assert.equal(r.layer.getWork().draws, 0, "nothing yet, and no fault");
  assert.equal(r.layer.renderErrors, 0);
  const before = r.count.repaints;
  parallel.done = true;
  await wait(80);
  r.step(16);
  assert.ok(r.count.repaints > before, "one frame asked for once they are there");
  r.frame(-100);
  assert.equal(r.layer.getWork().draws, 1);
  r.layer.dispose();
});

test("layer: everything made is given back, on switch-off and on the map's own removal", () => {
  const r = running();
  for (const lon of [-100, -90, 10]) r.frame(lon);
  assert.ok(r.alive.size > 8);
  r.layer.onRemove();
  assert.equal(r.alive.size, 0, "the map took the layer off");
  r.frame(20);
  assert.ok(r.alive.size > 8, "put back, it starts over");
  r.layer.dispose();
  assert.equal(r.alive.size, 0);
  assert.equal(r.fm.heard.size, 0, "and it stops listening");
});

test("layer: a lost graphics context is no fault: it starts over when it is back", () => {
  const r = running();
  r.frame(-100);
  r.state.lost = true;
  r.frame(-101);
  assert.equal(r.layer.renderErrors, 0);
  r.state.lost = false;
  r.fm.heard.get("webglcontextrestored")!();
  r.step(16); r.frame(-102);
  assert.deepEqual([r.layer.getWork().charts, r.layer.getWork().draws], [1, 1], "a new chart in the new context");
  r.layer.dispose();
});

test("layer: a device that can't draw it says so once, and the map goes on", () => {
  const real = console.error, told: unknown[][] = [];
  console.error = (...a: unknown[]) => { told.push(a); };
  try {
    const r = running({ fails: /vec4 walk\(/ });
    r.frame(-100); r.frame(-101); r.frame(-102);
    assert.equal(r.layer.renderErrors, 1);
    assert.equal(told.length, 1);
    assert.match(String(r.layer.lastError), /broken on purpose/);
    assert.equal(r.alive.size, 0, "nothing half made is left behind");
    assert.ok(r.said.length >= 2, "the row is asked to say it");
    r.layer.dispose();
    const old = new AuroraShellLayer({ map: fakeMap().map, loop: manualLoop().loop });
    old.onAdd(fakeMap().map, {} as WebGLRenderingContext);
    assert.equal(old.lastError, "no WebGL2");
    old.dispose();
  } finally { console.error = real; }
});

test("layer: a payload is only stored; RENDER builds the shell; no read of its own; torn down cleanly", () => {
  let repaints = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(AURORA_LAYER_ID);
  const { loop, step } = manualLoop();
  const hiddenCalls: boolean[] = [];
  const layer = new AuroraShellLayer({ map: fm.map, loop, onHiddenChange: (h) => hiddenCalls.push(h) });
  layer.setPayload(payload([[-160, 62, 12], [-158, 62, 25]]));
  assert.equal(layer.getCells().length, 0, "stored, not drawn, until the frame loop runs (Law I)");
  step(16);
  assert.equal(layer.getCells().length, 2);
  assert.deepEqual(layer.getCounts(), { drawn: 2, total: 2, capped: false });
  assert.ok(repaints > 0);
  assert.equal(hiddenCalls.length, 1, "the hidden state is reported once on the first frame");
  assert.equal(liveLayers().some((l) => l.id === AURORA_LAYER_ID), true);
  layer.setPayload({});
  step(16);
  assert.equal(layer.getCells().length, 0, "a payload with no aurora clears the shell, never leaves the old one up");
  layer.dispose();
  layer.dispose();
  assert.equal(fm.layers.has(AURORA_LAYER_ID), false);
  assert.equal(liveLayers().some((l) => l.id === AURORA_LAYER_ID), false, "teardown leaves the live registry");
  layer.setPayload(payload([[-160, 62, 12]]));
  step(16);
  assert.equal(layer.getCells().length, 0, "a disposed layer ignores late payloads");
});

test("going up from the lights the space radiation is always coming in, and it is never fainter than it was", () => {
  // registry fades (AURORA_LOD, BELT_LOD) and the belts' own, gentler one
  const lit = (km: number) => lodOpacity(AURORA_LOD, km), belt = (km: number) => lodOpacity(BELT_FADE, km);
  assert.equal(belt(1900), 0, "close in the belts stay out of the way");
  assert.equal(lit(2000), 1, "the lights are full where the belts start");
  for (let km = 2200; km <= 40000; km += 200) {
    assert.ok(belt(km) > 0, `something of the belts at ${km} km`);
    assert.ok(belt(km) >= lodOpacity(BELT_LOD, km), `${km} km`);
    assert.ok(belt(km) - belt(km - 200) < 0.05, "no jump");
  }
});
