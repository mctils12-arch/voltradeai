// Run: npx tsx --test client/src/lib/orbital/groundMark.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DASHES, GroundMark, plumbLine } from "./groundMark.js";
import { DOT_FRAG_SRC, DOT_VERT_SRC, GroundDotLayer, TARGET_PX } from "./groundDotLayer.js";
import { buildArcVertices, ARC_VERT_STRIDE, ARC_VERTS_PER_SEG } from "./arcLayer.js";
import { FrameProjection, inDoubles, projectFrameClip } from "../glElev.js";
import { lonLatToMercator } from "./satBuffer.js";
import { GlobeTransform, LngLat, type TestTransform } from "./mapTransformForTests.ts";

const W = 1280, H = 800;
const ISS = { lonDeg: -80, latDeg: 12, altKm: 420 };
type Line = { verts: Float32Array | null };

/** a map of MapLibre's own globe numbers, and a chip that writes down where it was told to draw */
function world() {
  const tr = new GlobeTransform({}) as TestTransform & { getProjectionDataForCustomLayer(g: boolean): never; setTransitionState(t: number, e: number): void; width: number; height: number };
  tr.resize(W, H);
  const layers: { id: string }[] = [{ id: "orbital_sats" }], registry = new Map<string, unknown>(), calls: string[] = [];
  let at: number[] | null = null, drawn: number[] | null = null, ground = 0, asked = 0, terrain = false, center = { lng: 0, lat: 0 }, linked = 0;
  const gl = new Proxy({} as Record<string, unknown>, { get: (_t, k) => {
    if (k === "getExtension") return () => null;
    if (k === "drawingBufferWidth") return W;
    if (k === "getUniformLocation") return (_p: unknown, n: string) => n;
    if (k === "uniform2f") return (n: string, x: number, y: number) => { if (n === "u_at") at = [(x + 1) / 2 * W, (1 - y) / 2 * H]; };
    if (k === "drawArrays") return () => { drawn = at; };
    if (k === "linkProgram") return () => { linked++; };
    if (/^[A-Z_0-9]+$/.test(String(k))) return String(k);
    return () => ({});
  } });
  const map = {
    style: { projection: {} as { transitionState?: number } }, transform: tr, triggerRepaint() {},
    addSource: () => calls.push("source"), addLayer(l: never, before?: string) { const x = l as { id: string; onAdd?(m: unknown, g: unknown): void }; calls.push(x.id); layers.splice(before ? layers.findIndex((v) => v.id === before) : layers.length, 0, x); if (x instanceof GroundDotLayer) x.onAdd(map as never, gl as never); },
    getLayer: (id: string) => layers.find((l) => l.id === id), removeLayer: (id: string) => { layers.splice(layers.findIndex((l) => l.id === id), 1); },
    getCenter: () => center, getTerrain: () => (terrain ? { source: "dem" } : null), queryTerrainElevation: () => { asked++; return ground; },
  };
  const mark = new GroundMark(map as never, "orbital_sats", registry);
  const dot = () => layers.find((l) => l.id === "sat-nadir-pt") as unknown as GroundDotLayer;
  const line = () => (layers.find((l) => l.id === "sat-nadir-line") as unknown as Line).verts;
  return {
    map, mark, layers, registry, calls, line, dot, links: () => linked, asked: () => asked,
    look(lng: number, lat: number, zoom: number, pitch = 0, bearing = 0, t = 1) {
      tr.setTransitionState(t, 0); tr.setBearing(bearing); tr.setPitch(pitch); tr.setZoom(zoom); tr.setCenter(new LngLat(lng, lat));
      map.style.projection.transitionState = t; center = { lng, lat };
    },
    hills(m: number, on = true) { ground = m; terrain = on; },
    frame() { drawn = null; dot().render(gl as never, { defaultProjectionData: tr.getProjectionDataForCustomLayer(true) } as never); return drawn; },
    /** where the foot of the line is drawn, by the same numbers its shader gets */
    foot() {
      const v = line()!, pd = tr.getProjectionDataForCustomLayer(true) as { projectionTransition: number }, fp = new FrameProjection();
      fp.capture(inDoubles(map, pd as never), map.style.projection.transitionState!);
      const c = projectFrameClip(fp, v[0], v[1], v[2], new Float64Array(3));
      return [(c[0] / c[2] + 1) / 2 * W, (1 - c[1] / c[2]) / 2 * H];
    },
  };
}
const apart = (a: number[] | null, b: number[]) => (a ? Math.hypot(a[0] - b[0], a[1] - b[1]) : Infinity);

test("the line goes straight up from the ground spot to the satellite", () => {
  const v = buildArcVertices([{ pts: plumbLine({ ...lonLatToMercator(-80, 12), m: 0 }, 420), color: [1, 1, 1, 1] }]);
  assert.equal(v.length / ARC_VERT_STRIDE / ARC_VERTS_PER_SEG, DASHES, "dashes, each on its own");
  let low = Infinity, high = 0;
  for (let i = 0; i < v.length; i += ARC_VERT_STRIDE) {
    assert.ok(v[i] === v[0] && v[i + 1] === v[1], "never leaves the point under it");
    low = Math.min(low, v[i + 2]); high = Math.max(high, v[i + 2]);
  }
  assert.ok(low === 0 && high > 0.9 * 420_000 && high <= 420_000, `${low} to ${high} m`);
});

test("dot and line stand on the same spot in the very same frame, however fast the satellite goes (owner 2026-12-29: the dot lags)", () => {
  const w = world();
  // turned, tilted, close, far, in the change from globe to flat, and flat
  for (const [zoom, pitch, bearing, t] of [[2, 0, 0, 1], [4.5, 60, 0, 1], [6, 45, 130, 1], [9, 70, -60, 1], [11.5, 60, 20, 0.4], [12.5, 50, 80, 0]]) {
    let step = 0, last: number[] | null = null;
    for (let i = 0; i < 20; i++) {
      // 7.5 km a second at 60 frames, and once a whole degree in one frame (time running fast)
      const lonDeg = -80 + i * 0.0011 * (zoom < 5 ? 900 : 1);
      w.look(-80 + i * 0.0004, 12, zoom, pitch, bearing + i, t);
      w.mark.show({ ...ISS, lonDeg }, i * 16);
      const at = w.frame();
      assert.ok(apart(at, w.foot()) < 0.6, `zoom ${zoom} frame ${i}: dot ${at}, line ${w.foot()}`);
      if (last) step = Math.max(step, apart(at, last));
      last = at;
    }
    assert.ok(step > 0.05, `it did move, ${step} px`);
  }
});

test("over the poles and the date line, and gone behind the Earth, dot and line stay together", () => {
  const w = world();
  for (const latDeg of [89.9, 86, 84, -84, -89]) for (const lonDeg of [-179.99, 179.99, 0]) {
    w.look(lonDeg, Math.sign(latDeg) * 80, 3, 40);
    w.mark.show({ lonDeg, latDeg, altKm: 700 }, 0);
    assert.ok(apart(w.frame(), w.foot()) < 0.6, `${latDeg}, ${lonDeg}`);
  }
  for (const [eye, lonDeg] of [[179.95, -179.95], [-179.95, 179.95]]) for (const t of [1, 0.5, 0]) {
    w.look(eye, 10, 11.9, 0, 0, t);
    w.mark.show({ lonDeg, latDeg: 10, altKm: 500 }, 0);
    const at = w.frame();
    assert.ok(at && apart(at, w.foot()) < 1.5 && Math.abs(at[0] - W / 2) < W / 2, `just across the line, globe ${t}: ${at}`);
  }
  w.look(100, -12, 2);
  w.mark.show(ISS, 0);
  assert.equal(w.frame(), null, "the far side of the Earth hides it");
});

test("on 3D ground both stand on the hill, ride over mountains without hopping, and the ground is asked five times a second at most", () => {
  const w = world();
  w.look(-80, 12, 9, 60);
  w.hills(2500);
  w.mark.show(ISS, 1000);
  assert.equal(w.line()![2], 2500, "on the hill from the first frame");
  const hill = w.frame()!;
  assert.ok(apart(hill, w.foot()) < 0.1);
  w.hills(500);
  let prev = 2500;
  for (let i = 1; i <= 120; i++) {
    w.mark.show(ISS, 1000 + i * 16.7);
    const m = w.line()![2];
    assert.ok(m <= prev && prev - m < 160, `frame ${i}: ${prev} to ${m} m`);
    assert.ok(apart(w.frame(), w.foot()) < 0.1);
    prev = m;
  }
  assert.ok(prev < 510 && w.asked() <= 12, `${prev} m, asked ${w.asked()} times in 2 s`);
  w.hills(500, false);
  w.mark.show(ISS, 4000);
  assert.equal(w.line()![2], 0, "3D ground off: back on the plain map");
  w.hills(NaN);
  w.mark.show(ISS, 5000);
  assert.equal(w.line()![2], 0, "no height known: never a made-up one");
});

test("the target faces the reader at every tilt, at the size it always had, in one square", () => {
  assert.deepEqual(TARGET_PX, { dot: 4.5, rim: 6, ringIn: 11, ringOut: 13, shade: 15 });
  assert.match(DOT_VERT_SRC, /gl_Position = vec4\(u_at \+ c \* u_half, 0\.0, 1\.0\);/, "a square on the screen, whatever the map does");
  assert.match(DOT_FRAG_SRC, /length\(v_px\)/, "and round in it");
});

test("nothing of the mark goes through a map source or a worker, which is what made the dot late", () => {
  const w = world();
  for (let i = 0; i < 5; i++) w.mark.show({ ...ISS, lonDeg: -80 + i }, i);
  assert.deepEqual(w.calls, ["sat-nadir-pt", "sat-nadir-line"], "two layers, made once, no source");
  for (const f of ["groundMark", "groundDotLayer"]) assert.ok(!/setData|addSource|GeoJSONSource/.test(readFileSync(new URL(`./${f}.ts`, import.meta.url), "utf8")), f);
});

test("it is made on first use, stands under the satellites, and leaves nothing behind", () => {
  const w = world();
  w.mark.show(null, 0);
  assert.equal(w.layers.length, 1, "off costs nothing");
  w.look(-80, 12, 4);
  w.mark.show(ISS, 0);
  assert.ok(w.frame());
  assert.deepEqual(w.layers.map((l) => l.id), ["sat-nadir-pt", "sat-nadir-line", "orbital_sats"], "the satellite is drawn over its own mark");
  assert.deepEqual([...w.registry.keys()].sort(), ["sat-nadir-line", "sat-nadir-pt"], "both come back after a lost graphics context");
  w.frame(); w.frame();
  assert.equal(w.links(), 1, "one program, built once");
  w.mark.show(null, 1);
  assert.equal(w.frame(), null, "off: nothing drawn");
  w.mark.dispose();
  assert.deepEqual([w.layers.map((l) => l.id), w.registry.size], [["orbital_sats"], 0]);
  w.mark.show(ISS, 2);
  assert.ok(w.frame(), "and it can be switched on again");
});
