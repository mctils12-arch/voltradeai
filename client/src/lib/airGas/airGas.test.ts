import { test } from "node:test";
import assert from "node:assert/strict";
import { mat4, vec3, vec4 } from "gl-matrix";
import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import {
  GAS_STRIDE, MAX_SIDE_KM, MARK_CORNER, MARK_END, MARK_KIND, MARK_OPEN, NOISE_N, OPEN_FADE_M, OPEN_TOP_M,
  flatRays, gasBoxes, gasGeometry, gasNoise, gasOrder, globeRays, insideOf, openAbove, openFades, runAwayKm, runShows, standOf, type GasShelf,
} from "./gasModel.ts";
import { GasMesh, gasMegabytes, spans } from "./gasRenderer.ts";

const box = (lat: number, lon: number, d: number, back = false): [number, number][] => { const r: [number, number][] = [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]]; return back ? r.reverse() : r; };
const shelf = (over: Partial<GasShelf> = {}): GasShelf => ({ kind: 0, floorM: 0, ceilM: 3000, rings: [box(35.2, -80.9, 0.1)], ...over });

test("gas geometry: a closed volume whichever way the file winds it — the triangles cover the outline once, holes left out, all facing up", () => {
  for (const back of [false, true]) {
    const g = gasGeometry([shelf({ rings: [box(35.2, -80.9, 0.12, back), box(35.2, -80.9, 0.06, back)] })]);
    let sum = 0;
    for (let i = 0; i < g.tops.length; i += 3) {
      const p = [0, 1, 2].map((k) => g.tops[i + k] * GAS_STRIDE).map((o) => [g.corners[o], -g.corners[o + 1]]);
      const a = ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])) / 2;
      assert.ok(a > 0, "seen from above every triangle turns the same way"); sum += a;
    }
    const size = (r: [number, number][]): number => { const m = r.map(([x, y]) => lonLatToMercator(x, y)); return Math.abs(m.slice(0, -1).reduce((s, q, i) => s + q.x * m[i + 1].y - m[i + 1].x * q.y, 0) / 2); };
    assert.ok(Math.abs(sum / (size(box(35.2, -80.9, 0.12)) - size(box(35.2, -80.9, 0.06))) - 1) < 1e-4, "the hole is a hole");
    // walls look outward: the outside runs one way, a hole the other
    const turn = (from: number): number => { let s = 0; for (let v = from; v < from + 4; v++) { const o = v * GAS_STRIDE; s += g.corners[o] * -g.corners[o + GAS_STRIDE + 1] - g.corners[o + GAS_STRIDE] * -g.corners[o + 1]; } return Math.sign(s); };
    assert.deepEqual([turn(0), turn(5)], [1, -1]);
  }
});

test("gas geometry: a corner of the file is a corner of the drawing, to a metre; sharp corners get a post, an arc none", () => {
  const arc: [number, number][] = Array.from({ length: 72 }, (_, i) => [-80.9 + 0.2 * Math.cos((i / 36) * Math.PI), 35.2 + 0.16 * Math.sin((i / 36) * Math.PI)]); arc.push(arc[0]);
  const g = gasGeometry([shelf(), shelf({ kind: 2, rings: [arc] })]);
  for (let v = 0; v < 5; v++) {
    const [lon, lat] = box(35.2, -80.9, 0.1)[v], m = lonLatToMercator(lon, lat);
    assert.ok(Math.hypot(g.corners[v * GAS_STRIDE] - m.x, g.corners[v * GAS_STRIDE + 1] - m.y) * 40_075_017 < 2);
    assert.ok(g.corners[v * GAS_STRIDE + 4] & MARK_CORNER);
  }
  assert.ok(g.corners[4 * GAS_STRIDE + 4] & MARK_END, "no wall runs on from one ring to the next");
  for (let v = 5; v < g.count; v++) { const k = g.corners[v * GAS_STRIDE + 4]; assert.equal(k & MARK_CORNER, 0); assert.equal(k & MARK_KIND, 2); }
});

test("an area the size of a state keeps its shape on a round earth: no side is long enough to cut under it, and nothing opens up between the parts", () => {
  const big = shelf({ rings: [box(35.2, -80.9, 2.5), box(35.2, -80.9, 0.4)] }), g = gasGeometry([big]);
  const at = (v: number): number[] => { const lon = g.corners[v * GAS_STRIDE] * 2 * Math.PI - Math.PI, lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * g.corners[v * GAS_STRIDE + 1]))); return [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)]; };
  const km = (a: number, b: number): number => { const p = at(a), q = at(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) * 6371; };
  const sides = new Map<string, number>(); let longest = 0;
  for (let i = 0; i < g.tops.length; i += 3) for (let k = 0; k < 3; k++) {
    const a = g.tops[i + k], b = g.tops[i + (k + 1) % 3]; longest = Math.max(longest, km(a, b));
    sides.set(`${a},${b}`, (sides.get(`${a},${b}`) ?? 0) + 1);
  }
  assert.ok(longest <= MAX_SIDE_KM * 1.001, `${longest} km`); assert.ok((longest * 1000) ** 2 / (8 * 6_371_000) < 32, "under 32 m below the true arc");
  // every side is walked once each way (inside) or lies on the outline, where a wall stands on the same two corners
  const wall = new Set<string>(); for (let v = 0; v + 1 < g.count; v++) if (!(g.corners[v * GAS_STRIDE + 4] & MARK_END)) wall.add(`${v},${v + 1}`);
  const same = (v: number): number => { const o = v * GAS_STRIDE; if (g.corners[o + 4] & MARK_END) for (let w = 0; w < v; w++) if (g.corners[w * GAS_STRIDE] === g.corners[o] && g.corners[w * GAS_STRIDE + 1] === g.corners[o + 1]) return w; return v; };
  const walls = new Set([...wall].map((x) => { const [a, b] = x.split(",").map(Number); return `${a},${same(b)}`; }));
  for (const [s, n] of sides) { assert.equal(n, 1); const back = s.split(",").reverse().join(","); assert.ok(sides.has(back) !== walls.has(s), `side ${s}`); }
  assert.equal([...walls].filter((x) => !sides.has(x)).length, 0);
});

test("areas without a ceiling are gas near the camera and only an outline toward the horizon, where thousands lie one behind another", () => {
  for (const up of [0, 5, 40, 150, 400]) {
    const [a, b] = openFades(up);
    assert.ok(b > a && a >= 30 && a >= 1.29 * up, "all one sees looking straight down is whole");
    if (up <= 150) { const horizon = Math.sqrt(up * (2 * 6371 + up)); if (horizon > 200) assert.ok(b < horizon * 0.75, `${up} km up: gone at ${b}, horizon ${horizon}`); }
  }
  // kept in runs of their own, the ones as wide as a state apart from their small neighbours, so far ones cost nothing
  const small = shelf({ ceilM: null, floorM: 213 }), wideOne = shelf({ ceilM: null, floorM: 213, rings: [box(35.2, -80.9, 2.5)] }), g = gasGeometry(gasOrder([shelf(), small, wideOne]));
  assert.deepEqual(g.runs.map((r) => r.open), [false, true, true]);
  assert.ok(g.runs[1].km < 60 && g.runs[2].km > 200); assert.ok(Math.abs(g.runs[1].topKm - (0.213 + OPEN_TOP_M / 1000)) < 1e-6);
});

test("open shelves: no ceiling is drawn as one; the gas over the floor adds up to what it thins to", () => {
  const g = gasGeometry([shelf({ ceilM: null, thinM: 1500 })]);
  assert.equal(g.corners[3], 1500 + OPEN_TOP_M); assert.ok(g.corners[4] & MARK_OPEN);
  assert.ok(Math.abs(openAbove(1500, 1500) - OPEN_FADE_M / 1000) < 1e-12);
  assert.ok(Math.abs(openAbove(0, 1500) - openAbove(1500, 1500) - 1.5) < 1e-12, "full gas below where it starts to thin");
  let sum = 0; for (let z = 1505; z < 9000; z += 10) sum += Math.exp(-(z - 1500) / OPEN_FADE_M) * 0.01;
  assert.ok(Math.abs(sum - openAbove(1500, 1500)) < 1e-4);
  assert.ok(openAbove(1500 + OPEN_TOP_M, 1500) < 0.02 * openAbove(1500, 1500), "nothing is left to see where the shape ends");
});

const view = (lon: number, lat: number, altKm: number, tilt = 0): Float64Array => {
  const la = (lat * Math.PI) / 180, lo = (lon * Math.PI) / 180, up = vec3.fromValues(Math.sin(lo) * Math.cos(la), Math.sin(la), Math.cos(lo) * Math.cos(la)), north = vec3.fromValues(-Math.sin(lo) * Math.sin(la), Math.cos(la), -Math.cos(lo) * Math.sin(la));
  const eye = vec3.scale(vec3.create(), up, 1 + altKm / 6371.0088), look = vec3.create();
  for (let i = 0; i < 3; i++) look[i] = eye[i] - up[i] * Math.cos(tilt) + north[i] * Math.sin(tilt);
  const m = mat4.create(), out = new Float64Array(16);
  mat4.multiply(m, mat4.perspective(mat4.create(), 0.6435, 16 / 9, 0.0001, 10), mat4.lookAt(mat4.create(), eye, look, tilt > 0 ? up : north));
  out.set(m); return out;
};

test("the camera read out of the matrix is the camera that made it, and a ray goes through what is drawn at its pixel", () => {
  const m = view(-80.9, 35.2, 90, 0.9), r = globeRays(m)!;
  const at = standOf(r, true), c = lonLatToMercator(-80.9, 35.2);
  assert.ok(Math.abs(at.altM - 90_000) < 600); assert.ok(Math.hypot(at.x - c.x, at.y - c.y) < 1e-4);
  const p = [0.1, 0.55, -0.83], q = vec4.transformMat4(vec4.create(), vec4.fromValues(p[0], p[1], p[2], 1), m as unknown as mat4), w = q[3], x = q[0] / w, y = q[1] / w;
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(r.eye[i] + w * (r.fwd[i] + x * r.right[i] + y * r.up[i]) - p[i]) < 1e-3, "clip w is the distance the drawing measures with");
  assert.equal(globeRays(new Float64Array(16)), null, "no camera, no drawing"); assert.equal(flatRays(new Float64Array(16)), null);
});

test("runs: what is in view is drawn, what is behind the earth or beside the window is not; nothing in view is ever left out", () => {
  const near = shelf(), far = shelf({ rings: [box(35.2, 100, 0.1)] }), side = shelf({ rings: [box(35.2, -100, 0.1)] });
  const g = gasGeometry(gasOrder([near, far, side])), r = globeRays(view(-80.9, 35.2, 90))!;
  assert.equal(g.runs.length, 3);
  assert.deepEqual(g.runs.filter((x) => runShows(x, r, true)).map((x) => Math.round(x.lon)), [-81]);
  // every corner of any run that lands inside the window belongs to a run that is kept
  const many = gasGeometry(gasOrder(Array.from({ length: 400 }, (_, i) => shelf({ rings: [box(25 + (i % 20) * 1.2, -120 + Math.floor(i / 20) * 2.7, 0.2)] }))));
  for (const [alt, tilt] of [[60, 0], [200, 1.1], [900, 0.6], [6000, 0]]) {
    const m = view(-95, 38, alt, tilt), rays = globeRays(m)!; let kept = 0;
    for (const run of many.runs) {
      if (runShows(run, rays, true)) { kept++; continue; }
      for (let v = run.v0; v < run.v1; v++) {
        const lon = many.corners[v * GAS_STRIDE] * 2 * Math.PI - Math.PI, lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * many.corners[v * GAS_STRIDE + 1])));
        const p = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)], q = vec4.transformMat4(vec4.create(), vec4.fromValues(p[0], p[1], p[2], 1), m as unknown as mat4);
        const facing = p[0] * rays.eye[0] + p[1] * rays.eye[1] + p[2] * rays.eye[2] > 1;
        assert.ok(!(facing && q[3] > 0 && Math.abs(q[0]) < q[3] && Math.abs(q[1]) < q[3]), `left out in view (${alt} km up)`);
      }
    }
    assert.ok(kept > 0 || alt < 100);
  }
  const over = lonLatToMercator(-80.9, 35.2); // the run's middle is within its own size of the shelf's
  assert.ok(Math.abs(runAwayKm(g.runs.find((x) => x.lon < -50 && x.lon > -90)!, { ...over, altM: 10_000 }) - 10) < 1);
  assert.deepEqual(spans([{ a: 0, b: 5 }, { a: 5, b: 9 }, { a: 12, b: 14 }], "a", "b"), [[0, 9], [12, 14]], "runs that follow one another are one draw");
});

test("inside: only a shelf the camera is truly in counts, with how deep; not under its floor, over its ceiling or in its hole", () => {
  const core = shelf(), ring = shelf({ kind: 1, floorM: 1000, rings: [box(35.2, -80.9, 0.3), box(35.2, -80.9, 0.1)] });
  const list = [core, ring], g = gasGeometry(list), b = gasBoxes(g);
  const at = (lon: number, altM: number): number[] => { const out: number[] = []; insideOf(g, b, { ...lonLatToMercator(lon, 35.2), altM }, (m, _c, deep) => { out.push(m & MARK_KIND, Math.round(deep / 100) * 100); }); return out; };
  assert.deepEqual(at(-80.9, 1500), [0, 1500]); assert.deepEqual(at(-80.9, 3500), []);
  assert.deepEqual(at(-80.7, 2900), [1, 100]); assert.deepEqual(at(-80.7, 500), [], "under the shelf"); assert.deepEqual(at(-80.4, 1500), []);
});

test("the grain is the same every time, uses the whole range and repeats without a seam", () => {
  const n = gasNoise(); assert.equal(gasNoise(), n); assert.equal(n.length, NOISE_N ** 3);
  assert.equal(n.reduce((a, v) => Math.min(a, v), 255), 0); assert.equal(n.reduce((a, v) => Math.max(a, v), 0), 255);
  let seam = 0, step = 0;
  for (let y = 0; y < NOISE_N; y++) { const o = y * NOISE_N; seam = Math.max(seam, Math.abs(n[o] - n[o + NOISE_N - 1])); for (let x = 1; x < NOISE_N; x++) step = Math.max(step, Math.abs(n[o + x] - n[o + x - 1])); }
  assert.ok(seam <= step * 1.5);
});

// ── on a chip that only counts ───────────────────────────────────────────────
function fakeGl() {
  const calls: Record<string, number> = {}, live = new Set<object>();
  const gl = new Proxy({ drawingBufferWidth: 1280, drawingBufferHeight: 720 } as Record<string, unknown>, { get: (o, k: string) => {
    if (k in o) return o[k];
    if (/^[A-Z0-9_]+$/.test(k)) return k;
    return (...a: unknown[]) => {
      calls[k] = (calls[k] ?? 0) + 1;
      if (/^create/.test(k)) { const x = { k }; if (k !== "createShader") live.add(x); return x; }
      if (/^delete/.test(k)) { live.delete(a[0] as object); return; }
      if (k === "getShaderParameter" || k === "getProgramParameter") return true;
      if (k === "checkFramebufferStatus") return "FRAMEBUFFER_COMPLETE";
      if (k === "isContextLost") return false;
      return k === "getUniformLocation" || k === "getExtension" ? {} : null;
    };
  } });
  return { gl: gl as unknown as WebGL2RenderingContext, calls, live };
}
const argsFor = (m: Float64Array): CustomRenderMethodInput => ({ shaderData: { variantName: "globe", vertexShaderPrelude: "", define: "" }, defaultProjectionData: { mainMatrix: m, fallbackMatrix: m, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 1 } }) as unknown as CustomRenderMethodInput;

test("the renderer: a map at rest only lays its picture down again; another camera or other shelves make it anew; all is freed", () => {
  const { gl, calls, live } = fakeGl(), map = { getContainer: () => ({ clientWidth: 1280, clientHeight: 720 }) } as unknown as MapLibreMap;
  const mesh = new GasMesh("test", map, [{ color: "#3b82f6", dense: 1, line: 1 }]);
  assert.equal(mesh.projector(), null, "no tap before the first frame");
  mesh.onAdd(gl); mesh.setShelves([shelf()]); assert.equal(mesh.step(50), true);
  const a = argsFor(view(-80.9, 35.2, 60, 0.9)), frame = (x: CustomRenderMethodInput): void => { mesh.prerender(gl, x, 1); mesh.render(gl, x, 1); };
  frame(a); assert.equal(mesh.lastError, null); assert.deepEqual([mesh.made, mesh.laid], [1, 1]);
  const up = calls.bufferData;
  for (let i = 0; i < 20; i++) frame(a);
  assert.deepEqual([mesh.made, mesh.laid], [1, 21], "nothing changed: nothing is measured again");
  mesh.setShelves([shelf()]); mesh.step(50); frame(a);
  assert.equal(mesh.made, 1, "the same list read again is no change"); assert.equal(calls.bufferData, up);
  frame(argsFor(view(-80.9, 35.2, 61, 0.9))); assert.equal(mesh.made, 2);
  mesh.setShelves([shelf({ ceilM: 2000 })]); frame(a); assert.equal(mesh.made, 3, "the old ones stand until the new are ready"); mesh.step(50); frame(a); assert.equal(mesh.made, 4); assert.ok(calls.bufferData > up);
  const p = mesh.projector()!(-80.9, 35.2, 0); assert.ok(p && Number.isFinite(p.x));
  assert.ok(live.size > 0); mesh.dispose(); mesh.dispose(); assert.equal(live.size, 0, "every buffer, picture and program is freed");
  frame(a); assert.equal(live.size, 0, "a disposed one draws nothing");
});

test("the renderer: a chip that can't is left alone after a few tries, and the map goes on", () => {
  const { gl } = fakeGl(); (gl as unknown as Record<string, unknown>).getExtension = () => null;
  const mesh = new GasMesh("test", { getContainer: () => ({ clientWidth: 800, clientHeight: 600 }) } as unknown as MapLibreMap, [{ color: "#3b82f6", dense: 1, line: 1 }]), said = console.error;
  mesh.setShelves([shelf()]); mesh.step(50); console.error = () => {};
  try { for (let i = 0; i < 30; i++) { mesh.prerender(gl, argsFor(view(-80.9, 35.2, 60)), 1); mesh.render(gl, argsFor(view(-80.9, 35.2, 60)), 1); } } finally { console.error = said; }
  assert.equal(mesh.renderErrors, 6); assert.match(mesh.lastError ?? "", /half float/);
});

test("many shelves are worked through a slice at a time and come out the same", () => {
  const mesh = new GasMesh("test", {} as unknown as MapLibreMap, [{ color: "#3b82f6", dense: 1, line: 1 }]), list = Array.from({ length: 3000 }, (_, i) => shelf({ rings: [box(30 + (i % 50) * 0.3, -110 + Math.floor(i / 50) * 0.5, 0.1)] }));
  mesh.setShelves(list); let turns = 1; while (!mesh.step(0)) turns++;
  assert.equal(turns, 3000); assert.equal(mesh.cornerCount(), gasGeometry(gasOrder(list)).count); assert.equal(mesh.step(0), true);
});

test("memory: the whole country's airspace and its picture stay under 12 MB", () => { assert.ok(gasMegabytes(187_000, 545_000) < 12); });
