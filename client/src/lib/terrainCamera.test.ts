// The camera stays above the ground in 3D (lib/terrainCamera.ts).
// Run: npx tsx --test client/src/lib/terrainCamera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { CLEARANCE, cameraDistanceM, clearanceM, installTerrainCamera, liftCamera, patchFarPlane, underCamera, type CameraPose } from "./terrainCamera";
import { setGlobeCenterElevationActive } from "./orbital/globeCenterElevation";

const RAD = Math.PI / 180;
/** the live view that filled the screen with stripes: Grand Canyon, 2026-12-27 */
const CANYON: CameraPose = { center: { lng: -112.093, lat: 36.095 }, zoom: 13.2, pitch: 72, bearing: 20, distPx: 709.5, tileSize: 512 };
const CENTER_ELEV = 1206; // canyon floor side, exaggerated
const RIM = 2801; // ground under the camera

const altOf = (p: CameraPose, elev: number) => Math.cos(p.pitch * RAD) * cameraDistanceM(p) + elev;

test("the canyon view is lifted clear of the rim, over the same ground, looking at the same spot", () => {
  assert.ok(altOf(CANYON, CENTER_ELEV) < RIM, "the reported view really is under the rim");
  const lift = liftCamera(CANYON, CENTER_ELEV, RIM);
  assert.ok(lift);
  const after = { ...CANYON, ...lift };
  assert.ok(altOf(after, CENTER_ELEV) >= RIM + clearanceM(cameraDistanceM(CANYON)) - 0.5);
  const a = underCamera(CANYON), c = underCamera(after);
  assert.ok(Math.abs(a.lat - c.lat) < 1e-9 && Math.abs(a.lng - c.lng) < 1e-9);
  assert.ok(lift.pitch < CANYON.pitch && lift.zoom < CANYON.zoom);
});

test("a camera that is high enough is left alone, and unknown heights never move it", () => {
  assert.equal(liftCamera(CANYON, RIM, RIM), null); // looking at the rim from above it
  assert.equal(liftCamera({ ...CANYON, pitch: 0 }, 0, 0), null);
  assert.equal(liftCamera(CANYON, NaN, RIM), null);
  assert.equal(liftCamera(CANYON, CENTER_ELEV, NaN), null);
  assert.equal(liftCamera({ ...CANYON, distPx: NaN }, CENTER_ELEV, RIM), null);
});

test("lifting is stable: a lifted camera asks for nothing more of note", () => {
  const p = { ...CANYON, ...liftCamera(CANYON, CENTER_ELEV, RIM)! };
  const again = liftCamera(p, CENTER_ELEV, RIM);
  if (again) assert.ok(Math.abs(again.pitch - p.pitch) < 2 && Math.abs(again.zoom - p.zoom) < 0.05);
});

test("clearance grows with distance between its two bounds", () => {
  assert.equal(clearanceM(10), CLEARANCE.MIN_M);
  assert.equal(clearanceM(5000), 450);
  assert.equal(clearanceM(1e6), CLEARANCE.MAX_M);
});

test("the point under the camera lies behind the centre, away from where it looks", () => {
  const n = underCamera({ ...CANYON, bearing: 0 });
  assert.ok(n.lat < CANYON.center.lat && Math.abs(n.lng - CANYON.center.lng) < 1e-12);
  const e = underCamera({ ...CANYON, bearing: 90 });
  assert.ok(e.lng < CANYON.center.lng && Math.abs(e.lat - CANYON.center.lat) < 1e-9);
});

// ── the attachment ─────────────────────────────────────────────────────────
class LL { constructor(public lng: number, public lat: number) {} }

/** the slices of MapLibre's Map this touches, over ground that is RIM high
 *  behind the camera and CENTER_ELEV at the centre */
function fakeMap() {
  const on: Record<string, ((e: never) => void)[]> = {};
  const jumps: object[] = [];
  let moving = false;
  const center = new LL(CANYON.center.lng, CANYON.center.lat);
  const zooms: number[] = [];
  const map = {
    terrain: { getElevationForLngLatZoom: (p: unknown, z: number) => { zooms.push(z); return (p as LL).lat === center.lat ? CENTER_ELEV : RIM; } } as { getElevationForLngLatZoom(p: unknown, z: number): number } | null,
    transform: { center, zoom: CANYON.zoom, pitch: CANYON.pitch, bearing: CANYON.bearing, elevation: 0, tileZoom: 13, tileSize: 512, cameraToCenterDistance: CANYON.distPx },
    _elevationFreeze: false,
    getTerrain: () => ({ source: "terrain-dem" }),
    isMoving: () => moving,
    jumpTo: (o: object) => { jumps.push(o); Object.assign(map.transform, map._elevateCameraIfInsideTerrain!(map.transform)); },
    on: (t: string, f: (e: never) => void) => { (on[t] ??= []).push(f); },
    off: (t: string, f: (e: never) => void) => { on[t] = (on[t] ?? []).filter((x) => x !== f); },
  } as unknown as Parameters<typeof installTerrainCamera>[0] & { _elevateCameraIfInsideTerrain: (tr: unknown) => { pitch?: number; zoom?: number } };
  Object.setPrototypeOf(map, { _elevateCameraIfInsideTerrain: () => ({}) });
  return { map, jumps, zooms, on, fire: (t: string, e: object = {}) => (on[t] ?? []).forEach((f) => f(e as never)), setMoving: (v: boolean) => { moving = v; } };
}
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("the guard answers with a lift, judged with whole-number zooms and the ground at the centre", () => {
  const { map, zooms } = fakeMap();
  const off = installTerrainCamera(map, 1)!;
  const r = map._elevateCameraIfInsideTerrain(map.transform);
  assert.ok(r.pitch! < 72 && r.zoom! < 13.2);
  assert.ok(zooms.every(Number.isInteger), "a fractional zoom names no elevation tile");
  map.terrain = null;
  assert.deepEqual(map._elevateCameraIfInsideTerrain(map.transform), {});
  off();
});

test("a held craft: its own height is the centre's, and the camera may come down beside it", () => {
  // 60 m from a plane on an airfield 1,600 m up, looking nearly along the ground: 8 m over it
  const p = { center: { lng: -104.67, lat: 39.85 }, pitch: 82, bearing: 0, distPx: 826, tileSize: 512 };
  const zoom = Math.log2((826 * 40_075_016.686 * Math.cos((39.85 * Math.PI) / 180)) / (512 * 60)), pose = { ...p, zoom };
  assert.equal(liftCamera(pose, 1600, 1600, CLEARANCE.HELD_MIN_M), null);
  assert.ok(liftCamera(pose, 1600, 1600)!.pitch < 70, "what the free camera keeps to would lift it out of the view");
  assert.ok(liftCamera({ ...pose, pitch: 89 }, 1600, 1600, CLEARANCE.HELD_MIN_M), "it still never goes into the ground");
  const src = readFileSync(new URL("./terrainCamera.ts", import.meta.url), "utf8");
  assert.match(src, /const held = map\._centerClampedToGround === false;\s*const centerElev = held \|\| map\._elevationFreeze \? tr\.elevation/);
});

test("an elevation tile arriving under a resting camera re-checks once; other tiles and moving cameras do not", async () => {
  const { map, jumps, fire, setMoving } = fakeMap();
  const off = installTerrainCamera(map, 1)!;
  fire("data", { sourceId: "imagery", tile: {} });
  fire("data", { sourceId: "terrain-dem" });
  await wait(10);
  assert.equal(jumps.length, 0);
  setMoving(true);
  fire("data", { sourceId: "terrain-dem", tile: {} });
  await wait(10);
  assert.equal(jumps.length, 0);
  setMoving(false);
  for (let i = 0; i < 5; i++) fire("data", { sourceId: "terrain-dem", tile: {} });
  await wait(10);
  assert.equal(jumps.length, 1);
  off();
});

test("the height freeze an ease leaves behind is released when the camera rests", async () => {
  const { map, fire } = fakeMap();
  const off = installTerrainCamera(map, 1)!;
  map._elevationFreeze = true;
  fire("moveend");
  await wait(10);
  assert.equal(map._elevationFreeze, false);
  off();
});

test("a centre held above the ground is judged, and jumped, at its own height; the raised globe not at all", async () => {
  const { map, jumps, fire } = fakeMap();
  const off = installTerrainCamera(map, 1)!;
  // following a plane 9 km up over the rim: the camera is in clear air
  map._centerClampedToGround = false; map.transform.elevation = 9000;
  assert.deepEqual(map._elevateCameraIfInsideTerrain(map.transform), {});
  fire("moveend"); await wait(10);
  assert.equal(jumps.length, 0);
  // the same plane down in the canyon: lifted, and the centre keeps its height
  map.transform.elevation = CENTER_ELEV + 40;
  fire("moveend"); await wait(10);
  assert.deepEqual(jumps, [{ elevation: CENTER_ELEV + 40 }]);
  // a satellite: whatever the ground says, the satellite camera is the only one
  Object.assign(map.transform, { elevation: 468_000, zoom: 6, pitch: 100 }); map._elevationFreeze = true;
  setGlobeCenterElevationActive(true);
  try {
    assert.deepEqual(map._elevateCameraIfInsideTerrain(map.transform), {});
    fire("moveend"); fire("data", { sourceId: "terrain-dem", tile: {} }); await wait(10);
    assert.equal(jumps.length, 1);
  } finally { setGlobeCenterElevationActive(false); }
  off();
});

test("dispose puts MapLibre's own method back and stops listening", () => {
  const { map, on } = fakeMap();
  const off = installTerrainCamera(map, 1)!;
  off();
  assert.equal(Object.prototype.hasOwnProperty.call(map, "_elevateCameraIfInsideTerrain"), false);
  assert.equal(on.moveend.length + on.data.length, 0);
});

test("a MapLibre without the guard is left as it is", () => {
  assert.equal(installTerrainCamera({ transform: {} } as never), null);
});

test("on release of a drag over relief the globe's own transform takes the corrected centre", () => {
  class Globe {
    _globeness = 0; own = "old";
    _mercatorTransform = { v: "old", recalculateZoomAndCenter() { this.v = "new"; } };
    center = new LL(0, 0); zoom = 13; pitch = 0; bearing = 0; elevation = 0; tileZoom = 13; tileSize = 512; cameraToCenterDistance = 700;
    apply(that: { v: string }) { this.own = that.v; }
    recalculateZoomAndCenter() { this._mercatorTransform.recalculateZoomAndCenter(); } // as MapLibre has it: self untouched
  }
  const { map } = fakeMap();
  const g = new Globe();
  map.transform = g as never;
  const off = installTerrainCamera(map, 1)!;
  map._elevateCameraIfInsideTerrain(g);
  const clone = new Globe(); // camera updates run on clones
  clone.recalculateZoomAndCenter();
  assert.equal(clone.own, "new");
  const round = new Globe(); round._globeness = 1;
  round.recalculateZoomAndCenter();
  assert.equal(round.own, "old", "the round globe keeps MapLibre's own behaviour");
  off();
});

test("with the time bar open the ground is drawn to the horizon at any tilt, on the installed MapLibre's own transform", async () => {
  const { GlobeTransform, LngLat } = await import("./orbital/mapTransformForTests.ts");
  type T = InstanceType<typeof GlobeTransform> & { farZ: number; nearZ: number; cameraToCenterDistance: number; setTransitionState(t: number, e: number): void };
  const far = (pitch: number, bottom: number, top = 0) => {
    const tr = new GlobeTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85 }) as T;
    tr.resize(1280, 551); tr.setTransitionState(0, 0); tr.setZoom(18.4); tr.setCenter(new LngLat(-80.94, 35.21)); tr.setPitch(pitch);
    tr.setPadding({ top, bottom, left: 704, right: 0 });
    return tr.farZ / tr.cameraToCenterDistance;
  };
  const open = [70, 80, 84].map((p) => far(p, 199)), shut = [70, 80, 84].map((p) => far(p, 0)), low = far(80, 0, 150);
  open.forEach((f, i) => assert.ok(f < shut[i] / 3, `tilt ${[70, 80, 84][i]}: ${f} against ${shut[i]}`));
  assert.ok(open[2] < shut[2] / 8, "MapLibre as installed; when this fails it is fixed there and patchFarPlane can go");
  assert.equal(patchFarPlane(new GlobeTransform({})), true);
  assert.equal(patchFarPlane(new GlobeTransform({})), true, "once is enough");
  [70, 80, 84].forEach((p, i) => {
    assert.ok(Math.abs(far(p, 199) / shut[i] - 1) < 1e-9, `tilt ${p}: as far as with the bar closed`);
    assert.equal(far(p, 0), shut[i]);
  });
  assert.equal(far(80, 0, 150), low, "a middle moved down is MapLibre's own");
  assert.equal(patchFarPlane({}), false);
  assert.equal(patchFarPlane(null), false);
});

// PINS: the five faults, as the installed build still has them. When an
// upgrade fixes one, this fails and the matching part here can go.
test("the installed maplibre-gl still needs this module and still has its hooks", () => {
  const pkgDir = dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json"));
  const dev = readFileSync(join(pkgDir, "dist", "maplibre-gl-dev.js"), "utf8");
  const has = (s: string) => assert.ok(dev.includes(s), `maplibre-gl no longer contains: ${s}`);
  has("modifiers.push(tr => this._elevateCameraIfInsideTerrain(tr))");
  has("this.terrain.getElevationForLngLatZoom(cameraLngLat, tr.zoom)");
  has("Math.cos(this.pitchInRadians) * this._cameraToCenterDistance / this._pixelPerMeter");
  assert.equal(dev.match(/_helper\._pixelPerMeter = /g)?.length, 1, "more than one transform sets _pixelPerMeter now");
  has("this._elevationFreeze = true;");
  has("this._mercatorTransform.recalculateZoomAndCenter(terrain);");
});
