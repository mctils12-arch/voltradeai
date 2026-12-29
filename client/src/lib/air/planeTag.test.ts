// The callsign tag holds still over the plane. Run: npx tsx --test client/src/lib/air/planeTag.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { HELD_FRAMES, HeldPlane, SteadyTag, TAG_STILL_FRAMES } from "./planeTag.ts";
import { FlightTrackLayer } from "./flightTrackLayer.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { planeCamera } from "../planeCamera.ts";
import { GlobeTransform, LngLat, type TestTransform } from "../orbital/mapTransformForTests.ts";

type P = { x: number; y: number };
const W = 1280, H = 800;
/** the page's track layer with everything but its drawing calls, on MapLibre's own globe transform */
function rig() {
  const tr = new GlobeTransform({}) as TestTransform & { getProjectionDataForCustomLayer(globe: boolean): unknown };
  tr.resize(W, H);
  (tr as unknown as { setTransitionState(globe: number, err: number): void }).setTransitionState(0, 0); // zoomed in the map is flat
  const layer = new FlightTrackLayer();
  const l = layer as unknown as { map: unknown; renderInner: () => void };
  l.map = { getCanvas: () => ({ clientWidth: W, clientHeight: H }), triggerRepaint: () => {}, transform: tr };
  l.renderInner = () => {};
  const aim = (at: { lng: number; lat: number }, altM: number, craftZoom: number, pitch: number) => {
    const cam = planeCamera({ ...at, altM, bearing: 30, pitch, craftZoom, camPx: 1.5 * H });
    tr.setBearing(30); tr.setPitch(pitch); tr.setZoom(cam.zoom); tr.setCenter(new LngLat(cam.lng, cam.lat));
  };
  const draw = () => layer.render({} as WebGL2RenderingContext, { defaultProjectionData: tr.getProjectionDataForCustomLayer(true) } as never);
  const at = (p: { lng: number; lat: number }, altM: number) => {
    const m = lonLatToMercator(p.lng, p.lat);
    return { mercX: m.x, mercY: m.y, altM };
  };
  return { layer, aim, draw, at };
}
const JET = 250 / (111320 * Math.cos(37 * Math.PI / 180)); // degrees of longitude a second at 250 m/s
const plane = (tMs: number) => ({ lng: -77.5 + JET * tMs / 1000, lat: 37 });
const FRAMES = [16, 17, 33, 16, 50, 17, 16, 83, 16, 33, 17, 16, 50, 16, 17, 33]; // a busy map's frame lengths
const spread = (g: P[]) => Math.max(
  Math.max(...g.map((p) => p.x)) - Math.min(...g.map((p) => p.x)),
  Math.max(...g.map((p) => p.y)) - Math.min(...g.map((p) => p.y)));

test("following on uneven frames: the tag stays on the plane to a hundredth of a pixel; it used to swing by the frame", () => {
  const ALT = 8230, r = rig();
  const gapNew: P[] = [], gapOld: P[] = [], planeAt: P[] = [];
  let t = 0;
  r.aim(plane(0), ALT, 13, 62);
  r.layer.setTag(r.at(plane(0), ALT), () => {});
  r.draw();
  for (const dt of FRAMES) {
    t += dt;
    const p = r.at(plane(t), ALT);
    // the old way: this frame's place seen with the last drawn frame's view
    const old = r.layer.projectToScreen(p.mercX, p.mercY, ALT, W, H)!;
    let tag: P | null = null;
    r.aim(plane(t), ALT, 13, 62);
    r.layer.setTag(p, (at) => { tag = at; });
    assert.equal(tag, null, "nothing is placed before the frame is drawn");
    r.draw();
    const drawn = r.layer.projectToScreen(p.mercX, p.mercY, ALT, W, H)!;
    planeAt.push(drawn);
    gapNew.push({ x: tag!.x - drawn.x, y: tag!.y - drawn.y });
    gapOld.push({ x: old.x - drawn.x, y: old.y - drawn.y });
  }
  assert.ok(spread(gapOld) > 1, `the shaking: ${spread(gapOld).toFixed(2)} px`);
  assert.ok(spread(gapNew) < 0.01, `now: ${spread(gapNew)} px`);
  assert.ok(spread(planeAt) < 0.05, `and the plane itself stands mid-view: ${spread(planeAt)} px`);
});

test("the map moved by hand: the tag goes with the plane in the same frame", () => {
  const r = rig(), p = r.at(plane(0), 3000), got: P[] = [];
  r.layer.setTag(p, (at) => { if (at) got.push(at); });
  for (const dx of [0, 0.002, 0.005, 0.011]) {
    r.aim({ lng: -77.5 + dx, lat: 37 }, 0, 12, 40);
    r.draw(); // no new position came: the frame alone places the tag
    const q = r.layer.projectToScreen(p.mercX, p.mercY, 3000, W, H)!;
    assert.deepEqual(got.at(-1), q);
  }
  assert.ok(got[3].x < got[0].x - 10, "and it did move");
  r.layer.setTag(null);
  r.draw();
  assert.equal(got.length, 4, "no tag, nothing placed");
});

test("a tag that stands still rests on whole pixels; one that moves is never rounded", () => {
  const s = new SteadyTag();
  for (let i = 0; i < 20; i++) assert.deepEqual(s.place(100 + i * 0.37, 50.2), { x: 100 + i * 0.37, y: 50.2 });
  // now it hovers at the edge between two pixels, as a held plane's numbers do
  let last: P = { x: 0, y: 0 };
  for (let i = 0; i <= TAG_STILL_FRAMES; i++) last = s.place(200.5 + (i % 2) * 0.02, 50.49);
  assert.ok(Number.isInteger(last.x) && Number.isInteger(last.y));
  for (let i = 0; i < 60; i++) assert.deepEqual(s.place(200.5 + (i % 2 ? 0.03 : -0.03), 50.5), last, "no flicker between two pixels");
  // a slow drift moves it on, a pixel at a time
  let x = 200.5; const seen = new Set<number>();
  for (let i = 0; i < 200; i++) seen.add(s.place(x += 0.02, 50.5).x);
  assert.ok(seen.size >= 3 && seen.size <= 6, `${seen.size} steps over 4 px`);
  // on a sharper screen the rest is a device pixel
  const d = new SteadyTag();
  for (let i = 0; i <= TAG_STILL_FRAMES; i++) last = d.place(10.3, 10.7, 2);
  assert.deepEqual(last, { x: 10.5, y: 10.5 });
});

test("while the camera holds the plane nothing else moves it; it lets go when the camera stops", () => {
  const h = new HeldPlane<number>();
  assert.equal(h.tick(), false);
  for (let i = 0; i < 5; i++) { h.set(i); assert.equal(h.get(), i); assert.equal(h.tick(), true); }
  // paced to every other frame on a slow machine: still the camera's
  h.set(9); h.tick(); assert.equal(h.get(), 9); assert.equal(h.tick(), true);
  for (let i = 0; i < HELD_FRAMES; i++) h.tick();
  assert.equal(h.get(), null);
  assert.equal(h.tick(), false);
  h.set(1); h.clear(); assert.equal(h.get(), null);
});

test("the page: the camera's step moves the held plane, and only the layer places the tag", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  const nav = readFileSync(new URL("../../components/MapNavCluster.tsx", import.meta.url), "utf8");
  const css = readFileSync(new URL("../../index.css", import.meta.url), "utf8");
  assert.match(page, /onFollowFrame=\{onFollowFrame\}/);
  assert.match(page, /if \(heldPlaneRef\.current\.tick\(\)\) return;/);
  assert.match(page, /layer\.setTag\(\{ mercX: mm\.x, mercY: mm\.y, altM: tagAlt \}, placeFlightTag\)/);
  assert.doesNotMatch(page, /tag\.style\.(left|top) =/);
  assert.ok(nav.indexOf("aimedRef.current?.(ft, rig.cur.zoom)") > nav.indexOf("map.jumpTo({"), "after the camera is aimed");
  const rule = css.slice(css.indexOf(".vt-flight-tag {"), css.indexOf("}", css.indexOf(".vt-flight-tag {")));
  assert.match(rule, /left: 0; top: 0;/);
  assert.doesNotMatch(rule, /\n\s*transform:/, "the frame's own transform places it");
});
