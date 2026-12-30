import { test } from "node:test";
import assert from "node:assert/strict";
import { viewerCap, allCamerasOn, setAllCameras,
  cameraIconFor, cameraFeatures, camerasAlongRoute, cameraLayerSpecs, cameraLayerIds, tierAt,
  CAMERA_TIERS, StillRefresher, STILL_MIN_REFRESH_MS, stillAge, fmtAge, fitViewer, defaultViewerSize, openViewerList,
  pinchResize, stackedOrigin, VIEWER_MIN, VIEWER_MARGIN, MAX_VIEWERS, cameraLayerId, sourceOfLayer, type Camera, type Box,
} from "./cameras.ts";

function cam(over: Partial<Camera> = {}): Camera {
  return {
    id: "t:1", source: "t", source_id: "1", name: "Cam", src_lat: 37, src_lon: -122, lat: 37, lon: -122,
    snapped: false, snap_m: null, snap_ref: null, heading_deg: null, heading_field: null,
    road: { ref: "I-80", travel_direction: "West", locality: null }, stream_url: null, in_service: true,
    still_update_s: 300, sensors: [], record_at: null, ...over,
  };
}

// ── icon rotation equals source heading; none when unknown ──
import { CameraCones, viewCone, CONE_LEN_M } from "./cameraCones.ts";
import { LeanShapes } from "./leanShapes.ts";

test("icon rotation equals the published heading; arrow only when a heading exists", () => {
  assert.deepEqual(cameraIconFor({ heading_deg: 135 }), { icon: "vt-camera", rotate: 135, arrow: true });
  assert.deepEqual(cameraIconFor({ heading_deg: 0 }), { icon: "vt-camera", rotate: 0, arrow: true }, "due north is a real heading");
  assert.equal(cameraIconFor({ heading_deg: -90 }).rotate, 270);
  assert.deepEqual(cameraIconFor({ heading_deg: null }), { icon: "vt-camera-round", rotate: 0, arrow: false });
  assert.equal(cameraIconFor({ heading_deg: NaN }).arrow, false);
});

test("features carry rotation + direction flag; cones only for cameras with a heading", () => {
  const fc = cameraFeatures([cam({ id: "a", heading_deg: 200 }), cam({ id: "b" })]);
  assert.equal(fc.features[0].properties.rot, 200);
  assert.equal(fc.features[0].properties.dir, 1);
  assert.equal(fc.features[1].properties.rot, 0);
  assert.equal(fc.features[1].properties.dir, 0);
  assert.equal(fc.features[1].properties.label, "I-80 · West");
  const cones = CameraCones.of([cam({ id: "a", heading_deg: 90 }), cam({ id: "b" }), cam({ id: "c", heading_deg: NaN })]);
  assert.equal(cones.count, 1);
  assert.equal(cameraLayerSpecs().find((l) => l.type === "fill")?.["source-layer"], "shapes", "its tiles name the part they draw (lib/leanShapes.ts)");
});

test("cameras the source marks out of service are not drawn (no dead / construction frames on the map)", () => {
  const fc = cameraFeatures([cam({ id: "a" }), cam({ id: "b", in_service: false })]);
  assert.deepEqual(fc.features.map((f) => f.properties.id), ["a"]);
});

test("view cone points along the heading", () => {
  const ring = viewCone(37, -122, 90);
  const mid = ring[Math.floor(ring.length / 2)];
  assert.ok(mid[0] > -122 && Math.abs(mid[1] - 37) < 1e-4, "heading 90 = east");
  const n = viewCone(37, -122, 0);
  assert.ok(n[Math.floor(n.length / 2)][1] > 37, "heading 0 = north");
  assert.deepEqual(ring[0], ring[ring.length - 1], "closed ring");
});

test("layer sub-ids are cameras_<source>", () => {
  assert.equal(cameraLayerId("caltrans"), "cameras_caltrans");
  assert.equal(sourceOfLayer("cameras_caltrans"), "caltrans");
  assert.equal(sourceOfLayer("buoys"), null);
});

// ── zoom tiers ──
test("zoom tiers: hidden far out, cluster counts, individual icons, then arrow + cone + label", () => {
  assert.equal(tierAt(3), "hidden");
  assert.equal(tierAt(6), "clusters");
  assert.equal(tierAt(9.5), "clusters");
  assert.equal(tierAt(11), "icons");
  assert.equal(tierAt(15), "detail");
  const L = cameraLayerSpecs();
  const ids = cameraLayerIds();
  const by = (id: string) => L.find((l) => l.id === id)!;
  // nothing renders below the cluster tier
  for (const l of L) assert.ok((l.minzoom ?? 0) >= CAMERA_TIERS.clusterMin - CAMERA_TIERS.fade, `${l.id} hidden far out`);
  // clusters only up to the cluster tier; individual icons never claim cluster features
  assert.equal(by(ids.clusters).maxzoom, CAMERA_TIERS.clusterMaxZoom + 1);
  assert.deepEqual(by(ids.clusters).filter, ["has", "point_count"]);
  assert.deepEqual(by(ids.icons).filter, ["!", ["has", "point_count"]]);
  // mid zoom: no labels; arrow/cone/label only in the detail tier
  for (const id of [ids.labels, ids.arrows, ids.cone]) assert.ok(by(id).minzoom! >= CAMERA_TIERS.detailMin - CAMERA_TIERS.fade);
  // the arrow only for cameras with a published heading
  assert.deepEqual(by(ids.arrows).filter, ["all", ["!", ["has", "point_count"]], ["==", ["get", "dir"], 1]]);
  // icon rotates by the feature's own published heading, aligned to the map
  assert.deepEqual((by(ids.icons).layout as any)["icon-rotate"], ["get", "rot"]);
  assert.equal((by(ids.icons).layout as any)["icon-rotation-alignment"], "map");
  // labels collide (never clutter)
  assert.equal((by(ids.labels).layout as any)["text-allow-overlap"], false);
});

test("tier boundaries fade on a zoom ramp (GPU per frame, no event handler — Law I)", () => {
  for (const l of cameraLayerSpecs()) {
    const p = l.paint as Record<string, unknown>;
    const op = p["icon-opacity"] ?? p["text-opacity"] ?? p["fill-opacity"];
    assert.ok(Array.isArray(op) && (op as unknown[])[0] === "interpolate", `${l.id} fades by zoom`);
    assert.deepEqual((op as unknown[])[2], ["zoom"]);
  }
});

test("cameras along a road: same source route ref only, ordered along the road", () => {
  const cams = [
    cam({ id: "s", lat: 36, road: { ref: "SR-99", travel_direction: null, locality: null } }),
    cam({ id: "n", lat: 38, road: { ref: "SR-99", travel_direction: null, locality: null } }),
    cam({ id: "m", lat: 37, road: { ref: "SR-99", travel_direction: null, locality: null } }),
    cam({ id: "x", lat: 37.5, road: { ref: "I-5", travel_direction: null, locality: null } }),
  ];
  assert.deepEqual(camerasAlongRoute(cams, "SR-99").map((c) => c.id), ["n", "m", "s"]);
  assert.deepEqual(camerasAlongRoute(cams, null), []);
});

// ── lazy load + stop refresh on close ──
function fakeEnv() {
  const timers = new Map<number, { fn: () => void; at: number }>();
  let id = 0, now = 0;
  return {
    env: { setTimeout: (fn: () => void, ms: number) => { timers.set(++id, { fn, at: now + ms }); return id; }, clearTimeout: (h: unknown) => { timers.delete(h as number); } },
    advance(ms: number) {
      now += ms;
      for (const [k, t] of [...timers]) if (t.at <= now) { timers.delete(k); t.fn(); }
    },
    pending: () => timers.size,
  };
}

test("still refresher: nothing loads until the viewer opens; refreshes at the source period; stops on close", () => {
  const f = fakeEnv();
  let loads = 0;
  const r = new StillRefresher(() => { loads++; }, 300, f.env);
  f.advance(10 * 60_000);
  assert.equal(loads, 0, "never prefetched");
  r.start();
  assert.equal(loads, 1, "loads on open");
  f.advance(299_000); assert.equal(loads, 1);
  f.advance(1_000); assert.equal(loads, 2, "source's own 5-min period");
  r.stop();
  f.advance(60 * 60_000);
  assert.equal(loads, 2, "closed viewer never refreshes again");
  assert.equal(f.pending(), 0, "no timer left behind");
  assert.equal(r.running, false);
});

test("still refresher: off-screen pauses, back on-screen reloads once if due; floor of 30 s", () => {
  const f = fakeEnv();
  let loads = 0;
  const r = new StillRefresher(() => { loads++; }, null, f.env);
  assert.equal(r.periodMs, STILL_MIN_REFRESH_MS);
  r.start();
  r.setVisible(false);
  f.advance(5 * 60_000);
  assert.equal(loads, 1, "off-screen: no image traffic");
  r.setVisible(true);
  assert.equal(loads, 2, "visible again -> one catch-up load");
  r.setVisible(false); r.setVisible(true);
  assert.equal(loads, 2, "no load unless one came due");
  r.stop();
});

test("image age: source Last-Modified first, else proxy fetch time, labelled", () => {
  const h = (o: Record<string, string>) => ({ get: (n: string) => o[n.toLowerCase()] ?? null });
  const now = Date.parse("2026-12-16T08:00:00Z");
  assert.deepEqual(stillAge(h({ "x-image-upstream-modified": "2026-12-16T07:57:00Z", "x-image-fetched-at": "2026-12-16T07:59:00Z" }), now), { ageMs: 180_000, basis: "source", stale: false });
  assert.deepEqual(stillAge(h({ "x-image-fetched-at": "2026-12-16T07:59:00Z", "x-image-stale": "1" }), now), { ageMs: 60_000, basis: "fetched", stale: true });
  assert.equal(stillAge(h({}), now).ageMs, null);
  assert.equal(fmtAge(null), "age not published");
  assert.equal(fmtAge(180_000), "3 min old");
});

// ── viewer stays fully on-screen at 390/412/768/1440 and survives rotation ──
const WIDTHS: Array<[number, number]> = [[390, 844], [412, 915], [768, 1024], [1440, 900]];
const inside = (b: Box, w: number, h: number) =>
  b.left >= VIEWER_MARGIN - 0.5 && b.top >= VIEWER_MARGIN - 0.5 && b.left + b.width <= w - VIEWER_MARGIN + 0.5 && b.top + b.height <= h - VIEWER_MARGIN + 0.5;

test("viewer: dragged anywhere (even far off-page) it lands fully on-screen at every width", () => {
  for (const [w, h] of WIDTHS) {
    const bounds = { left: 0, top: 0, width: w, height: h };
    const size = defaultViewerSize(w, h);
    for (const [l, t] of [[-500, -500], [w + 300, h + 300], [w - 10, 20], [20, h - 5], [w / 2, h / 2]]) {
      const b = fitViewer({ left: l, top: t, ...size }, bounds);
      assert.ok(inside(b, w, h), `${w}x${h} drag to ${l},${t}: ${JSON.stringify(b)}`);
    }
  }
});

test("viewer: resized past the window it is clamped to fit; below the minimum it holds the minimum", () => {
  for (const [w, h] of WIDTHS) {
    const bounds = { left: 0, top: 0, width: w, height: h };
    const big = fitViewer({ left: 100, top: 100, width: 5000, height: 5000 }, bounds);
    assert.ok(inside(big, w, h), `${w}: oversize resize stays on-screen`);
    const small = fitViewer({ left: 100, top: 100, width: 10, height: 10 }, bounds);
    assert.equal(small.width, VIEWER_MIN.width);
    assert.equal(small.height, VIEWER_MIN.height);
  }
});

test("viewer: survives rotation (portrait <-> landscape) fully on-screen", () => {
  for (const [w, h] of WIDTHS) {
    const portrait = { left: 0, top: 0, width: Math.min(w, h), height: Math.max(w, h) };
    const land = { left: 0, top: 0, width: Math.max(w, h), height: Math.min(w, h) };
    let b = fitViewer({ left: portrait.width - 50, top: portrait.height - 50, width: 360, height: 600 }, portrait);
    assert.ok(inside(b, portrait.width, portrait.height));
    b = fitViewer(b, land);
    assert.ok(inside(b, land.width, land.height), `${w} rotated: ${JSON.stringify(b)}`);
    b = fitViewer(b, portrait);
    assert.ok(inside(b, portrait.width, portrait.height));
  }
});

test("viewer: never covers the layers panel when there is room beside it", () => {
  for (const [w, h] of WIDTHS) {
    const bounds = { left: 0, top: 0, width: w, height: h };
    const panel = { left: 8, top: 60, width: Math.min(320, w * 0.5), height: h - 120 };
    const b = fitViewer({ left: 20, top: 80, ...defaultViewerSize(w, h) }, bounds, [panel]);
    assert.ok(inside(b, w, h), `${w}: on-screen`);
    const hit = b.left < panel.left + panel.width && panel.left < b.left + b.width && b.top < panel.top + panel.height && panel.top < b.top + b.height;
    const room = w - (panel.left + panel.width) - 3 * VIEWER_MARGIN >= VIEWER_MIN.width;
    if (w >= 768) assert.ok(room, "tablet/desktop always have room beside the panel");
    // with room it never covers the panel; without (a 390 phone beside a half-width panel)
    // staying on-screen wins and the overlap is the only thing given up
    if (room) assert.ok(!hit, `${w}: clear of the layers panel ${JSON.stringify(b)}`);
  }
});

test("viewer: clear of the layers panel AND the map controls together (768 tablet, 1440)", () => {
  for (const [w, h] of [[768, 968], [1440, 844]] as Array<[number, number]>) {
    const bounds = { left: 0, top: 56, width: w, height: h };
    const panel = { left: w - 320, top: 56, width: 320, height: h };
    const nav = { left: w - 320 - 160, top: 270, width: 120, height: 450 };
    const b = fitViewer({ left: w - 500, top: 560, width: 380, height: 330 }, bounds, [panel, nav]);
    const hit = (a: Box) => b.left < a.left + a.width && a.left < b.left + b.width && b.top < a.top + a.height && a.top < b.top + b.height;
    assert.ok(!hit(panel) && !hit(nav), `${w}: ${JSON.stringify(b)}`);
    assert.ok(b.left >= VIEWER_MARGIN && b.top >= 56 + VIEWER_MARGIN && b.left + b.width <= w - VIEWER_MARGIN && b.top + b.height <= 56 + h - VIEWER_MARGIN);
  }
});

test("viewer: phones open a smaller floating panel, not full-screen", () => {
  const p = defaultViewerSize(390, 844);
  assert.ok(p.width < 390 && p.height < 844 * 0.5);
  const d = defaultViewerSize(1440, 900);
  assert.ok(d.width > p.width);
});

test("viewers: capped, re-open brings to front, stacked", () => {
  let open: string[] = [];
  for (const id of ["a", "b", "c", "d", "e"]) open = openViewerList(open, id);
  assert.equal(open.length, MAX_VIEWERS);
  assert.deepEqual(open, ["b", "c", "d", "e"]);
  assert.deepEqual(openViewerList(open, "c"), ["b", "d", "e", "c"]);
  assert.deepEqual(stackedOrigin(2, { left: 10, top: 10 }), { left: 66, top: 66 });
});

test("pinch resize scales and clamps", () => {
  const bounds = { left: 0, top: 0, width: 390, height: 844 };
  assert.deepEqual(pinchResize({ width: 260, height: 220 }, 100, 50, bounds), { width: VIEWER_MIN.width, height: VIEWER_MIN.height });
  const g = pinchResize({ width: 260, height: 220 }, 100, 1000, bounds);
  assert.ok(g.width <= 390 - 2 * VIEWER_MARGIN);
});

test("all cameras: ON needs every source, flips every source, leaves other layers alone", () => {
  const ids = ["cameras_caltrans", "cameras_wsdot", "cameras_ncdot"];
  assert.equal(allCamerasOn({}, ids), false);
  assert.equal(allCamerasOn({}, []), false, "no sources: never reads on");
  assert.equal(allCamerasOn({ cameras_caltrans: true }, ids), false);
  const before = { cameras_caltrans: true, vessels: true, roads: false };
  const on = setAllCameras(before, ids, true);
  assert.equal(allCamerasOn(on, ids), true);
  assert.equal(on.vessels, true);
  assert.equal(on.roads, false);
  assert.deepEqual(before, { cameras_caltrans: true, vessels: true, roads: false }, "input not mutated");
});

test("all cameras: OFF clears the whole family, sources no longer listed included", () => {
  const off = setAllCameras({ cameras_caltrans: true, cameras_retired: true, vessels: true }, ["cameras_caltrans"], false);
  assert.deepEqual(off, { cameras_caltrans: false, cameras_retired: false, vessels: true });
});

test("viewers: two at most on a phone, four on a bigger screen", () => {
  assert.equal(viewerCap(412), 2);
  assert.equal(viewerCap(1440), MAX_VIEWERS);
  assert.deepEqual(openViewerList(["a", "b"], "c", viewerCap(412)), ["b", "c"]);
});

test("the cones of a tile are those a list of all cones would give, byte for byte, at its edges, in the far north and across the date line", () => {
  const cams = [] as { lat: number; lon: number; heading_deg: number | null }[];
  for (const [lat, lon] of [[38.5, -121.5], [70.1, 25.7], [-41.2, 174.7], [0, 0]]) for (let i = 0; i < 300; i++) cams.push({ lat: lat + Math.sin(i * 7) * 0.03, lon: lon + Math.cos(i * 5) * 0.03, heading_deg: i % 7 ? (i * 37) % 360 : null });
  for (let i = 0; i < 60; i++) cams.push({ lat: -17 + i * 1e-4, lon: (i % 2 ? 180 : -180) + (i % 2 ? -1 : 1) * i * 2e-5, heading_deg: i * 6 });
  const cones = CameraCones.of(cams), all = new LeanShapes(cams.filter((c) => c.heading_deg != null).map((c) => ({ props: {}, rings: [viewCone(c.lat, c.lon, c.heading_deg!)] })));
  const tileOf = (lat: number, lon: number, z: number) => [Math.min(2 ** z - 1, Math.floor((lon / 360 + 0.5) * 2 ** z)), Math.floor((0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI)) * 2 ** z)];
  let full = 0;
  for (const z of [13, 14, 16, 18]) for (const c of [...cams.filter((_, i) => i % 40 === 1), cams.at(-1)!, cams.at(-2)!]) {
    const [x, y] = tileOf(c.lat, c.lon, z);
    for (const dx of [-1, 0, 1]) for (const dy of [-1, 0, 1]) {
      if (x + dx < 0 || x + dx >= 2 ** z) continue;
      const got = cones.tile(z, x + dx, y + dy);
      assert.equal(Buffer.compare(Buffer.from(got), Buffer.from(all.tile(z, x + dx, y + dy))), 0, `${z}/${x + dx}/${y + dy}`);
      if (got.length) full++;
    }
  }
  assert.ok(full > 200, `${full} tiles with cones`);
});
