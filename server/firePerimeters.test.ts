import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import {
  parseWfigsFeature, pointInPerimeter, labelPoint, tieFirms, buildPerimetersResponse, fetchPerimeters,
  refreshPerimeters, ensurePerimeters, loadSnapshot, wfigsQueryUrl, _resetPerimetersForTests,
  type PerimeterGeometry,
} from "./firePerimeters";

const square = (x: number, y: number, d: number) => [[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]];

function feat(over: Record<string, unknown> = {}, geometry: unknown = { type: "Polygon", coordinates: [square(-105, 38, 0.1)] }) {
  return {
    type: "Feature", geometry,
    properties: {
      OBJECTID: 7, GlobalID: "{ABC}", poly_IncidentName: "Aspen Acres", poly_GISAcres: 102003.4, attr_IncidentSize: 102007,
      attr_PercentContained: 96, attr_FireDiscoveryDateTime: Date.UTC(2026, 5, 29), poly_PolygonDateTime: Date.UTC(2026, 7, 2),
      poly_DateCurrent: Date.UTC(2026, 7, 10), attr_POOProtectingAgency: "C&L", attr_POOState: "US-CO",
      attr_IncidentTypeCategory: "WF", poly_MapMethod: "Mixed Methods", ...over,
    },
  };
}

test("parseWfigsFeature keeps the published attributes and converts epoch-ms dates to ISO", () => {
  const p = parseWfigsFeature(feat())!;
  assert.equal(p.name, "Aspen Acres");
  assert.equal(p.type, "WF");
  assert.equal(p.gis_acres, 102003.4);
  assert.equal(p.reported_acres, 102007);
  assert.equal(p.pct_contained, 96);
  assert.equal(p.discovered, "2026-06-29T00:00:00.000Z");
  assert.equal(p.perimeter_at, "2026-08-02T00:00:00.000Z");
  assert.equal(p.agency, "C&L");
  assert.deepEqual(p.bbox.map((v) => +v.toFixed(3)), [-105, 38, -104.9, 38.1]);
  assert.equal(p.firms_inside, null);
});

test("unpublished containment stays null (never a zero), missing name says so, bad geometry is dropped", () => {
  const p = parseWfigsFeature(feat({ attr_PercentContained: null, poly_IncidentName: "", attr_IncidentName: null, poly_PolygonDateTime: null }))!;
  assert.equal(p.pct_contained, null);
  assert.equal(p.perimeter_at, null);
  assert.equal(p.name, "Unnamed incident");
  assert.equal(parseWfigsFeature(feat({}, null)), null);
  assert.equal(parseWfigsFeature(feat({}, { type: "Point", coordinates: [1, 2] })), null);
  assert.equal(parseWfigsFeature(feat({}, { type: "Polygon", coordinates: [[[0, 0], [1, NaN], [1, 1], [0, 0]]] })), null);
});

test("point-in-perimeter honours holes and multipolygons; the label point lies inside a concave ring", () => {
  const holed: PerimeterGeometry = { type: "Polygon", coordinates: [square(0, 0, 10), square(4, 4, 2)] };
  assert.equal(pointInPerimeter(1, 1, holed), true);
  assert.equal(pointInPerimeter(5, 5, holed), false);
  const multi: PerimeterGeometry = { type: "MultiPolygon", coordinates: [[square(0, 0, 1)], [square(5, 5, 1)]] };
  assert.equal(pointInPerimeter(5.5, 5.5, multi), true);
  assert.equal(pointInPerimeter(3, 3, multi), false);
  // a "C" shape whose centroid falls in the notch
  const c: PerimeterGeometry = { type: "Polygon", coordinates: [[[0, 0], [10, 0], [10, 2], [2, 2], [2, 8], [10, 8], [10, 10], [0, 10], [0, 0]]] };
  const [lx, ly] = labelPoint(c);
  assert.equal(pointInPerimeter(lx, ly, c), true);
});

test("tieFirms counts only detections inside the polygon; null when FIRMS is off", () => {
  const p = parseWfigsFeature(feat())!;
  const det = (lon: number, lat: number) => ({ id: "x", lat, lon, brightness: null, confidence: "nominal" as const, frp: null, acq_date: "2026-12-16", acq_time: "0100", satellite: "N20", daynight: null });
  const [t] = tieFirms([p], [det(-104.95, 38.05), det(-104.95, 38.2), det(-100, 30)]);
  assert.equal(t.firms_inside, 1);
  assert.equal(tieFirms([p], null)[0].firms_inside, null);
});

test("serve: viewport filter, largest-first cap stated honestly, FIRMS tie, data age", () => {
  const big = parseWfigsFeature(feat({ GlobalID: "big", poly_GISAcres: 5000 }))!;
  const small = parseWfigsFeature(feat({ GlobalID: "small", poly_GISAcres: 5 }, { type: "Polygon", coordinates: [square(-104.5, 38, 0.01)] }))!;
  const far = parseWfigsFeature(feat({ GlobalID: "far", poly_GISAcres: 50 }, { type: "Polygon", coordinates: [square(-80, 30, 0.01)] }))!;
  const c = { at: 1_000_000, perimeters: [small, far, big], dropped: 1 };
  const r = buildPerimetersResponse(c, "-106,37,-104,39", 1_060_000, null, 1);
  assert.equal(r.count_in_view, 2);
  assert.equal(r.count, 1);
  assert.equal(r.capped, true);
  assert.equal(r.count_before_cap, 2);
  const props0 = (x: Record<string, unknown>) => (x.features as Array<{ properties: { id: string; firms_inside: number | null } }>)[0].properties;
  assert.equal(props0(r).id, "big");
  assert.equal(props0(r).firms_inside, null);
  assert.equal(r.firms_tie, null);
  assert.equal(r.age_s, 60);
  assert.equal(r.total, 3);
  assert.equal(r.dropped_unreadable, 1);
  const all = buildPerimetersResponse(c, undefined, 1_000_000, []);
  assert.equal(all.count, 3);
  assert.equal(all.capped, undefined);
  assert.equal(props0(all).firms_inside, 0);
  // vertex cap bites too
  const v = buildPerimetersResponse(c, undefined, 1_000_000, null, 100, 6);
  assert.equal(v.count, 1);
  assert.equal(v.capped, true);
});

test("fetch pages until the server stops reporting exceededTransferLimit; query is keyless and absolute-dated", async () => {
  const urls: string[] = [];
  const pages = [
    { type: "FeatureCollection", features: [feat({ GlobalID: "a" }), feat({ GlobalID: "b" }, null)], exceededTransferLimit: true },
    { type: "FeatureCollection", features: [feat({ GlobalID: "c" })] },
  ];
  const fetchImpl = async (u: string) => { urls.push(u); const d = pages.shift(); return { ok: true, status: 200, text: async () => JSON.stringify(d) }; };
  const r = await fetchPerimeters(fetchImpl);
  assert.deepEqual(r.perimeters.map((p) => p.id), ["a", "c"]);
  assert.equal(r.dropped, 1);
  assert.equal(urls.length, 2);
  assert.match(urls[1], /resultOffset=1000/);
  assert.doesNotMatch(wfigsQueryUrl(0), /CURRENT_TIMESTAMP|token=/i);
});

test("one upstream call per server: concurrent requests share a fetch; failure keeps the last good set and persists nothing new", async () => {
  _resetPerimetersForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "perim-"));
  let calls = 0;
  const ok = async () => { calls++; return { ok: true, status: 200, text: async () => JSON.stringify({ features: [feat()] }) }; };
  const [a, b] = await Promise.all([ensurePerimeters(ok, 0, dir), ensurePerimeters(ok, 0, dir)]);
  assert.equal(calls, 1);
  assert.equal(a?.perimeters.length, 1);
  assert.equal(b?.perimeters.length, 1);
  await ensurePerimeters(ok, 60_000, dir);
  assert.equal(calls, 1, "inside the TTL no second upstream call");
  assert.equal(loadSnapshot(dir)?.perimeters.length, 1, "last good set persisted for a cold boot");
  const fail = async () => ({ ok: false, status: 503, text: async () => "" });
  await refreshPerimeters(fail, 20 * 60_000, dir);
  const r = buildPerimetersResponse(await ensurePerimeters(fail, 20 * 60_000, dir), undefined, 20 * 60_000, null);
  assert.equal(r.count, 1);
  assert.equal(r.stale, true);
  assert.match(String(r.error), /503/);
  _resetPerimetersForTests();
  fs.rmSync(dir, { recursive: true, force: true });
});
