import { test } from "node:test";
import assert from "node:assert/strict";
import { latestReading, niceAxis, profileChart, profileColor, PROFILE_RAMP, trackBounds, trackGeoJson, trackKm, unwrap, type ArgoFix } from "./argoFloat";
import { sensorDetail } from "./oceanSensors";
const fix = (c: number, lat: number, lon: number): ArgoFix => ({ c, t: "2026-12-01T00:00:00Z", lat, lon });

test("argo track: crossing the date line stays one short line", () => {
  const t = [fix(1, 10, 179.5), fix(2, 10, -179.5), fix(3, 10, -178.5)];
  assert.deepEqual(unwrap(t).map((q) => q[0]), [179.5, 180.5, 181.5]);
  assert.deepEqual(trackBounds(t), [179.5, 10, 181.5, 10]);
  assert.ok(trackKm(t) > 200 && trackKm(t) < 230);
  assert.equal(trackGeoJson(t).features.length, 4);
  assert.equal(trackGeoJson([t[0]]).features.length, 1, "one fix draws no line");
  assert.equal(trackBounds([t[0]]), null);
});

test("argo chart: value across, depth down, units follow the setting, a missing level leaves the line joined to the next real one", () => {
  const p = [{ ...fix(6, 1, 1), p: [0, 1000, 2000], temp: [20, null, 5], sal: [null, null, null] }];
  const m = profileChart(p, "temp", 100, 200, "metric")!;
  assert.deepEqual([m.x.min, m.x.max, m.y.max], [5, 20, 2000]);
  assert.equal(m.lines[0].d, "M100.0 0.0L0.0 200.0");
  assert.equal(m.lines[0].color, PROFILE_RAMP[PROFILE_RAMP.length - 1]);
  assert.ok(profileChart(p, "temp", 100, 200, "imperial")!.x.max >= 68);
  assert.equal(profileChart(p, "sal", 100, 200, "metric"), null);
  assert.equal(profileColor(0, 6), PROFILE_RAMP[0]);
  assert.deepEqual(niceAxis(3, 3).ticks.length > 1, true);
});

test("only a float's card asks for a track", () => {
  const doc = { rows: [{ k: "float", id: "4904000", lat: 1, lon: 1, src: "argo" }, { k: "pressure", id: "46407", lat: 1, lon: 1, src: "ndbc-dart" }] } as any;
  assert.equal(sensorDetail(0, doc)!.argoId, "4904000");
  assert.equal(sensorDetail(1, doc)!.argoId, undefined);
});

test("latest reading: the newest dive with data, near the surface and at depth; a depth it missed is left out", () => {
  const p = (c: number, d: number[], temp: (number | null)[], sal: (number | null)[]) => ({ c, t: `2026-12-${10 + c}T00:00:00Z`, lat: 0, lon: 0, p: d, temp, sal });
  const r = latestReading([p(1, [1, 100], [20, 15], [35, 35]), p(2, [1, 5, 98, 500, 1003, 1990], [21, 21.1, 16, 8, 4, 2.4], [null, 35.2, 35.4, 34.8, 34.5, null]), p(3, [2], [null], [null])])!;
  assert.equal(r.c, 2);
  assert.deepEqual(r.rows.map((q) => [q.depthDbar, q.sal]), [[5, 35.2], [98, 35.4], [1003, 34.5], [1990, null]]);
  assert.equal(latestReading([]), null);
});
