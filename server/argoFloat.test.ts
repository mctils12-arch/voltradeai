import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import { ARGOVIS, ArgoFloats, argovisProfilesUrl, argovisTable, argovisTrackUrl, MAX_LEVELS, parseProfiles, parseTrack, profilesUrl, registerArgoRoutes, trackUrl } from "./argoFloat";

// rows as Ifremer ERDDAP answered for float 4904000 on 2026-12-25 (levels cut)
const TRACK = { table: { columnNames: ["cycle_number", "direction", "time", "latitude", "longitude"], rows: [
  [1, "D", "2026-11-04T20:17:00Z", 39.76067, -33.4194], [1, "A", "2026-11-05T04:10:00Z", 39.7601, -33.4301], [6, "A", "2026-12-24T21:48:40Z", 38.383575, -33.32274], [7, "A", "bad", 1, 1]] } };
const LV = (c: number, p: number, t: number | null, s: number | null, q = "1") => [c, "A", "2026-12-24T21:48:40Z", 38.38, -33.32, p, t, s, q];
const PROF = { table: { columnNames: ["cycle_number", "direction", "time", "latitude", "longitude", "pres", "temp", "psal", "psal_qc"], rows: [LV(6, 2035.2, 3.6, 34.9), LV(6, 0.4, 17.5, 36.1), LV(6, 50, 17.4, 12.0, "4"), LV(6, -3, 1, 1)] } };
test("argo: one fix a cycle, the ascent where both were sent; bad rows dropped", () => {
  assert.deepEqual(parseTrack(TRACK).map((f) => [f.c, f.lat]), [[1, 39.7601], [6, 38.383575]]);
  assert.deepEqual(parseTrack(null), []);
});

test("argo: levels shallow to deep; a salinity flagged bad is dropped, its temperature kept", () => {
  const [p] = parseProfiles(PROF);
  assert.deepEqual([p.p, p.temp, p.sal], [[0.4, 50, 2035.2], [17.5, 17.4, 3.6], [36.1, null, 34.9]]);
});

test("argo: a long profile is thinned evenly with its top and bottom kept", () => {
  const rows = Array.from({ length: 1000 }, (_, i) => LV(3, i + 1, 10, 35));
  const [p] = parseProfiles({ table: { columnNames: PROF.table.columnNames, rows } });
  assert.deepEqual([p.p.length, p.p[0], p.p[p.p.length - 1]], [MAX_LEVELS, 1, 1000]);
});

// Argovis as it answered for float 7901100 on 2026-12-25 (cut)
const MIN = [["7901100_001", -118.951, 28.491, "2024-05-26T02:27:47.000Z", ["argo_core"], ["m"]], ["7901100_093", -124.539, 31.38, "2026-12-23T15:56:40.001Z", ["argo_core"], ["m"]]];
const FULL = [{ _id: "7901100_093", geolocation: { coordinates: [-124.539, 31.38] }, timestamp: "2026-12-23T15:56:40.001Z",
  data: [[17.047, 17.05, 9, 2.18], [33.375, 12, 34, 34.614], [1, 1, 4, 1], [1, 4, 1, 1], [1, 1, 1, 1], [4.7, 6.3, 8.2, 1997.3]],
  data_info: [["temperature", "salinity", "temperature_argoqc", "salinity_argoqc", "pressure_argoqc", "pressure"], [], []] }];
const UNLOADED = 'Error {\n    code=404;\n    message="Not Found: Currently unknown datasetID=ArgoFloats";\n}';
const sources = (log: string[], up: { argovis: boolean; erddap: boolean }) => (async (u: string) => {
  log.push(String(u));
  if (String(u).startsWith(ARGOVIS)) return up.argovis ? new Response(JSON.stringify(String(u).includes("data=") ? FULL : MIN)) : new Response("", { status: 429 });
  return up.erddap ? new Response(JSON.stringify(String(u).includes("pres") ? PROF : TRACK)) : new Response(UNLOADED, { status: 404 });
}) as unknown as typeof fetch;

test("argo: Argovis rows read like ERDDAP's; levels and salinities flagged bad are dropped", () => {
  assert.deepEqual(parseTrack(argovisTable(MIN)).map((f) => [f.c, f.lat, f.lon]), [[1, 28.491, -118.951], [93, 31.38, -124.539]]);
  const [p] = parseProfiles(argovisTable(FULL));
  assert.deepEqual([p.c, p.p, p.temp, p.sal], [93, [4.7, 6.3, 1997.3], [17.047, 17.05, 2.18], [33.375, null, 34.614]]);
  assert.deepEqual(argovisTable(null).table!.rows, []);
});

test("argo: Argovis first, two requests, shared by simultaneous askers, held 6 h; last good served when both fail", async () => {
  const log: string[] = [], up = { argovis: true, erddap: true }; let now = 0;
  const a = new ArgoFloats(sources(log, up), () => now);
  const [v] = await Promise.all([a.get("7901100"), a.get("7901100")]);
  assert.equal(v!.via, "Argovis");
  assert.deepEqual(log, [argovisTrackUrl("7901100"), argovisProfilesUrl("7901100", "2024-05-26T02:27:47.000Z")]);
  now = 5 * 3600_000; await a.get("7901100");
  assert.equal(log.length, 2);
  now = 7 * 3600_000; up.argovis = false; up.erddap = false;
  assert.equal((await a.get("7901100"))!.track.length, 2);
});

test("argo: Ifremer answers when Argovis does not; a dataset Ifremer has unloaded is an outage, not an empty float", async () => {
  const log: string[] = [], up = { argovis: false, erddap: true };
  assert.equal((await new ArgoFloats(sources(log, up)).get("4904000"))!.via, "Ifremer ERDDAP");
  assert.deepEqual(log.slice(1), [trackUrl("4904000"), profilesUrl("4904000", 1)]);
  up.erddap = false;
  await assert.rejects(new ArgoFloats(sources(log, up)).get("4904000"), /unloaded/);
});

test("argo route: only a float number reaches the source; unknown float 404, source down 503", async () => {
  const log: string[] = []; let status = 404;
  const app = express();
  registerArgoRoutes(app, new ArgoFloats((async (u: string) => { log.push(u); return new Response("", { status }); }) as unknown as typeof fetch));
  const srv = app.listen(0); const base = `http://127.0.0.1:${(srv.address() as { port: number }).port}/api/data/argo/`;
  try {
    assert.equal((await fetch(base + encodeURIComponent('1"&x'))).status, 400);
    assert.equal(log.length, 0);
    assert.equal((await fetch(base + "9999999")).status, 404);
    status = 502;
    assert.equal((await fetch(base + "4904000")).status, 503);
  } finally { srv.close(); }
});
