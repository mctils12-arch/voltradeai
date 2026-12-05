// Grid demand "as of T" battery (World Replay Part B step 2, layer 4).
// Real griddemand day files in a temp archive in gridDemand.ts's own line
// format: the hour T falls in, never a later one; stale and none; the first
// value received per hour; plain and gz days; bad input; the route.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import express from "express";
import { parseGridAtQuery, buildGridAt, gridAtAnswer, registerReplayGridRoute, indexGridLines, _clearGridCaches, GRID_MAX_STALE_HOURS } from "./replayGrid";

const H = 3600;
const NOW_MS = Date.UTC(2026, 11, 5, 18, 0);
const D = Date.UTC(2026, 11, 4) / 1000; // a full past day
const label = (s: number) => new Date(s * 1000).toISOString().slice(0, 13);
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "replaygrid-"));
type Row = { period: string; respondent: string; type?: "D" | "DF"; mwh: number | null; rt: string };
function writeDay(base: string, daySec: number, rows: Row[], gz = false) {
  const dir = path.join(base, "griddemand");
  fs.mkdirSync(dir, { recursive: true });
  const body = rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
  const name = `${label(daySec).slice(0, 10)}.jsonl`;
  if (gz) fs.writeFileSync(path.join(dir, `${name}.gz`), zlib.gzipSync(body));
  else fs.writeFileSync(path.join(dir, name), body);
}
const row = (h: number, respondent: string, type: "D" | "DF", mwh: number | null): Row => ({ period: label(h), respondent, type, mwh, rt: "2026-12-04" });
const deps = (base: string) => ({ baseDir: base, nowMs: NOW_MS, respondents: ["ERCO", "CISO", "PJM"] as const });

test("parse: unix or ISO at, bucketed to the hour; before 2019, in the future or garbage is a 400", () => {
  const ok = parseGridAtQuery({ at: String(D + 14 * H + 1799) }, NOW_MS);
  assert.ok(ok.ok && ok.atSec === D + 14 * H);
  const iso = parseGridAtQuery({ at: "2026-12-04T14:59:59Z" }, NOW_MS);
  assert.ok(iso.ok && iso.atSec === D + 14 * H);
  for (const b of [{}, { at: "" }, { at: "x" }, { at: "2018-12-31T23:00:00Z" }, { at: String(NOW_MS / 1000 + 3600) }]) {
    assert.equal(parseGridAtQuery(b, NOW_MS).ok, false, JSON.stringify(b));
  }
});

test("the line index keeps the FIRST demand value per hour (the archive's own rule); legacy lines are demand; forecasts are not read", () => {
  const text = [
    JSON.stringify({ period: "2026-12-04T14", respondent: "ERCO", type: "D", mwh: 50000, rt: "x" }),
    JSON.stringify({ period: "2026-12-04T14", respondent: "ERCO", type: "D", mwh: 99999, rt: "x" }),
    JSON.stringify({ period: "2026-12-04T15", respondent: "ERCO", mwh: 51000, rt: "x" }),
    JSON.stringify({ period: "2026-12-04T16", respondent: "ERCO", type: "DF", mwh: 2000, rt: "x" }),
    JSON.stringify({ period: "bad", respondent: "ERCO", type: "D", mwh: 1 }),
    "not json",
  ].join("\n");
  const { index, lines } = indexGridLines(text);
  assert.equal(lines, 3);
  assert.equal(index.get("ERCO")!.get("2026-12-04T14"), 50000);
  assert.equal(index.get("ERCO")!.get("2026-12-04T15"), 51000);
  assert.equal(index.get("ERCO")!.has("2026-12-04T16"), false, "a day-ahead forecast row is not demand");
});

test("as of T: the hour T falls in and its change from 24 h earlier; a later hour is never used; no forecast or strain", async () => {
  _clearGridCaches();
  const base = tmpBase();
  writeDay(base, D - 86400, [row(D - 10 * H, "ERCO", "D", 50000), row(D - 13 * H, "PJM", "D", 100000)]);
  writeDay(base, D, [
    row(D + 14 * H, "ERCO", "D", 55000), row(D + 14 * H, "ERCO", "DF", 2000),
    row(D + 15 * H, "ERCO", "D", 99000), // after T: must not appear
    row(D + 14 * H, "CISO", "D", 30000),
    row(D + 11 * H, "PJM", "D", 90000),
  ]);
  const a = await buildGridAt(D + 14 * H + 1200, deps(base));
  assert.equal(a.predictive, false);
  assert.equal(a.hour, "2026-12-04T14");
  const erco = a.regions.find((r) => r.respondent === "ERCO")!;
  assert.deepEqual([erco.status, erco.hour, erco.demand_mwh, erco.demand_24h_earlier_mwh, erco.change_24h_pct, erco.age_sec], ["ok", "2026-12-04T14", 55000, 50000, 10, 1200]);
  assert.equal(erco.label, "Texas (ERCOT)");
  assert.equal("strain_pct" in erco || "forecast_mwh" in erco, false, "the first-received forecast is not served");
  const ciso = a.regions.find((r) => r.respondent === "CISO")!;
  assert.equal(ciso.change_24h_pct, null, "no reading 24 h earlier, no change");
  const pjm = a.regions.find((r) => r.respondent === "PJM")!;
  assert.deepEqual([pjm.status, pjm.hour, pjm.change_24h_pct, pjm.age_sec], ["stale", "2026-12-04T11", -10, 3 * H + 1200]);
  assert.equal(a.status, "partial");
  assert.match(a.note, /1 region show an earlier hour/);
  assert.match(a.basis, /Descriptive only/);
  assert.match(a.basis, /forecast is not shown/);
});

test("past the stale window a region has nothing; a time with no file anywhere is not recorded", async () => {
  _clearGridCaches();
  const base = tmpBase();
  writeDay(base, D, [row(D + 2 * H, "ERCO", "D", 40000)]);
  const a = await buildGridAt(D + (2 + GRID_MAX_STALE_HOURS + 1) * H, deps(base));
  assert.equal(a.regions.find((r) => r.respondent === "ERCO")!.status, "none");
  assert.equal(a.status, "not_recorded");
  const none = await buildGridAt(D - 40 * 86400, deps(base));
  assert.equal(none.status, "not_recorded");
  assert.match(none.note, /no file/);
});

test("the stale window and the 24 h comparison reach into earlier day files, gz included", async () => {
  _clearGridCaches();
  const base = tmpBase();
  writeDay(base, D - 2 * 86400, [row(D - 26 * H, "ERCO", "D", 40000)], true);
  writeDay(base, D - 86400, [row(D - 2 * H, "ERCO", "D", 42000)], true);
  writeDay(base, D, []);
  const a = await buildGridAt(D + H, deps(base));
  const erco = a.regions.find((r) => r.respondent === "ERCO")!;
  assert.deepEqual([erco.status, erco.hour, erco.change_24h_pct], ["stale", "2026-12-03T22", 5]);
});

test("route: 200 with regions, 400 with a message, wired once in routes.ts; no trading imports", async () => {
  _clearGridCaches();
  const base = tmpBase();
  writeDay(base, D, [row(D + 14 * H, "ERCO", "D", 55000)]);
  const app = express();
  registerReplayGridRoute(app, { baseDir: base, respondents: ["ERCO"] });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const ok = await fetch(`http://127.0.0.1:${port}/api/data/replay/grid?at=${D + 14 * H + 60}`);
    assert.equal(ok.status, 200);
    const body = await ok.json() as { layer: string; regions: Array<{ status: string; age_sec: number }> };
    assert.equal(body.layer, "grid");
    assert.equal(body.regions[0].status, "ok");
    assert.equal(body.regions[0].age_sec, 60, "ages are from the playhead itself, not its hour bucket");
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/data/replay/grid`)).status, 400);
  } finally {
    srv.close();
  }
  assert.equal((await gridAtAnswer({ at: "nope" })).status, 400);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("registerReplayGridRoute(app)").length - 1, 1);
  const src = fs.readFileSync(new URL("./replayGrid.ts", import.meta.url), "utf8");
  assert.deepEqual(Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]).sort(), ["datacoreArchive", "gridDemand", "gridStress"]);
});
