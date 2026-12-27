import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import {
  parseGlmKey, hourPrefix, parseListing, selectNew, mergeFlashes, pollOnce, buildLightningResponse, nominalCloudKm,
  _resetGlmForTests, _glmStateForTests, GLM_SATS, BACKFILL_MS, type FlashRow, type DecodeFn,
} from "./glmLightning";

const KEY = "GLM-L2-LCFA/2026/350/08/OR_GLM-L2-LCFA_G19_s20263500800000_e20263500800200_c20263500800220.nc";

test("key parsing: start/end/creation times from the file name (day-of-year, tenths of a second)", () => {
  const k = parseGlmKey(KEY)!;
  assert.equal(k.sat, 19);
  assert.equal(new Date(k.startMs).toISOString(), "2026-12-16T08:00:00.000Z");
  assert.equal(new Date(k.endMs).toISOString(), "2026-12-16T08:00:20.000Z");
  assert.equal(new Date(k.createdMs).toISOString(), "2026-12-16T08:00:22.000Z");
  assert.equal(parseGlmKey("GLM-L2-LCFA/2026/350/08/README.txt"), null);
});

test("hour prefix uses the UTC day of year", () => {
  assert.equal(hourPrefix(Date.parse("2026-12-16T08:59:59Z")), "GLM-L2-LCFA/2026/350/08/");
  assert.equal(hourPrefix(Date.parse("2026-01-01T00:00:00Z")), "GLM-L2-LCFA/2026/001/00/");
});

test("listing → only unread files inside the window, oldest first, bounded", () => {
  const xml = `<ListBucketResult><Contents><Key>${KEY}</Key></Contents><Contents><Key>${KEY.replace("s20263500800000_e20263500800200_c20263500800220", "s20263500800200_e20263500800400_c20263500800421")}</Key></Contents></ListBucketResult>`;
  const keys = parseListing(xml);
  assert.equal(keys.length, 2);
  const since = Date.parse("2026-12-16T08:00:10Z");
  assert.deepEqual(selectNew(keys, new Set(), since).map((k) => new Date(k.startMs).toISOString()), ["2026-12-16T08:00:20.000Z"]);
  assert.equal(selectNew(keys, new Set([keys[1]]), 0).length, 1);
  assert.equal(selectNew(keys, new Set(), 0, 1).length, 1);
});

test("rolling window drops old flashes and caps the store oldest-first, counting the cut", () => {
  const now = 1_000_000;
  const row = (t: number): FlashRow => [t, 10, -80, 1, 1, 0, 19];
  const m = mergeFlashes([row(now - 2000), row(now - 50)], [row(now - 10), row(now - 30)], now, 1000, 2);
  assert.deepEqual(m.rows.map((r) => r[0]), [now - 30, now - 10]);
  assert.equal(m.dropped, 1);
});

test("nominal cloud height is the GLM lightning ellipsoid: 14 km at the equator, 6 km at the poles", () => {
  assert.equal(nominalCloudKm(0), 14);
  assert.equal(Math.round(nominalCloudKm(90) * 1000) / 1000, 6);
  assert.equal(Math.round(nominalCloudKm(45)), 10);
});

function fakeFetch(listings: Record<string, string[]>) {
  const calls: string[] = [];
  const fn = async (url: string) => {
    calls.push(url);
    if (url.includes("list-type=2")) {
      const bucket = /https:\/\/([^.]+)\./.exec(url)![1];
      const keys = listings[bucket] || [];
      return { ok: true, status: 200, text: async () => keys.map((k) => `<Key>${k}</Key>`).join(""), arrayBuffer: async () => new ArrayBuffer(0) };
    }
    return { ok: true, status: 200, text: async () => "", arrayBuffer: async () => new TextEncoder().encode("nc").buffer as ArrayBuffer };
  };
  return { fn, calls };
}

test("poll: lists both satellites, downloads unread files once, decodes in one call, serves with latency + coverage", async () => {
  _resetGlmForTests();
  const now = Date.parse("2026-12-16T08:01:00Z");
  const k19 = KEY;
  const k18 = KEY.replace(/G19/g, "G18").replace("c20263500800220", "c20263500800223");
  const { fn, calls } = fakeFetch({ "noaa-goes19": [k19.split("/").slice(0, 4).join("/") + "/" + path.basename(k19)], "noaa-goes18": [k18] });
  let decodeCalls = 0;
  const decode: DecodeFn = async (files) => {
    decodeCalls++;
    return {
      files: files.map((f) => ({ file: path.basename(f), sub_lon: /G19/.test(f) ? -75.2 : -137.0, fov: [-139.4, -57.6, -11, 57.6], flashes: 1, error: null })),
      flashes: files.map((f, i) => [now - 40_000 + i, 30, -90, 120.5, 200, 0, /G19/.test(f) ? 19 : 18] as FlashRow),
    };
  };
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "glmt-"));
  await pollOnce(fn, decode, now, tmp);
  assert.equal(decodeCalls, 1);
  assert.equal(calls.filter((u) => !u.includes("list-type")).length, 2, "one download per new file");
  const s = _glmStateForTests();
  assert.equal(s.flashes.length, 2);
  await pollOnce(fn, decode, now + 60_000, tmp);
  assert.equal(decodeCalls, 1, "already-read files are not fetched or decoded again");
  const r = buildLightningResponse(s, "-100,20,-80,40", now + 60_000, 1);
  assert.equal(r.count, 1);
  assert.equal(r.capped, true);
  assert.equal(r.count_before_cap, 2);
  assert.equal(r.flashes[0][0], now - 40_000 + 1, "the newest flash survives the cap");
  const east = r.sats.find((x) => x.code === 19)!;
  assert.equal(east.slot, "GOES-East");
  assert.equal(east.file_latency_s, 2);
  assert.equal(east.sub_lon, -75.2);
  assert.deepEqual(east.fov, [-139.4, -57.6, -11, 57.6]);
  assert.equal(r.nominal_altitude.equator, 14);
  assert.deepEqual(GLM_SATS.map((x) => x.bucket), ["noaa-goes19", "noaa-goes18"]);
  assert.deepEqual(fs.readdirSync(tmp), [], "downloaded files are deleted after decoding");
  fs.rmSync(tmp, { recursive: true, force: true });
  _resetGlmForTests();
});

test("decoder failure is reported loudly, never served as an empty sky without a reason", async () => {
  _resetGlmForTests();
  const now = Date.parse("2026-12-16T08:01:00Z");
  const { fn } = fakeFetch({ "noaa-goes19": [KEY] });
  const decode: DecodeFn = async () => { throw new Error("glm decoder: ModuleNotFoundError: No module named 'h5py'"); };
  await pollOnce(fn, decode, now);
  const r = buildLightningResponse(_glmStateForTests(), undefined, now);
  assert.match(String(r.decoder_error), /h5py/);
  assert.equal(r.count, 0);
  assert.equal(r.warming_up, false);
  const { fn: fn2, calls: calls2 } = fakeFetch({ "noaa-goes19": [KEY] });
  await pollOnce(fn2, decode, now + 60_000);
  assert.equal(calls2.filter((u) => !u.includes("list-type")).length, 0, "a broken decoder does not re-download the same files every minute");
  _resetGlmForTests();
});

test("cold start reads only the backfill span, not the whole window", async () => {
  _resetGlmForTests();
  const now = Date.parse("2026-12-16T08:10:00Z");
  const old = KEY; // starts 08:00:00, 10 min before now: inside WINDOW, outside BACKFILL
  const recent = KEY.replace("s20263500800000_e20263500800200_c20263500800220", "s20263500809000_e20263500809200_c20263500809220");
  const { fn, calls } = fakeFetch({ "noaa-goes19": [old, recent] });
  const decode: DecodeFn = async (files) => ({ files: files.map((f) => ({ file: path.basename(f), sub_lon: null, fov: null, flashes: 0, error: null })), flashes: [] });
  await pollOnce(fn, decode, now);
  assert.ok(BACKFILL_MS < 10 * 60_000);
  assert.deepEqual(calls.filter((u) => !u.includes("list-type")).map((u) => /_s(\d+)_/.exec(u)![1]), ["20263500809000"]);
  _resetGlmForTests();
});
