import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import sharp from "sharp";
import { cfsFile, gribRange, mergeSalinity, OceanSalinity, parseSmapColors, registerSalinityRoutes, satWeight, SMAP_NEWEST_URL, smapValues } from "./oceanSalinity";
import { packSalinity, SAL_NX, SAL_NY, SAT_NX, SAT_NY, unpackSalinity } from "../shared/salinityField";

// GIBS's table in miniature: 102 closed classes of 0.04, one open class, one transparent entry
const COLORS = `<ColorMap><ColorMapEntry rgb="0,0,0" transparent="true" value="[0,1)"/><ColorMapEntry rgb="1,1,1" value="[0.0,30.0)"/>${Array.from({ length: 102 }, (_, i) => `<ColorMapEntry rgb="${i},200,9" transparent="false" value="[${(33 + i * 0.04).toFixed(2)},${(33.04 + i * 0.04).toFixed(2)})"/>`).join("")}</ColorMap>`;
const grid = (f: (lat: number, lon: number) => number) => ({ ni: 360, nj: 181, lat0: 90, lon0: 0, dLat: 1, dLon: 1, values: Float32Array.from({ length: 360 * 181 }, (_, i) => f(90 - Math.floor(i / 360), i % 360)) });
const cell = (lat: number, lon: number) => Math.floor((90 - lat) * 4) * SAL_NX + Math.floor((lon + 180) * 4);

test("salinity: GIBS's colours read back to salinity; open classes carry no number; an unknown colour is refused", () => {
  const c = parseSmapColors(COLORS), px = (r: number, g: number, b: number, a = 255) => [r, g, b, a];
  const v = smapValues(Uint8Array.from([...px(0, 200, 9), ...px(50, 200, 9), ...px(1, 1, 1), ...px(9, 9, 9, 0)]), c);
  assert.deepEqual([v[0].toFixed(2), v[1].toFixed(2), Number.isNaN(v[2]), Number.isNaN(v[3])], ["33.02", "35.02", true, true]);
  assert.throws(() => smapValues(Uint8Array.from([...px(7, 7, 7), ...px(0, 200, 9)]), c), /not understood/);
  assert.throws(() => parseSmapColors("<html/>"), /not understood/);
});

test("salinity: the satellite counts where it reads well and agrees, the model elsewhere, the Black Sea stays blank", async () => {
  assert.deepEqual([satWeight(10, 0.3), satWeight(-37.5, 0), satWeight(50, 0), satWeight(10, 1.5), satWeight(10, 3)], [1, 0.5, 0, 0.5, 0]);
  const f = await mergeSalinity(new Float32Array(SAL_NX * SAL_NY).fill(35.5), grid((lat, lon) => (lat === 0 && lon < 5 ? NaN : lon > 200 && lat < 0 ? 31 : 35)));
  assert.ok(Math.abs(f.values[cell(10, -140)] - 35.5) < 1e-5, "satellite in agreeing warm water");
  assert.ok(Math.abs(f.values[cell(70, -20)] - 35) < 1e-5, "model near the pole");
  assert.ok(Math.abs(f.values[cell(-10, -100)] - 31) < 1e-5, "model where the satellite is 4.5 off");
  assert.ok(Number.isNaN(f.values[cell(43, 34)]), "Black Sea");
  assert.ok(!Number.isNaN(f.values[cell(0.1, 2)]), "a narrow gap at the coast is filled from the sea beside it");
  assert.equal(f.satPct[Math.floor((90 - 10) ) * SAT_NX + 40], 100);
});

test("salinity: the field survives its file to 0.01 and keeps its blanks", () => {
  const values = Float32Array.from({ length: SAL_NX * SAL_NY }, (_, i) => (i % 7 ? 30 + (i % 1000) / 100 : NaN)), satPct = Uint8Array.from({ length: SAT_NX * SAT_NY }, (_, i) => i % 101);
  const header = { satelliteDate: "2026-12-15", modelRun: "a", modelValid: "b", modelDepthM: 5, bakedAt: "c" };
  const b = packSalinity({ header, values, satPct }), f = unpackSalinity(b.buffer as ArrayBuffer);
  assert.deepEqual(f.header, header);
  assert.deepEqual(f.satPct, satPct);
  assert.ok(values.every((v, i) => (Number.isNaN(v) ? Number.isNaN(f.values[i]) : Math.abs(v - f.values[i]) <= 0.0101)));
  assert.throws(() => unpackSalinity((b.buffer as ArrayBuffer).slice(0, 5000)), /not the file/);
});

test("salinity: the model file's name and the field's byte range", () => {
  assert.equal(cfsFile(Date.parse("2026-12-27T18:00:00Z")), "https://noaa-cfs-pds.s3.amazonaws.com/cfs.20261227/18/6hrly_grib_01/ocnf2026122800.01.2026122718.grb2");
  assert.deepEqual(gribRange("1:0:d=1:POT:5 m below sea level:\n2:900:d=1:SALTY:5 m below sea level:\n3:1500:x", "SALTY:5 m below sea level"), [900, 1499]);
  assert.throws(() => gribRange("1:0:d=1:POT:", "SALTY:5 m below sea level"), /no "SALTY/);
});

// the real message is from 105 m, so its level is rewritten to 5 m: only the depth byte differs from what NOAA sends
const message = (() => {
  const m = Uint8Array.from(fs.readFileSync(new URL("./__fixtures__/cfs_salty_105m_20261224.grb2", import.meta.url)));
  let p = 16;
  while (m[p + 4] !== 4) p += new DataView(m.buffer).getUint32(p);
  assert.equal(new DataView(m.buffer).getUint32(p + 24), 105);
  new DataView(m.buffer).setUint32(p + 24, 5);
  return m;
})();
const picture = async () => sharp(Buffer.from(Uint8Array.from({ length: SAL_NX * SAL_NY * 4 }, (_, i) => [50, 200, 9, 255][i % 4])), { raw: { width: SAL_NX, height: SAL_NY, channels: 4 } }).png().toBuffer();
const NOW = Date.parse("2026-12-24T07:00:00Z");

async function rig(up: { nasa: boolean; noaa: boolean }) {
  const log: string[] = [], png = await picture(), dir = fs.mkdtempSync(path.join(os.tmpdir(), "sal-"));
  const f = (async (u: string, init?: RequestInit) => {
    log.push(u);
    if (u.includes("gibs")) {
      if (!up.nasa) return new Response("", { status: 503 });
      return u === SMAP_NEWEST_URL ? new Response(null, { headers: { "layer-time-actual": "2026-12-12T00:00:00Z" } }) : u.endsWith(".xml") ? new Response(COLORS) : new Response(new Uint8Array(png));
    }
    if (!up.noaa) return new Response("", { status: 500 });
    if (!u.includes("/00/")) return new Response("", { status: 404 }); // the 06Z run is not up yet
    return u.endsWith(".idx") ? new Response(`1:0:d=1:SALTY:5 m below sea level:\n2:${message.length}:x`) : (assert.equal(new Headers(init?.headers).get("range"), `bytes=0-${message.length - 1}`), new Response(message));
  }) as unknown as typeof fetch;
  const clock = { ms: NOW }, store = new OceanSalinity(dir, f, () => clock.ms);
  return { log, clock, store, file: path.join(dir, "field.bin.gz") };
}
const open = (file: string) => { const b = zlib.gunzipSync(fs.readFileSync(file)); return unpackSalinity(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer); };

test("salinity: nothing is read until asked, then once for everyone, and the dates travel with the field", async () => {
  const { log, store, file } = await rig({ nasa: true, noaa: true });
  assert.equal(log.length, 0);
  const [a, b] = await Promise.all([store.get(), store.get()]);
  assert.ok(a && a.etag === b?.etag);
  assert.equal(log.filter((u) => u.endsWith(".grb2")).length, 1);
  const f = open(file);
  assert.equal(f.header.satelliteDate, "2026-12-12");
  assert.equal(f.header.modelValid, "2026-12-24T06:00:00.000Z");
  assert.ok(Number.isFinite(f.values[cell(20, -160)]) && Number.isNaN(f.values[cell(40, -100)]), "sea has a value, Kansas none");
});

test("salinity: without NASA the model stands alone and says so; without NOAA there is no field, and an old one is kept", async () => {
  const alone = await rig({ nasa: false, noaa: true });
  await alone.store.get();
  assert.equal(open(alone.file).header.satelliteDate, null);
  const up = { nasa: true, noaa: false }, r = await rig(up);
  assert.equal(await r.store.get(), null);
  const asked = r.log.length;
  assert.equal(await r.store.get(), null);
  assert.equal(r.log.length, asked, "no second try within ten minutes");
  const app = express();
  registerSalinityRoutes(app, r.store);
  const srv = app.listen(0), url = `http://127.0.0.1:${(srv.address() as { port: number }).port}/api/data/ocean-salinity`;
  try {
    assert.equal((await fetch(url)).status, 503);
    up.noaa = true; r.clock.ms += 11 * 60_000;
    const ok = await fetch(url), tag = ok.headers.get("etag")!;
    assert.equal(ok.status, 200);
    assert.equal(unpackSalinity(await ok.arrayBuffer()).header.satelliteDate, "2026-12-12"); // fetch opened the gzip
    assert.equal((await fetch(url, { headers: { "if-none-match": tag } })).status, 304);
  } finally { srv.close(); }
});
