import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { HEIGHT_AS_SENT_M, PRESSURE_TOO_OLD_MS, PressureField, _setPressure, heightLabel, liftForPressure, mslOf, refreshPressure } from "./pressure.ts";

const FT = 0.3048;
// as reported on 2026-12-28, 19:50Z: New York, Chicago, Charlotte, Denver, Seattle, Miami, London
const NOW = [[40.64, -73.76, 995.7], [41.96, -87.93, 1023.8], [35.22, -80.95, 1012.3], [39.85, -104.66, 1022.4], [47.44, -122.31, 1000.1], [25.79, -80.32, 1015.7], [51.48, -0.45, 1023]];
const flat = (a: number[][]) => a.flatMap(([la, lo, q]) => [Math.round(la * 100), Math.round(lo * 100), Math.round(q * 10)]);

test("a height as sent is off by about 27 ft for each hPa", () => {
  assert.ok(Math.abs(liftForPressure(1013.25)) < 1e-9);
  assert.ok(Math.abs(liftForPressure(995.7) / FT + 482) < 6, `New York, storm: ${(liftForPressure(995.7) / FT).toFixed()} ft`);
  assert.ok(Math.abs(liftForPressure(1023.8) / FT - 288) < 6, `Chicago: ${(liftForPressure(1023.8) / FT).toFixed()} ft`);
});

test("a plane on the runway comes out at the field's height, at each of seven airports", () => {
  const f = new PressureField(flat(NOW)), field = [4, 204, 228, 1655, 132, 2, 25];
  NOW.forEach(([la, lo, q], i) => {
    const sent = field[i] - liftForPressure(q); // what its transponder says there
    assert.ok(Math.abs(f.msl(sent, lo, la) - field[i]) < 1, `${la}: ${f.msl(sent, lo, la)} for ${field[i]}`);
  });
});

test("cruise, the ground mark and a missing height stay as sent; higher sent is always drawn higher", () => {
  const f = new PressureField(flat(NOW));
  assert.equal(f.msl(10668, -73.76, 40.64), 10668);
  assert.equal(f.msl(HEIGHT_AS_SENT_M, -73.76, 40.64), HEIGHT_AS_SENT_M);
  assert.equal(f.msl(0, -73.76, 40.64), 0);
  assert.ok(Number.isNaN(f.msl(NaN, -73.76, 40.64)));
  for (const q of [930, 995.7, 1050]) {
    const g = new PressureField([4064, -7376, q * 10]); let last = -Infinity;
    for (let h = 5; h < 7000; h += 10) { const v = g.msl(h, -73.76, 40.64); assert.ok(v > last, `${q} hPa, ${h} m`); last = v; }
  }
});

test("between airports it goes over smoothly, over the date line too, and far from all of them it fades out", () => {
  const f = new PressureField(flat([[40, -75, 990], [40, -73, 1000], [52, 179.5, 980]]));
  let last = f.liftAt(-76, 40);
  for (let lo = -76; lo < -66; lo += 0.02) { const v = f.liftAt(lo, 40); assert.ok(Math.abs(v - last) < 6, `${lo}: ${last} to ${v}`); last = v; }
  assert.ok(Math.abs(f.liftAt(-60, 40)) < 1e-6);
  assert.ok(Math.abs(f.liftAt(-179.6, 52) - liftForPressure(980)) < 2, "the airport on the other side of the date line counts");
  assert.ok(Math.abs(new PressureField([7000, 2000, 9800]).liftAt(26, 70) - liftForPressure(980)) < 40, "far north, where a degree is short");
});

test("read: used once it is here, the last one stays when a read fails, and it is not asked for again at once", async () => {
  _setPressure(null);
  assert.equal(mslOf(500, -73.76, 40.64), 500, "as sent while nothing is known");
  let asked = 0; const ok = (async () => { asked++; return { ok: true, json: async () => ({ s: flat(NOW) }) }; }) as unknown as typeof fetch;
  assert.equal(await refreshPressure(ok, 1_000_000), true);
  assert.ok(mslOf(500, -73.76, 40.64) < 360);
  assert.equal(await refreshPressure(ok, 1_060_000), false); assert.equal(asked, 1);
  const bad = (async () => ({ ok: false, json: async () => ({}) })) as unknown as typeof fetch;
  assert.equal(await refreshPressure(bad, 9_000_000), false);
  await assert.rejects(refreshPressure((async () => { throw new Error("offline"); }) as unknown as typeof fetch, 9_100_000));
  assert.ok(mslOf(500, -73.76, 40.64) < 360, "the last pressures stay");
  assert.equal(await refreshPressure(ok, 9_200_000), true, "and a failed read does not block the next");
  assert.equal(await refreshPressure(bad, 9_200_000 + PRESSURE_TOO_OLD_MS), true, "three hours without a read: let go, and placed again");
  assert.equal(mslOf(500, -73.76, 40.64), 500, "as sent, like before");
  _setPressure(null);
});

test("the page uses one height for the plane, its track, its card and the planes around it", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /breakSilences\(currentFlight\(raw\)\)\.map\(\(p\) => \(p\.al == null \? p : \{ \.\.\.p, al: mslOf\(p\.al, p\.lo, p\.la\) \}\)\)/);
  assert.match(page, /onGround \? altM : mslOf\(altM, lon, lat\)/);
  assert.match(page, /fix = aboveSea\(sent\)/); assert.match(page, /pushCrumb\(before, sent\)/);
  assert.equal((page.match(/aboveSea\(/g) ?? []).length, 3, "the live fix, the first fix of a pick, a watched plane");
});

test("the card says which height it shows", () => {
  _setPressure(flat(NOW));
  assert.equal(heightLabel(500, -73.76, 40.64), "ALT MSL");
  assert.equal(heightLabel(10668, -73.76, 40.64), "PRESS ALT", "flight levels are pressure altitudes");
  assert.equal(heightLabel(500, -73.76, 40.64, true), "PRESS ALT", "a past flight keeps its heights as sent");
  assert.equal(heightLabel(500, -40, 40), "PRESS ALT", "no airport within reach");
  assert.equal(heightLabel(NaN, -73.76, 40.64), "PRESS ALT");
  _setPressure(null); assert.equal(heightLabel(500, -73.76, 40.64), "PRESS ALT");
});
