import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SHIP_FAST_LIMIT_SEC, SHIP_LIMIT_SEC, ShipMotion, shipLimitSec, shipWord, type MovingShip } from "./vesselMotion.js";
import { VesselLayer } from "./vesselLayer.js";
import { distMeters } from "./air/trackModel.js";

const ship = (over: Partial<MovingShip> = {}): MovingShip => ({ mmsi: "230000001", lat: 60, lon: 25, sog: 12, cog: 90, shiptype: 70, age: 0, ...over });
const ageOf = (v: MovingShip) => (v.age == null ? null : v.age * 1000);
const off = (a: { lat: number; lon: number }, b: { lat: number; lon: number }) => distMeters(a.lat, a.lon, b.lat, b.lon);
const M = 12 * 0.514444;

test("how long a ship is carried on: 10 minutes, 2 for fast craft and pilots, never one that lies still", () => {
  assert.equal(shipLimitSec(ship()), SHIP_LIMIT_SEC);
  assert.equal(shipLimitSec(ship({ shiptype: 40 })), SHIP_FAST_LIMIT_SEC);
  assert.equal(shipLimitSec(ship({ shiptype: 50 })), SHIP_FAST_LIMIT_SEC);
  assert.equal(shipLimitSec(ship({ sog: 34 })), SHIP_FAST_LIMIT_SEC);
  for (const v of [{ sog: 0.6 }, { sog: null }, { cog: null }, { sog: 102.3 }]) assert.equal(shipLimitSec(ship(v)), 0);
});

test("a ship goes on from its report at that report's own time, and stops at its limit", () => {
  const m = new ShipMotion(); m.take([ship({ age: 40 })], 0, ageOf);
  assert.ok(Math.abs(off(m.at("230000001", 0)!, ship()) - 40 * M) < 1);
  assert.ok(Math.abs(off(m.at("230000001", 300_000)!, ship()) - 340 * M) < 5);
  const end = { ...m.at("230000001", 560_000)! };
  assert.ok(off(m.at("230000001", 1_100_000)!, end) < 0.1);
});

test("a moored ship and one whose report has no age stay where they were reported", () => {
  const m = new ShipMotion(), still = ship({ sog: 0.3 }), old = ship({ mmsi: "2", age: undefined });
  m.take([still, old], 0, ageOf);
  assert.equal(m.placed(still, 500_000), still); assert.equal(m.placed(old, 500_000), old);
});

test("a new report is closed on without a jump and never by sailing backward", () => {
  const m = new ShipMotion(); m.take([ship()], 0, ageOf); m.drawn(60_000);
  const was = { ...m.at("230000001", 60_000)! };
  const real = ship({ lon: 25 + (50 * M) / (111_195 * 0.5) }); // it had gone 10 s less far than worked out
  m.take([real], 60_000, ageOf);
  assert.ok(off(m.at("230000001", 60_000)!, was) < 0.5);
  let last = was.lon;
  for (let t = 60_000; t <= 160_000; t += 1000) { const p = m.at("230000001", t)!; assert.ok(p.lon >= last - 1e-9, `backward at ${t}`); last = p.lon; }
  assert.ok(Math.abs(off(m.at("230000001", 160_000)!, real) - 100 * M) < 2);
});

test("a ship in a gap stops short of land; one just heard is left alone", () => {
  const land = (lon: number) => (lon > 25.02 ? 30 : 0), m = new ShipMotion();
  m.take([ship({ age: 90 })], 0, ageOf, land);
  assert.ok(m.at("230000001", 500_000)!.lon <= 25.02);
  const n = new ShipMotion(); n.take([ship()], 0, ageOf, land);
  assert.ok(n.at("230000001", 500_000)!.lon > 25.02);
});

test("the card says estimated in a gap, last known after it, and nothing while the ship is heard", () => {
  assert.equal(shipWord(60, 600, true), null);
  assert.equal(shipWord(200, 600, true), "Estimated, last heard 3 min ago");
  assert.equal(shipWord(840, 600, true), "Last known position, heard 14 min ago");
  assert.equal(shipWord(200, 0, false), null, "at anchor a report comes every 3 minutes");
  assert.equal(shipWord(600, 0, false), "Last known position, heard 10 min ago");
  const m = new ShipMotion(); m.take([ship()], 0, ageOf);
  assert.equal(m.word("230000001", 60_000), null); assert.equal(m.word("230000001", 240_000), "Estimated, last heard 4 min ago"); assert.equal(m.word("9", 0), null);
});

test("the 3D ships move with it, and the picked ship is where the camera asks for it", () => {
  const m = new ShipMotion(), layer = new VesselLayer(); m.take([ship()], performance.now(), ageOf);
  layer.setVessels([ship()], m); layer.setSelected("230000001");
  const at = layer.getSelectedLonLat(10_000)!;
  assert.ok(Math.abs(off(at, ship()) - 10 * M) < 3);
  (layer as any).place(performance.now() + 60_000);
  const s = (layer as any).ships[0];
  assert.ok(s.velX > 0); assert.ok(Math.abs(s.velX * 40_030_000 * 0.5 - M) < 0.1);
});

test("wiring: the page moves ships on the glide it has, and the server says how old each report is", () => {
  const page = readFileSync("client/src/pages/datamap.tsx", "utf8"), server = readFileSync("server/liveDelta.ts", "utf8");
  assert.match(page, /transformData: sail,/);
  assert.match(page, /shipLayer\.setVessels\(d\.vessels \|\| \[\], sailing\)/);
  assert.match(page, /toVectors: \(d\) => sailed\(d\.vessels \|\| \[\]\)/);
  assert.match(page, /className="vt-flight-est vt-ship-est" data-testid="ship-estimate"/);
  assert.match(server, /age: Math\.max\(0, Math\.round\(\(now - v\.at\) \/ 1000\)\)/);
});
