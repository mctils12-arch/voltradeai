import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import { MILITARY, NO_WINDOWS, PAINTED_AIRLINES, PAINT_BYTES, PRIVATE_PAINTS, VT_PAINT_GLSL, airPaintFor, packPaint, paintSeed } from "./airPaint.js";
import { AIR_MODEL_IDS, airModelFor, airModelLabel, paintedModelFor } from "./airTypes.js";
import { decodeVtm2 } from "./vtm2.js";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "../../../public/models");
const mesh = (id: string) => { const b = readFileSync(join(DIR, `${id}.vtm`)), r = b[0] === 0x1f ? gunzipSync(b) : b; return decodeVtm2(r.buffer.slice(r.byteOffset, r.byteOffset + r.byteLength) as ArrayBuffer); };

test("an airliner wears its airline's colours only when the callsign is that airline's flight", () => {
  assert.equal(airPaintFor("b738", "DAL123", "a1b2c3")?.airline, "Delta");
  assert.equal(airPaintFor("b738", " swa45 ", null)?.airline, "Southwest");
  assert.notDeepEqual(airPaintFor("b738", "DAL123", null)?.paint, airPaintFor("b738", "UAL123", null)?.paint);
  // no flight number, an unknown code, one that flies for several airlines, or a registration: plain
  for (const cs of ["DAL", "DALLAS1", "QQQ12", "SKW3301", "RPA4400", "N123DL", "", null, undefined]) assert.equal(airPaintFor("b738", cs, "a1b2c3"), null, String(cs));
  assert.equal(new Set(PAINTED_AIRLINES).size, PAINTED_AIRLINES.length);
  for (const c of PAINTED_AIRLINES) assert.match(c, /^[A-Z]{3}$/);
});

test("a parcels airline's freighter is drawn without cabin windows; an airline with passengers keeps them", () => {
  for (const cs of ["UPS2912", "FDX1400", "GTI8052", "CKS240", "GEC8162", "DHK52"]) assert.equal(airPaintFor("b763", cs, null)?.paint.cargo, true, cs);
  for (const cs of ["DAL12", "DLH400", "CLH10", "KAL82", "SCX300"]) assert.ok(!airPaintFor("b763", cs, null)?.paint.cargo, cs);
  const plain = airPaintFor("b744", "CLX77", null)!;
  assert.ok(plain.plain && plain.paint.cargo && !plain.airline, "a freight airline whose colours aren't drawn: plain white");
  assert.match(airModelLabel("B744", "CLX77", null), /in plain paint, not this aircraft's own colors$/);
  const { cargo, ...passengers } = airPaintFor("b748", "GEC1", null)!.paint;
  assert.equal(cargo, true); assert.deepEqual(passengers, airPaintFor("b748", "DLH1", null)!.paint, "the same colours otherwise");
});

test("a private aircraft keeps one scheme, never an airline's; military types keep their own grey or green", () => {
  const a = airPaintFor("pc12", "N12PC", "a9f001"), b = airPaintFor("pc12", "DAL123", "A9F001 ");
  assert.equal(a?.paint, b?.paint); assert.equal(b?.airline, undefined);
  assert.equal(airPaintFor("pc12", "N12PC", null), null, "nothing to tell it apart by: plain");
  for (const id of MILITARY) { assert.ok(AIR_MODEL_IDS.includes(id), id); assert.equal(airPaintFor(id, "DAL123", "a1b2c3"), null, id); }
  for (const [id, own] of [["fa7x", PRIVATE_PAINTS.jets], ["c172", PRIVATE_PAINTS.light], ["r44", PRIVATE_PAINTS.rotor]] as const) {
    const n = new Map<unknown, number>();
    for (let i = 0; i < 4000; i++) { const p = airPaintFor(id, null, (0xa00000 + i * 37).toString(16))!.paint; assert.ok((own as readonly unknown[]).includes(p)); n.set(p, (n.get(p) ?? 0) + 1); }
    assert.equal(n.size, own.length, `${id}: every scheme gets used`);
    assert.ok(Math.max(...n.values()) < 3 * (4000 / own.length), `${id}: spread evenly`);
  }
  assert.notEqual(paintSeed("a00001"), paintSeed("a00002"));
});

test("the card says whose colours are shown, and that they may not be this aircraft's", () => {
  assert.match(airModelLabel("B738", "DAL123", "a1"), /^3D model of the Boeing 737-800, in Delta's usual colors without its logo; this one may be painted differently$/);
  assert.match(airModelLabel("FA7X", "N7X", "a1"), /^3D model of the Dassault Falcon 7X, in a paint scheme of ours, not this aircraft's own$/);
  assert.match(airModelLabel("B738", "SKW12", "a1"), /in plain paint, not this aircraft's own colors$/);
  assert.match(airModelLabel("C17", "RCH123", "a1"), /in typical service colors, without markings$/);
  assert.match(airModelLabel("GL6T", "N1", "a1"), /closest shape .* GL6T; not the real type\. Drawn in a paint scheme of ours/);
});

test("the model handed to the map carries its paint, one object per type and paint", () => {
  const a = paintedModelFor({ type: "B738", callsign: "DAL1", icao24: "a" }), b = paintedModelFor({ type: "b738 ", callsign: "DAL2", icao24: "b" });
  assert.equal(a, b); assert.equal(a?.model, "b738"); assert.equal(a?.painted?.airline, "Delta");
  assert.equal(paintedModelFor({ type: "GL6T", callsign: null, icao24: "a1" })?.exact, false, "a relative stays a relative once painted");
  assert.equal(paintedModelFor({ type: "ZZZZ", callsign: "DAL1", icao24: "a" }), null);
  assert.equal(paintedModelFor({ type: "B738" }), airModelFor("B738"));
});

test("packPaint: what the shader decodes is what was asked for; no paint is all zero", () => {
  const u = new Uint8Array(PAINT_BYTES * 2); packPaint(u, 0, null); assert.ok(u.every((v) => v === 0));
  for (const p of [...PRIVATE_PAINTS.jets, ...PRIVATE_PAINTS.light, ...PRIVATE_PAINTS.rotor, ...PAINTED_AIRLINES.map((c) => airPaintFor("b738", `${c}1`, null)!.paint)]) {
    packPaint(u, PAINT_BYTES, p); const q = u.subarray(PAINT_BYTES);
    assert.equal((q[0] << 16) | (q[1] << 8) | q[2], p.body); assert.equal(q[3], p.cargo ? NO_WINDOWS : 255); assert.equal(q[7], p.fin);
    for (const [got, want, tol] of [[q[11] / 500, p.nose, 0.002], [q[15] / 250, p.band, 0.003], [q[20] / 200, p.sweep, 0.006], [q[21] / 250 - 0.5, p.lean, 0.003], [q[22] / 100 - 1.25, p.line, 0.006], [q[23] / 100, p.rise, 0.006]]) assert.ok(Math.abs(got - want) <= tol, `${got} for ${want}`);
  }
  for (const f of new Set(PAINTED_AIRLINES.map((c) => airPaintFor("b738", `${c}1`, null)!.paint.fin))) assert.ok(f === 0 || VT_PAINT_GLSL.includes(`fin == ${f}`), `tail pattern ${f} is drawn`);
});

test("the paint finds the body and fin of every painted model", () => {
  for (const id of AIR_MODEL_IDS) {
    if (MILITARY.has(id) || id === "ball") continue; // a balloon has neither
    for (const f of [id, `${id}-x`]) {
      if (!existsSync(join(DIR, `${f}.vtm`))) continue;
      const m = mesh(f), { fus, finZ, finY } = m.paintBox, L = m.solidMax[1] - m.solidMin[1];
      assert.ok(fus[1] > L * (id === "b47g" || id === "uh12" || id === "lama" ? 0.1 : 0.45) && // the Bell 47, Hiller and Lama are a glass cabin with a thin boom
         fus[1] <= L * 1.01, `${f}: body ${fus[1]} m of ${L}`);
      assert.ok(fus[3] > 0.25 && fus[3] < (id === "nt07" ? 9 : 5), `${f}: half height ${fus[3]}`);
      if (finZ[1] > finZ[0]) assert.ok(finY[0] > finY[1] && finY[2] > finY[3], `${f}: fin ${finY}`);
    }
  }
});
