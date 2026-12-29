// The craft-model library: every asset decodes, every matching rule points at
// an asset that exists, and no rule ever passes a general shape or a relative
// off as the real craft.
import { test } from "node:test";
import { modelRotation } from "../orbital/craftPose.ts";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { decodeVtm2, FAR_MAX_PX, unpackVtm } from "./vtm2.js";
import { AIR_MODEL_IDS, airModelFor, airModelLabel } from "./airTypes.js";
import { SHIP_MODEL_IDS, shipModelFor, shipModelLabel, shipScale } from "./shipTypes.js";
import { DRAW_WHOLE, SAT_MODEL_IDS, SAT_SIZE_M, satDesignFor, satDesignLabel, satSizeShare, satSizeText } from "./satDesigns.js";
import { CRAFT_STRIDE_BYTES, metresPerPx, selectedPx, TAIL_SIT, craftFloorPx, craftLight, craftTriangleBudget, dayFactor, packCraft, planCraft, shadowPatch, sunEnu, viewMargin, type CraftItem } from "./craftField.js";
import { noseForward, satAttitude, satLight, satSunlight } from "./satMesh.js";
import { planShips, symbolHandover } from "../vesselLayer.js";
import { setUnits } from "../units.js";
import { VT_LIT_GLSL } from "./litShader.js";
import { buildShips } from "../vesselLayer.js";
import { rotationMat3 } from "../orbital/model3d.js";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "../../../public/models");
interface Row { id: string; kind: string; name: string; shape: "type" | "general"; source: string; licence: string; paidSite: boolean; sizeM: [number, number, number]; triangles: [number, number]; bytes: number; closeBytes?: number }
const ROWS = JSON.parse(readFileSync(join(DIR, "MODELS.json"), "utf8")) as Row[];
const byId = new Map(ROWS.map((r) => [r.id, r]));

test("every model on disk is listed with a source and a licence that allows a paid site", () => {
  const files = readdirSync(DIR).filter((f) => f.endsWith(".vtm")).map((f) => f.slice(0, -4));
  assert.deepEqual(files.filter((f) => !f.endsWith("-x")).sort(), ROWS.map((r) => r.id).sort());
  // the close-up mesh of a model sits beside it as <id>-x.vtm
  assert.deepEqual(files.filter((f) => f.endsWith("-x")).sort(), ROWS.filter((r) => r.closeBytes).map((r) => `${r.id}-x`).sort());
  for (const r of ROWS) {
    assert.ok(r.source.length > 5 && r.licence.length > 5, `${r.id}: source and licence stated`);
    assert.equal(r.paidSite, true, `${r.id}: may stay on a paid site`);
  }
});

test("every model decodes, is closed over its vertices and has a light version", () => {
  for (const r of ROWS) {
    const file = gunzipSync(readFileSync(join(DIR, `${r.id}.vtm`)));
    const m = decodeVtm2(file.buffer.slice(file.byteOffset, file.byteOffset + file.length) as ArrayBuffer);
    assert.equal(m.hi.count / 3, r.triangles[0], r.id);
    assert.ok(m.lo.count <= m.hi.count && m.lo.count / 3 <= 9000, `${r.id}: light mesh ${m.lo.count / 3}`);
    assert.ok(m.bboxMax[0] > m.bboxMin[0] && m.bboxMax[1] > m.bboxMin[1] && m.bboxMax[2] > m.bboxMin[2], r.id);
  }
});

test("decodeVtm2 refuses malformed files", () => {
  assert.throws(() => decodeVtm2(new ArrayBuffer(10)), /truncated header/);
  assert.throws(() => decodeVtm2(new ArrayBuffer(64)), /bad magic/);
});

test("the stored form unpacks to exactly the numbers that were packed", async () => {
  const { packVtm } = await import("../../../../scripts/models/meshkit.mjs" as string) as { packVtm(raw: Buffer): Buffer };
  const V = 5, idx = [0, 1, 2, 2, 1, 3, 3, 1, 4], raw = Buffer.alloc(48 + V * 16 + idx.length * 2);
  raw.write("VTM2", 0, "ascii"); raw.writeUInt32LE(V, 4); raw.writeUInt32LE(3, 8);
  for (let i = 48; i < 48 + V * 16; i++) raw[i] = (i * 97 + (i % 7) * 31) & 255;
  idx.forEach((v, i) => raw.writeUInt16LE(v, 48 + V * 16 + i * 2));
  const p = packVtm(raw), q = unpackVtm(p.buffer.slice(p.byteOffset, p.byteOffset + p.length) as ArrayBuffer);
  assert.equal(p.toString("ascii", 0, 4), "VTM3");
  assert.deepEqual(Buffer.from(q), raw);
});

test("a ground shadow's patch covers where the sun throws it, and a craft stays drawn when you zoom in on one end", () => {
  const q = shadowPatch([-10, -20, -3], [10, 20, 7], [0.6, 0, 0.8], -3);
  assert.ok(q[0] < -17.4 && q[2] >= 10 && q[1] < -20 && q[3] > 20, String(q)); // 10 m tall, sun from the right
  assert.ok(shadowPatch([-10, -20, 0], [10, 20, 10], [1, 0, 0.0001], 0)[0] >= -10 - 120 - 2, "a setting sun never asks for an endless patch");
  assert.ok(viewMargin(40, 0.01, 1000) > 5 && viewMargin(40, 100, 1000) < 1.16);
});

test("aircraft: type codes find their own model at its real length", () => {
  for (const id of AIR_MODEL_IDS) assert.ok(byId.has(id), `asset for ${id}`);
  for (const [t, id] of [["FA7X", "fa7x"], ["GA6C", "ga6c"], ["PC12", "pc12"], ["B738", "b738"], ["a20n ", "a20n"]]) {
    const m = airModelFor(t); assert.equal(m?.model, id); assert.equal(m?.exact, true);
  }
  for (const id of AIR_MODEL_IDS.filter((i) => !i.startsWith("heli"))) {
    const code = airModelFor(id.toUpperCase());
    if (code) assert.ok(Math.abs(code.lengthM - byId.get(id)!.sizeM[1]) < 0.6, `${id}: table ${code.lengthM} m, model ${byId.get(id)!.sizeM[1]} m`);
  }
});

test("aircraft: a model called exact is the type itself, never a general shape", () => {
  for (const id of AIR_MODEL_IDS) {
    const own = airModelFor(id.toUpperCase());
    if (own?.model === id && own.exact) assert.equal(byId.get(id)!.shape, "type", id);
  }
  for (const [t, id] of [["R44", "r44"], ["EC35", "ec35"], ["H60", "h60"], ["A343", "a343"], ["C414", "c414"], ["C421", "c414"], ["BE35", "be35"], ["B52", "b52"]]) {
    assert.deepEqual([airModelFor(t)?.model, airModelFor(t)?.exact], [id, true], t);
  }
  for (const id of ["helil", "helim", "glid"]) assert.equal(byId.get(id)?.shape, "general", id);
  const src = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "airTypes.ts"), "utf8");
  const seen = new Map<string, string>();
  for (const m of src.matchAll(/^ {2}\["(\w+)", "[^"]+", [\d.]+, "([^"]*)"(?:, "([^"]*)")?\],$/gm)) for (const c of `${m[2]} ${m[3] ?? ""}`.split(" ").filter(Boolean)) {
    assert.ok(!seen.has(c), `${c} is listed under ${seen.get(c)} and ${m[1]}`); seen.set(c, m[1]);
  }
  assert.ok(seen.size > 250, "the table was read");
});

test("aircraft: no part hangs in the air and no window is smeared (build.mjs checks every type the same way)", async () => {
  // @ts-ignore: plain JavaScript, not part of the site's own code
  const [{ FLEET }, { FLEET2 }, { buildAircraft }, { looseParts, smearedGlass }] = await Promise.all([import("../../../../scripts/models/aircraft.mjs"), import("../../../../scripts/models/aircraft2.mjs"), import("../../../../scripts/models/airframe.mjs"), import("../../../../scripts/models/loose.mjs")]);
  const all = [...FLEET, ...FLEET2] as { id: string; L: number }[];
  assert.deepEqual(all.map((s) => s.id).sort(), ROWS.filter((r) => r.kind === "aircraft").map((r) => r.id).sort(), "every aircraft on disk comes from the table");
  for (const id of ["pc12", "c172", "ga6c", "fa7x", "crj2", "b738"]) {
    const s = all.find((q) => q.id === id)!, m = buildAircraft(s, 1);
    assert.deepEqual(looseParts(m, s.L), [], `${id}: every part touches the body`);
    assert.equal(smearedGlass(m, s.L, 1), 0, `${id}: window glass keeps its shape`);
  }
  // and the check does see a part that has come off
  const s = all.find((q) => q.id === "pc12")! as any;
  const off = structuredClone({ ...s, extra: undefined }); for (const q of off.htail.secs) q.z += 3; off.bullet = undefined;
  assert.ok(looseParts(buildAircraft(off, 1), s.L).length > 0, "a tailplane lifted off the tail is caught");
});
test("aircraft: every skin faces out, so none is lit from the wrong side", async () => {
  // @ts-ignore: plain JavaScript, not part of the site's own code
  const [{ FLEET }, { FLEET2 }, { buildAircraft }, { insideOut }] = await Promise.all([import("../../../../scripts/models/aircraft.mjs"), import("../../../../scripts/models/aircraft2.mjs"), import("../../../../scripts/models/airframe.mjs"), import("../../../../scripts/models/insideout.mjs")]);
  const of = (id: string) => [...FLEET, ...FLEET2].find((q: { id: string }) => q.id === id)!, area = (m: object, L: number) => insideOut(m, L).reduce((q: number, t: { A: number }) => q + t.A, 0);
  for (const id of ["fa7x", "a320", "f15", "c172"]) { const s = of(id); assert.ok(area(buildAircraft(s, 1).faceOut(), s.L) < s.L * 0.05, `${id}: no dark patch`); }
  const s = of("fa7x"); assert.ok(area(buildAircraft(s, 1), s.L) > 5, "the trijet's intake, as drawn, is seen to face in");
});
test("aircraft: a relative is said to be one, and an unknown type gets no model", () => {
  const rel = airModelFor("GL6T")!;
  assert.equal(rel.exact, false);
  assert.match(airModelLabel("GL6T"), /closest shape .* GL6T; not the real type/);
  assert.match(airModelLabel("FA7X"), /3D model of the Dassault Falcon 7X.*not this aircraft's own colors/);
  assert.match(airModelLabel("S269"), /Shown as a light helicopter.*not the real type/);
  assert.match(airModelLabel("EN48"), /Shown as an Enstrom.*not the real type/);
  assert.match(airModelLabel("GLID"), /general glider shape.*not the real type/);
  for (const t of ["", null, undefined, "A225", "ZZZZ"]) assert.equal(airModelFor(t), null);
  assert.match(airModelLabel(""), /no aircraft type/);
});

test("ships: the class comes from the AIS type, never more than that is claimed", () => {
  for (const id of SHIP_MODEL_IDS) assert.equal(byId.get(id)?.shape, "general", id);
  for (const [type, name, len, id] of [
    [70, "BULK STAR", 180, "ship_bulk_g"], [70, "BULK STAR", 290, "ship_bulk"], [70, "BULK STAR", null, "ship_bulk_g"], [79, "ANNA", 88, "ship_cargo"],
    [70, "MSC OSCAR", 395, "ship_container_l"], [71, "MAERSK NARVIK", 172, "ship_container_s"], [70, "MSCARINA", 100, "ship_cargo"], // a prefix is a whole word
    [70, "PACIFIC HIGHWAY", 200, "ship_carcarrier"], [70, "PACIFIC HIGHWAY", 40, "ship_cargo"], [70, "HIGHWAYMAN", 200, "ship_bulk_g"],
    [80, "X", null, "ship_tanker"], [80, "X", 120, "ship_chem"], [84, "ARCTIC LNG", 290, "ship_lng"], [84, "ARCTIC PRINCESS", 288, "ship_lng_moss"], [84, "LNG BUNKER ONE", 110, "ship_chem"], [82, "BLUE GAS", 180, "ship_lpg"],
    [60, "X", 300, "ship_cruise"], [60, "X", null, "ship_ferry"], [60, "X", 150, "ship_ropax"], [60, "STENA X", 220, "ship_ropax"], [60, "STENA X", 300, "ship_cruise"],
    [30, "X", 11, "ship_fishing_s"], [30, "X", 40, "ship_fishing"], [52, "X", 28, "ship_tug"], [31, "X", 60, "ship_tug_o"], [33, "X", 90, "ship_dredger"],
    [35, "X", 140, "ship_navy"], [35, "X", 50, "ship_cutter"], [55, "X", 60, "ship_cutter"], [51, "X", 15, "ship_pilot"], [53, "X", 20, "ship_pilot"],
    [37, "X", 10, "ship_motorboat"], [37, "X", 30, "ship_yacht"], [37, "X", 90, "ship_superyacht"], [36, "X", 12, "ship_sail"], [40, "X", 40, "ship_hsc"],
  ] as const) assert.equal(shipModelFor(type, name, len)?.model, id, `${type} ${name} ${len}`);
  for (const t of [null, undefined, 0, 20, 99, 57]) assert.equal(shipModelFor(t), null);
  setUnits("metric");
  assert.match(shipModelLabel(80, "X", 250, 44), /General tanker shape, sized to this ship's broadcast 250 m; not this ship's own design/);
  setUnits("imperial");
  assert.match(shipModelLabel(80, "X", 250, 44), /sized to this ship's broadcast 820 ft; not/, "the size follows the unit setting");
  assert.match(shipModelLabel(70, "X", 180, 30), /^General cargo ship shape \(drawn as a bulk carrier with cranes\), sized to/, "AIS says cargo; the sort is only how it is drawn");
  assert.match(shipModelLabel(null), /does not say what type/);
});

test("ships: foam round the hull never counts as part of the ship's size", () => {
  for (const id of SHIP_MODEL_IDS) for (const file of [id, `${id}-x`]) {
    const raw = gunzipSync(readFileSync(join(DIR, `${file}.vtm`))), m = decodeVtm2(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length) as ArrayBuffer);
    assert.ok(m.bboxMax[1] - m.bboxMin[1] > m.lengthM * 2, `${file}: has a wake`);
    assert.ok(m.solidMax[1] - m.solidMin[1] < m.lengthM * 1.1, `${file}: solid length ${m.solidMax[1] - m.solidMin[1]} for a ${m.lengthM} m ship`);
    assert.ok(m.solidMin[2] > -0.8, `${file}: nothing hangs far below the water`);
  }
});

test("ships: stretched to the broadcast size, impossible sizes ignored", () => {
  const t = shipModelFor(80)!;
  assert.deepEqual(shipScale(t, 125, 22), { sx: 0.5, sy: 0.5, known: true });
  assert.deepEqual(shipScale(t, null, 30), { sx: 1, sy: 1, known: false });
  assert.deepEqual(shipScale(t, 511, 30), { sx: 1, sy: 1, known: false });
  assert.equal(shipScale(t, 125, 60).sx, 0.5, "a beam that cannot belong to that length follows the length");
  const [s] = buildShips([{ mmsi: "1", lat: 60, lon: 24, cog: 10, hdg: 200, shiptype: 80, len: 125, beam: 22 }, { mmsi: "2", lat: 60, lon: 24 }]);
  assert.equal(s.headingDeg, 200, "true heading wins over course");
  assert.equal(buildShips([{ mmsi: "2", lat: 60, lon: 24, shiptype: null }]).length, 0);
});

const pay = (name: string, rcsSize: "SMALL" | "MEDIUM" | "LARGE" | null = "LARGE", altKm = 700) => satDesignFor({ name, objectType: "PAYLOAD", rcsSize, altKm });

test("satellites: names lead to their own design", () => {
  for (const id of SAT_MODEL_IDS) assert.ok(byId.has(id), `asset for ${id}`);
  for (const [n, id] of [
    ["STARLINK-1007", "sat_starlink_v1"], ["STARLINK-30123", "sat_starlink_v2"], ["STARLINK-11072 [DTC]", "sat_starlink_d2c"],
    ["GPS BIIF-3  (PRN 24)", "sat_gps_iif"], ["NAVSTAR 81 (USA 319)", "sat_gps_iii"], ["GSAT0210 (GALILEO 13)", "sat_galileo"],
    ["COSMOS 2433 (720)", "sat_glonass"], ["IRIDIUM 106", "sat_iridium_next"], ["ONEWEB-0012", "sat_oneweb"], ["ISS (ZARYA)", "nasa_iss"],
    ["HST", "nasa_hubble"], ["TDRS 10", "nasa_tdrs2"], ["LANDSAT 8", "nasa_landsat8"], ["CSS (TIANHE)", "sat_tiangong"],
  ]) { const d = pay(n)!; assert.equal(d.model, id, n); assert.equal(d.tier, "exact", n); }
});

test("satellites: sister designs and general shapes are never called the real one", () => {
  assert.equal(pay("LANDSAT 9")!.tier, "family");
  assert.match(satDesignLabel(pay("LANDSAT 9")!), /sister design.*not this satellite's exact shape/);
  assert.equal(pay("IRIDIUM 33")!.tier, "class", "first-generation Iridium has no model here");
  assert.equal(pay("TDRS 3", "LARGE", 35786)!.model, "sat_gen_geo");
  for (const n of ["NEWSAT-99", "YAOGAN-39A", "INTELSAT 901"]) {
    const d = pay(n)!; assert.equal(d.tier, "class", n); assert.equal(byId.get(d.model)?.shape, "general", d.model);
    assert.match(satDesignLabel(d), /^General .* own design is not modelled$/);
  }
  for (const id of SAT_MODEL_IDS) if (byId.get(id)!.shape === "general") {
    assert.ok(/^sat_(gen_|rb_cz)/.test(id), id);
  }
});

test("satellites: rocket stages get a stage, debris and unknown objects get nothing", () => {
  const rb = (name: string) => satDesignFor({ name, objectType: "ROCKET BODY", rcsSize: "LARGE" });
  assert.equal(rb("FALCON 9 R/B")?.model, "sat_rb_falcon9");
  assert.equal(rb("SL-16 R/B")?.model, "sat_rb_sl16");
  assert.equal(rb("H-2A R/B")?.tier, "class");
  assert.equal(satDesignFor({ name: "FENGYUN 1C DEB", objectType: "DEBRIS" }), null);
  assert.equal(satDesignFor({ name: "OBJECT A", objectType: "UNKNOWN" }), null);
  assert.equal(satDesignFor({ name: "STARLINK-1007", objectType: null }), null);
});

test("the far shape: under two thirds of the light one's triangles, the same size to a pixel", () => {
  let light = 0, far = 0;
  for (const r of ROWS.filter((r) => r.kind === "aircraft" && !r.id.startsWith("nasa_"))) {
    const f = gunzipSync(readFileSync(join(DIR, `${r.id}.vtm`))), m = decodeVtm2(f.buffer.slice(f.byteOffset, f.byteOffset + f.byteLength) as ArrayBuffer), at = (i: number, k: number) => m.vertices[i * 16 + k * 2] | (m.vertices[i * 16 + k * 2 + 1] << 8);
    assert.notEqual(m.far.start, m.lo.start, `${r.id}: no far shape, run node scripts/models/far.mjs`);
    light += m.lo.count; far += m.far.count;
    const span = (g: { start: number; count: number }) => [0, 1, 2].flatMap((k) => { let a = 65535, b = 0; for (let i = g.start; i < g.start + g.count; i++) { const q = at(m.indices[i], k); if (q < a) a = q; if (q > b) b = q; } const s = (m.bboxMax[k] - m.bboxMin[k]) / 65535; return [a * s, b * s]; });
    const px = Math.max(...m.bboxMax.map((v, k) => v - m.bboxMin[k])) / FAR_MAX_PX, A = span(m.lo), B = span(m.far);
    A.forEach((v, k) => assert.ok(Math.abs(v - B[k]) <= px, `${r.id}: end ${k} moved ${(Math.abs(v - B[k]) / px).toFixed(2)} px`));
  }
  assert.ok(far < light * 0.45, `${far / light}`);
});

test("planCraft: nearest first, detail while it fits, nothing over budget", () => {
  const c = [3, 1, 2].map((d, i) => ({ model: "m", lengthM: 30, index: i, d2: d, ground: false }));
  const tris = () => ({ hi: 1000, lo: 100 });
  assert.deepEqual(planCraft(c, 1600, true, tris), [{ index: 1, hi: true }, { index: 2, hi: false }, { index: 0, hi: false }]);
  assert.deepEqual(planCraft(c, 250, false, tris).map((p) => p.index), [1, 2]);
  // a plane of a few dozen pixels takes the far shape, so more of them fit; one drawn in full detail never does
  const small = c.map((k) => ({ ...k, far: k.index !== 1 })), farTris = () => ({ hi: 1000, lo: 100, far: 40 });
  assert.deepEqual(planCraft(small, 200, false, farTris), [{ index: 1, hi: false }, { index: 2, hi: false, far: true }, { index: 0, hi: false, far: true }]);
  assert.deepEqual(planCraft(small.slice(0, 1).map((k) => ({ ...k, far: true })), 2000, true, farTris), [{ index: 1, hi: true }]);
  assert.ok(craftTriangleBudget("minimal", false) < craftTriangleBudget("reduced", false));
  assert.equal(craftTriangleBudget("full", true), craftTriangleBudget("full", false) / 4);
});

test("planShips: one detailed ship never costs the others their models", () => {
  const T: Record<string, { hi: number; lo: number }> = { big: { hi: 7000, lo: 1000 }, tug: { hi: 2600, lo: 500 } };
  const c = ["tug", "big", "big"].map((model, index) => ({ model, index, d2: index, lengthM: 1, ground: false }));
  assert.equal(planCraft([...c], 3750, true, (m) => T[m]).length, 2, "what the plain plan does");
  assert.deepEqual(planShips([...c], 3750, true, (m) => T[m]), [0, 1, 2].map((index) => ({ index, hi: false })));
  assert.equal(planShips([...c], 40_000, true, (m) => T[m]).filter((p) => p.hi).length, 3);
  assert.equal(planShips([...c], 900, true, (m) => T[m]).length, 1, "over budget even when light: the caller keeps the symbols");
});

test("packCraft: positions relative to the view, wrapped at the date line", () => {
  const it: CraftItem = { model: "m", mercX: 0.999, mercY: 0.4, altM: 10, headingDeg: 90, climb: 0, velX: 0, velY: 0, ground: true, scaleX: 1, scaleY: 1, floorPx: 40, band: 1, hi: true };
  const b = packCraft([it], 0.001, 0.4), f = new Float32Array(b);
  assert.equal(b.byteLength, CRAFT_STRIDE_BYTES);
  assert.ok(Math.abs(f[0] + 0.002) < 1e-6);
  assert.equal(f[7], 1);
  assert.ok(craftFloorPx(14, 40) > craftFloorPx(9, 40) && craftFloorPx(9, 70) > craftFloorPx(9, 10));
});

test("tailwheel types park on all their wheels, and only on the ground", () => {
  for (const [id, [tan, y]] of Object.entries(TAIL_SIT)) {
    const raw = gunzipSync(readFileSync(join(DIR, `${id}.vtm`))), m = decodeVtm2(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length) as ArrayBuffer);
    const pos = new DataView(m.vertices.buffer, m.vertices.byteOffset), n = m.vertices.byteLength / 16, g = Math.atan(tan);
    let front = 9, back = 9;
    for (let i = 0; i < n; i++) {
      const at = (k: number) => m.bboxMin[k] + (m.bboxMax[k] - m.bboxMin[k]) * pos.getUint16(i * 16 + k * 2, true) / 65535;
      const h = at(1) * Math.sin(g) + (at(2) + m.groundM) * Math.cos(g) - y * Math.sin(g); // height above the ground, as the shader turns it
      if (at(1) > 0) front = Math.min(front, h); else back = Math.min(back, h);
    }
    assert.ok(Math.abs(front) < 0.06 && Math.abs(back) < 0.06, `${id}: main wheels ${front.toFixed(3)} m, tail wheel ${back.toFixed(3)} m off the ground`);
  }
  const it = { model: "c185-x", mercX: 0, mercY: 0, altM: 0, headingDeg: 0, climb: 0, velX: 0, velY: 0, ground: true, scaleX: 1, scaleY: 1, floorPx: 1, band: 0, hi: true };
  const b = (o: object) => [...new Float32Array(packCraft([{ ...it, ...o }], 0, 0)).slice(4, 8)].map((v) => Math.round(v * 100) / 100);
  assert.deepEqual(b({}), [0.21, 0, 0, 3.13]);
  assert.deepEqual(b({ ground: false }), [0, 0, 0, 0]);
  assert.deepEqual(b({ model: "c172" }), [0, 0, 0, 1]);
});

test("sunlight: noon is high, midnight is below, Earth's shadow dims a low satellite", () => {
  const noon = Date.UTC(2026, 5, 21, 12), up = sunEnu(0, 23.4, noon);
  assert.ok(up[2] > 0.99); assert.ok(sunEnu(180, -23.4, noon)[2] < -0.99);
  assert.equal(dayFactor(1), 1); assert.equal(dayFactor(-1), 0);
  assert.equal(satSunlight(0.5, 400), 1); assert.ok(satSunlight(-0.99, 400) < 0.8 && satSunlight(-0.99, 400) >= 0.5, "dimmer in Earth's shadow, never a black shape over the bright map");
  assert.equal(satSunlight(-0.1, 35786), 1, "a high satellite just past the terminator is still lit");
});

test("satellite attitude: a proper rotation, away-from-Earth side up on screen", () => {
  const a = satAttitude(rotationMat3(0.6, 0.3));
  const det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[3] * (a[1] * a[8] - a[2] * a[7]) + a[6] * (a[1] * a[5] - a[2] * a[4]);
  assert.ok(Math.abs(det - 1) < 1e-5); assert.ok(a[7] > 0.9);
  const l = satLight([0, 0, -1], [0, 0, 1]); // sun straight behind
  assert.ok(l[2] > 0.3 && Math.abs(Math.hypot(...l) - 1) < 1e-9);
  assert.ok(satLight([0.1, 0, -0.99], [0.8, 0, 0.3])[2] > 0.3, "a sun below the craft's horizon still lights it");
});

test("night light on a craft is neutral, so white paint never reads as the blue cruise band", () => {
  const m = VT_LIT_GLSL.match(/air = mix\(vec3\(dot\(air, vec3\([^)]*\)\)\) \* vec3\(([^)]*)\), air, clamp\(day \* 2\.0 - 1\.0/);
  assert.ok(m, "the night tint line is present");
  const rgb = m![1].split(",").map(Number);
  assert.ok(Math.max(...rgb) / Math.min(...rgb) < 1.1);
});

test("craft are lit by the real sun by day and from above at night", () => {
  const noon: [number, number, number] = [0.3, -0.4, Math.sqrt(1 - 0.25)];
  craftLight(noon).forEach((v, i) => assert.ok(Math.abs(v - noon[i]) < 1e-9));
  const night = craftLight([0.6, 0, -0.8]);
  assert.ok(night[2] > 0.7, "light from above after dark");
  for (let z = -1; z <= 1; z += 0.05) assert.ok(craftLight([Math.sqrt(Math.max(0, 1 - z * z)), 0, z])[2] > 0, `never from below (sun ${z.toFixed(2)})`);
});

test("ship symbols are handed over whenever the models cover them, even if the symbols arrive late", () => {
  const on = symbolHandover(0.95, true);
  assert.deepEqual(on, ["case", ["get", "m3d"], 0, 0.95]);
  assert.equal(symbolHandover(on, true), null, "already handed over: nothing to set");
  assert.equal(symbolHandover(on, false), 0.95, "goes back to the opacity it had");
  assert.equal(symbolHandover(0.4, false), null);
  assert.deepEqual(symbolHandover(0.4, true), ["case", ["get", "m3d"], 0, 0.4], "a rebuilt or dimmed symbol layer is caught");
  const one = symbolHandover(0.95, false, "230000001");
  assert.deepEqual(one, ["case", ["==", ["to-string", ["get", "mmsi"]], "230000001"], 0, 0.95], "a tapped ship hides only its own symbol");
  assert.equal(symbolHandover(one, false, "230000001"), null);
  assert.equal(symbolHandover(one, false, null), 0.95);
  assert.equal((symbolHandover(one, true, "230000001") as unknown[][])[1][0], "any");
});

test("the plane you tap in the sky is drawn large, like a tapped satellite; near buildings a craft is as long as it is", () => {
  const at = (z: number) => metresPerPx(z, 35.2), jet = 44.5; // Charlotte, an A321
  assert.equal(Math.round(selectedPx(9.2, 700, 9000, at(9.2))), 201, "where a tap on a plane lands");
  assert.equal(selectedPx(3, 700, 9000, at(3)), 72, "zoomed out it never disappears");
  assert.ok(selectedPx(9.2, 300, 9000, at(9.2)) <= 126, "a phone with its card open keeps room around it");
  assert.equal(selectedPx(9.2, 700, 0, at(9.2)), 72, "parked, seen from far out");
  // Mike, 2026-12-28, 3D Charlotte at zoom 16: "why so large on the ground"
  for (const z of [15.6, 16.1, 17, 18.5]) {
    assert.equal(selectedPx(z, 900, 0, at(z)), 14, `zoom ${z}: only a speck is held up, no jet and no ship`);
    assert.equal(craftFloorPx(z, jet, "ground", at(z)), 0);
    assert.equal(craftFloorPx(z, 200, "water", at(z)), 0);
  }
  assert.ok(craftFloorPx(16, 8, "air", at(16)) > 14, "a small plane in the sky is still seen");
  // on the way in and on the way down its size on screen never jumps
  const px = (z: number, h: number) => Math.max(selectedPx(z, 900, h, at(z)), jet / at(z));
  for (let z = 8; z < 19; z += 0.05) assert.ok(Math.abs(px(z + 0.05, 0) - px(z, 0)) < Math.max(2.5, 0.05 * px(z, 0)), `zoom ${z.toFixed(2)}`);
  for (let h = 0; h < 2000; h += 10) assert.ok(Math.abs(px(15, h + 10) - px(15, h)) < 4, `${h} m up`);
});

test("a followed satellite flies nose first and shows its underside from below", () => {
  const near = (a: ArrayLike<number>, b: number[], what: string) => b.forEach((v, i) => assert.ok(Math.abs(a[i] - v) < 1e-5, `${what}: ${Array.from(a).map((x) => x.toFixed(2))}`));
  const at = { lonDeg: 12, latDeg: 20 }, look = (pitch: number, course: number) => satAttitude(noseForward(modelRotation({ lng: 12, lat: 20, bearing: 0, pitch }, at, course)));
  const above = look(0, 0), below = look(180, 0), east = look(0, 90);
  near(above.slice(3, 6), [0, 1, 0], "flying north, seen from above, north up: its nose is up the screen");
  near(above.slice(6, 9), [0, 0, 1], "and its top faces the viewer");
  near(below.slice(6, 9), [0, 0, -1], "from below its top faces away");
  near(east.slice(3, 6), [1, 0, 0], "flying east: nose to the right");
});

test("satellites: the drawn size follows the real one, and the card says the real one", () => {
  for (const m of ROWS) if (m.kind === "satellite") assert.ok(Math.abs(SAT_SIZE_M[m.id] - Math.max(...m.sizeM)) < 0.06, `${m.id}: ${SAT_SIZE_M[m.id]} m against ${Math.max(...m.sizeM)} m in the mesh`);
  for (const id of SAT_MODEL_IDS) assert.ok(SAT_SIZE_M[id] > 0, id);
  const share = (id: string) => satSizeShare(id);
  assert.ok(share("nasa_iss") > share("sat_tiangong") * 1.001 && share("sat_tiangong") > share("sat_starlink_v2") && share("sat_starlink_v2") > share("sat_gps_iii") && share("sat_gps_iii") > share("sat_oneweb") && share("sat_oneweb") > share("sat_superdove"));
  const of = (name: string) => satDesignFor({ name, objectType: "PAYLOAD", rcsSize: "LARGE", altKm: 500 })!;
  assert.equal(satSizeText(of("ISS (ZARYA)")), "358 ft at its longest");
  assert.equal(satSizeText(of("STARLINK-31234")), "92 ft at its longest");
  assert.equal(satSizeText(of("SOMETHING NEW")), null, "a general shape: nobody told us its size");
  assert.equal(satSizeText(of("THEMIS A")), null, "its long booms are cut short in the model");
});

test("satellites: a small one still has its body: a light version cut to pieces is never drawn", () => {
  // the light mesh must still cover the craft: the share of each side the light triangles reach, against the full ones
  const reach = (m: ReturnType<typeof decodeVtm2>, r: { start: number; count: number }) => {
    const dv = new DataView(m.vertices.buffer, m.vertices.byteOffset, m.vertices.byteLength), lo = [1, 1, 1], hi = [0, 0, 0];
    for (let i = r.start; i < r.start + r.count; i++) for (let k = 0; k < 3; k++) { const v = dv.getUint16(m.indices[i] * 16 + k * 2, true) / 65535; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    return hi.map((h, k) => (h - lo[k]) * (m.bboxMax[k] - m.bboxMin[k]));
  };
  for (const r of ROWS) if (r.kind === "satellite" && !DRAW_WHOLE.has(r.id)) {
    const b = readFileSync(join(DIR, `${r.id}.vtm`)), u = gunzipSync(b), m = decodeVtm2(u.buffer.slice(u.byteOffset, u.byteOffset + u.length) as ArrayBuffer);
    const full = reach(m, m.hi), light = reach(m, m.lo);
    assert.ok(Math.max(...light) > Math.max(...full) * 0.8, `${r.id}: light ${light.map((x) => x.toFixed(1))} against ${full.map((x) => x.toFixed(1))}`);
  }
});
