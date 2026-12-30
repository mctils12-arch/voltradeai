// BUILD the craft models: node scripts/models/build.mjs [id,id,...]
// Writes client/public/models/<id>.vtm (hi + light mesh, baked shading) and
// client/public/models/MODELS.json (what each model is, where its shape came
// from, its licence). Four worker processes; about a minute for everything.
// NASA conversions are written by scripts/models/nasa.mjs, not here.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { MAT, writeVtm2 } from "./meshkit.mjs";
import { looseParts, smearedGlass, LONG_GLASS } from "./loose.mjs";
import { FLEET as FLEET1 } from "./aircraft.mjs";
import { FLEET2 } from "./aircraft2.mjs";
import { buildAircraft } from "./airframe.mjs";
import { SHIPS, buildShip } from "./ships.mjs";
import { SATS, buildSat } from "./sats.mjs";
import { LANDERS, buildLander } from "./landers.mjs";
import { MARS_LANDERS } from "./marslanders.mjs";
import { DEEP } from "./deepspace.mjs";

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../client/public/models");
const FLEET = [...FLEET1, ...FLEET2];
const OWN = "our own geometry";
const jobs = [
  ...FLEET.map((s) => ({ id: s.id, kind: "aircraft", name: s.name, ref: s.ref, s, L: s.L })),
  ...SHIPS.map((s) => ({ id: `ship_${s.id}`, kind: "ship", name: s.name, ref: "typical proportions of the class; a general shape, never a named ship", s, L: s.L })),
  ...[...SATS, ...DEEP].map((s) => ({ id: `sat_${s.id}`, kind: "satellite", name: s.name, ref: s.ref, s, L: 0 })),
  ...LANDERS.map((s) => ({ id: `moon_${s.id}`, kind: "lander", name: s.name, ref: s.ref, s, L: 0 })),
  ...MARS_LANDERS.map((s) => ({ id: `mars_${s.id}`, kind: "lander", name: s.name, ref: s.ref, s, L: 0 })),
];

function build(j) {
  const mk = j.kind === "aircraft" ? buildAircraft : j.kind === "ship" ? buildShip : j.kind === "lander" ? buildLander : buildSat;
  const hi = mk(j.s, 1), lo = mk(j.s, 0), close = j.kind === "satellite" || j.kind === "lander" ? null : mk(j.s, 2); // satellites are drawn one at a time already
  if (j.kind === "aircraft") { // never ship a craft with a part hanging in the air or glass dragged along the skin
    const L = looseParts(hi, j.L); if (L.length) throw new Error(`${j.id}: ${L.length} loose part(s), see loose.mjs`);
    if (!LONG_GLASS.has(j.id) && smearedGlass(hi, j.L, 1) + smearedGlass(close, j.L, 2)) throw new Error(`${j.id}: smeared window glass`);
  }
  // published length wins over the sum of our stations (rotorcraft excluded:
  // their box includes the rotor)
  if (j.kind === "aircraft" && !/^heli/.test(j.id)) {
    const b = hi.bounds(), k = j.L / (b.mx[1] - b.mn[1]);
    if (Math.abs(k - 1) > 0.1) throw new Error(`${j.id}: length off by ${((k - 1) * 100).toFixed(0)}%`);
    for (const m of [hi, lo, close]) for (const v of m.v) v.p = [v.p[0], v.p[1] * k, v.p[2]];
  }
  // how far the wheels (or skids) hang below the origin
  const groundM = j.kind !== "aircraft" ? 0 : j.s.gear ? -j.s.gear.z : -hi.bounds().mn[2];
  const reach = j.kind === "ship" ? j.s.B * 0.5 : null;
  hi.bakeAO({ rays: 40, reach }); lo.bakeAO({ rays: 16, reach }); close?.bakeAO({ rays: 36, reach, mirror: j.kind === "aircraft", grid: 1800 });
  const r = writeVtm2(path.join(OUT, `${j.id}.vtm`), hi, lo, { lengthM: j.L, groundM });
  const x = close ? writeVtm2(path.join(OUT, `${j.id}-x.vtm`), close, null, { lengthM: j.L, groundM }) : null;
  const box = hi.bounds((v) => v.mat !== MAT.FOAM), size = (j.kind === "ship" ? box.mx.map((v, k) => v - box.mn[k]) : r.mx.map((v, k) => v - r.mn[k])).map((v) => +v.toFixed(2)); // foam is not part of the ship
  return { id: j.id, kind: j.kind, name: j.name, shape: j.kind === "ship" || j.s.general || /^heli/.test(j.id) ? "general" : "type", source: `${OWN}: ${j.ref}`, licence: "VolTradeAI, own work", paidSite: true, sizeM: size, triangles: [r.tHi, r.tLo], bytes: r.bytes, ...(x ? { closeTriangles: x.tHi, closeBytes: x.bytes } : {}), ...(j.s.faces ? { faces: j.s.faces, bodyAt: [0, 0, 0], ...(j.s.frameM ? { frameM: j.s.frameM } : {}) } : {}) };
}

if (isMainThread) {
  fs.mkdirSync(OUT, { recursive: true });
  const want = process.argv[2]?.split(",");
  const todo = jobs.filter((j) => !want || want.some((w) => j.id === w || j.id.startsWith(w + "_"))).map((j) => j.id);
  const out = []; let next = 0;
  await Promise.all(Array.from({ length: Math.min(4, os.cpus().length) }, () => new Promise((ok, no) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: 1 });
    const feed = () => (next < todo.length ? w.postMessage(todo[next++]) : (w.terminate(), ok()));
    w.on("message", (m) => { out.push(m); feed(); }); w.on("error", no); feed();
  })));
  // rows left by nasa.mjs runs
  for (const f of fs.readdirSync(OUT).filter((n) => n.startsWith(".nasa-"))) { out.unshift(...JSON.parse(fs.readFileSync(path.join(OUT, f), "utf8"))); fs.rmSync(path.join(OUT, f)); }
  const file = path.join(OUT, "MODELS.json"), old = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : [];
  const done = new Map(out.map((m) => [m.id, m])), all = [...old.filter((m) => !done.has(m.id)), ...done.values()].sort((a, b) => (a.kind + a.id < b.kind + b.id ? -1 : 1));
  fs.writeFileSync(file, "[\n" + all.map((m) => "  " + JSON.stringify(m)).join(",\n") + "\n]\n");
  console.log(`${out.length} models, ${(out.reduce((a, m) => a + m.bytes, 0) / 1e6).toFixed(2)} MB`);
} else parentPort.on("message", (id) => parentPort.postMessage(build(jobs.find((j) => j.id === id))));
