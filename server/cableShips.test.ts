// GET /api/data/cable_ships (server/cableShips.ts): the existing vessel snapshot filtered to a committed MMSI list.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "node:url";
import { cableShipList, cableShipsSnapshot, cableShipsHandler } from "./cableShips";

const here = path.dirname(fileURLToPath(import.meta.url));
const NOW = 1_796_766_000_000;
const WORLD = { lamin: -85, lamax: 85, lomin: -180, lomax: 180 };
const LIST = cableShipList({ built: "2026-12-08", source: "Wikidata", ships: [
  { qid: "Q101922094", name: "Pierre de Fermat", mmsi: "228041600", imo: "9694505", source: "wikidata", confidence: "source" },
  { qid: "Q10438835", name: "Pleijel", mmsi: "265098000", source: "wikidata", confidence: "source" },
  { qid: "Qbad", name: "Malformed", mmsi: "12", source: "wikidata", confidence: "source" },
] });

const pos = (lat: number, lon: number, at: number, name = "") => ({ lat, lon, sog: 0.2, cog: 90, name, at });

test("only well-formed list rows are kept", () => {
  assert.deepEqual(LIST.ships.map((s) => s.mmsi), ["228041600", "265098000"]);
  assert.deepEqual(cableShipList(null).ships, []);
});

test("matched on MMSI only, fresh positions only, the vessels route's row shape plus identity", () => {
  const positions = new Map([
    ["228041600", pos(48.38, -4.47, NOW - 60_000, "PIERRE DE FERMAT")],
    ["999999999", pos(1, 1, NOW, "PLEIJEL")],                       // a namesake under another number
    ["265098000", pos(59.3, 18.1, NOW - 3 * 3600_000, "PLEIJEL")],  // too old: not drawn, not counted
  ]);
  const statics = new Map([["228041600", { name: "PIERRE DE FERMAT", shiptype: 33 }]]);
  const d = cableShipsSnapshot(positions, statics, LIST, WORLD, NOW);
  assert.equal(d.count, 1);
  assert.equal(d.listed, 2);
  assert.equal(d.seen_worldwide, 1);
  assert.deepEqual(d.vessels[0], {
    mmsi: "228041600", name: "Pierre de Fermat", ais_name: "PIERRE DE FERMAT", lat: 48.38, lon: -4.47, sog: 0.2, cog: 90,
    shiptype: 33, received_at: NOW - 60_000, qid: "Q101922094", imo: "9694505", identity: "MMSI 228041600 from Wikidata Q101922094",
  });
  assert.equal(d.time, String(NOW - 60_000), "time = the newest position shown: the delta cursor moves only when a ship moves");
  assert.match(d.note, /1 of 2 listed cable ships are in our AIS feed now \(matched by MMSI\)/);
  // the status line (the generic layer reads filter_note): received now, and a ship not received is not drawn
  assert.equal(d.filter_note, "1 of 2 listed cable ships received in the last 20 min; a listed ship we have not received is not drawn (no last-known position)");
  assert.ok(!d.vessels.some((v: any) => v.mmsi === "265098000"), "the ship last received 3 h ago is not drawn");
});

test("the bbox narrows what is drawn, never what is counted as seen", () => {
  const positions = new Map([["228041600", pos(48.38, -4.47, NOW)]]);
  const d = cableShipsSnapshot(positions, new Map(), LIST, { lamin: 0, lamax: 10, lomin: 0, lomax: 10 }, NOW);
  assert.equal(d.count, 0);
  assert.equal(d.seen_worldwide, 1);
  assert.equal(d.time, "0");
});

test("the committed list: nine-digit MMSIs, Wikidata ids, source and confidence on every ship", () => {
  const doc = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "cable_ships.json"), "utf8"));
  assert.ok(doc.ships.length > 0 && doc.built && doc.source);
  const seen = new Set<string>();
  for (const s of doc.ships) {
    assert.match(s.mmsi, /^\d{9}$/);
    assert.match(s.qid, /^Q\d+$/);
    assert.equal(s.source, "wikidata");
    assert.equal(s.confidence, "source");
    assert.ok(!seen.has(s.mmsi));
    seen.add(s.mmsi);
  }
  assert.equal(cableShipList(doc).ships.length, doc.ships.length);
});

test("the route is registered on the existing vessel maps", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /app\.get\("\/api\/data\/cable_ships", cableShipsHandler\(\{ enabled: vesselStreamEnabled, positions: vesselPositions, statics: vesselStatics \}\)\)/);
});

test("the handler makes no upstream request and answers unchanged like the vessels route", async () => {
  const realFetch = globalThis.fetch;
  let fetches = 0;
  globalThis.fetch = (async () => { fetches += 1; throw new Error("no upstream"); }) as typeof fetch;
  try {
    const positions = new Map([["228041600", pos(48.38, -4.47, NOW - 60_000)]]);
    const h = cableShipsHandler({ enabled: () => true, positions, statics: new Map(), list: () => LIST, now: () => NOW });
    const out: unknown[] = [];
    const res = { set: () => undefined, json: (b: unknown) => { out.push(b); return b; } };
    await h({ query: {} }, res);
    const first = out[0] as { time: string; count: number };
    assert.equal(first.count, 1);
    await h({ query: { since: first.time } }, res);
    assert.deepEqual(out[1], { unchanged: true, time: first.time, count: 1 });
    positions.set("228041600", pos(48.39, -4.46, NOW - 1_000));        // the ship moved: a new answer
    await h({ query: { since: first.time } }, res);
    assert.equal((out[2] as { count: number }).count, 1);
    await cableShipsHandler({ enabled: () => false, positions, statics: new Map() })({ query: {} }, res);
    assert.equal((out[3] as { enabled: boolean }).enabled, false);
    assert.equal(fetches, 0, "no upstream request");
  } finally {
    globalThis.fetch = realFetch;
  }
});
