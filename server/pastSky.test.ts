/**
 * pastSky.test.ts: a past flight whole, and the real planes around it. A small
 * day file is built with the builder's own functions, written to disk, read back
 * through the store and asked through the real routes.
 */
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import express from "express";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import {
  ByteWriter, SKY_COARSE, SKY_COARSE_DEG, SKY_FINE, SKY_FINE_DEG, SKY_MAX_SPAN_SEC, buildSkyFile, cellOf, cellsInBox, cutTrack,
  encodeAircraft, hexKey, keyHex, markGaps, parseSkyHeader, pieceFixes, readTrace, scanBlock, thinTrack, type SkyAlt, type SkyFix,
} from "./skyDay";
import { FLIGHT_SLOTS, dayFlights, decodeFlights, encodeFlights, flightSlot, joinFlights, pickFlight, sameFlight, splitFlights, type CallFix } from "./pastFlights";
import { nameEnds } from "./pastAirport";
import { SkyStore, localSource, r2Source } from "./skyStore";
import { HELD_REASON, PastSky, joinRuns, answerPast, partRanges, visitorMaySee, type FetchLike, type PastFlightsAnswer, type PastSkyAnswer, type PastTrackAnswer } from "./pastSky";
import { registerPastSkyRoutes } from "./skyRoutes";
import { HELPER_ENV, HELPER_QUEUE_MAX, SkyBusy, SkyHelper } from "./skyHelper";
import { createR2Client } from "./r2Client";

const T0 = Date.parse("2026-12-22T00:00:00Z") / 1000;
const M = 111_320;

/** a straight leg flown at one speed, a position every `every` seconds, with a small wobble */
function leg(t0: number, dur: number, a: [number, number, SkyAlt], b: [number, number, SkyAlt], c = "AAL1", every = 10, wobble = 0.0001): CallFix[] {
  const out: CallFix[] = [];
  for (let s = 0; s <= dur; s += every) {
    const f = s / dur, za = typeof a[2] === "number" ? a[2] : null, zb = typeof b[2] === "number" ? b[2] : null;
    out.push({ t: t0 + s, la: a[0] + (b[0] - a[0]) * f + Math.sin(s) * wobble, lo: a[1] + (b[1] - a[1]) * f, alt: za != null && zb != null ? Math.round(za + (zb - za) * f) : "ground", c });
  }
  return out;
}
/** Charlotte to LaGuardia: 20 min at the stand, 10 min of taxi, the flight, 6 min of taxi, 20 min parked */
const CLT: [number, number] = [35.2140, -80.9431], LGA: [number, number] = [40.7769, -73.8740];
function trip(t: number, c = "AAL1"): CallFix[] {
  const still = (at: [number, number], from: number, s: number) => leg(from, s, [at[0], at[1], "ground"], [at[0], at[1], "ground"], c, 60, 0);
  const rwy: [number, number] = [CLT[0] + 0.02, CLT[1]], land: [number, number] = [LGA[0] - 0.01, LGA[1]];
  return [
    ...still(CLT, t, 1200),
    ...leg(t + 1210, 590, [...CLT, "ground"], [...rwy, "ground"], c, 10, 0),
    ...leg(t + 1810, 990, [...rwy, 900], [36.5, -79.5, 35000], c),
    ...leg(t + 2810, 2990, [36.5, -79.5, 35000], [40, -75, 35000], c),
    ...leg(t + 5810, 990, [40, -75, 35000], [...land, 100], c),
    ...leg(t + 6810, 350, [...land, "ground"], [...LGA, "ground"], c, 10, 0),
    ...still(LGA, t + 7170, 1200),
  ];
}

test("addresses: the 24 bits and the non-ICAO mark survive", () => {
  for (const h of ["a08021", "000001", "ffffff", "~2990ab"]) assert.equal(keyHex(hexKey(h)), h);
  assert.notEqual(hexKey("~a08021"), hexKey("a08021"));
});

test("a block gives back what was put in: gaps, ground, unknown height, below sea level, west and south", () => {
  const pts: SkyFix[] = [
    { t: T0 + 3590, la: -33.9461, lo: 151.1772, alt: "ground" }, { t: T0 + 3605, la: -33.95, lo: 151.18, alt: -75 },
    { t: T0 + 3700, la: -34, lo: 151.3, alt: null }, { t: T0 + 5000, la: -34.5, lo: -179.9, alt: 41000, gap: true },
  ];
  const w = new ByteWriter(4);
  encodeAircraft(w, { hex: "~2990ab", flags: 9, rg: "VH-ABC", ty: "B738", c: "QFA1", pts }, T0 + 3600);
  encodeAircraft(w, { hex: "a08021", flags: 0, rg: "", ty: "", c: "", pts: pts.slice(0, 1) }, T0 + 3600);
  const { pieces: [a, b], held } = scanBlock(w.done(), T0 + 3600);
  assert.deepEqual([keyHex(a.key), a.flags, a.rg, a.ty, a.c, a.air, pieceFixes(a)], ["~2990ab", 9, "VH-ABC", "B738", "QFA1", true, pts]);
  assert.deepEqual([keyHex(b.key), b.air, held], ["a08021", false, []]);
  const cut = scanBlock(w.done(), T0 + 3600, { w: 151.25, s: -40, e: 160, n: -30, from: T0, to: T0 + 7200 }, (c) => c !== "");
  assert.deepEqual(pieceFixes(cut.pieces[0]), pts.slice(1, 3), "the position inside, and the one before the edge");
  assert.deepEqual(scanBlock(w.done(), T0 + 3600, undefined, (c) => c !== "").held.map(keyHex), ["a08021"]);
});

test("thinning: every dropped position lies within the tolerance at its own time, and no kept two are too far apart", () => {
  const raw = markGaps(trip(T0 + 40_000).map(({ t, la, lo, alt }) => ({ t, la, lo, alt })));
  const thin = thinTrack(raw, SKY_FINE);
  assert.ok(thin.length < raw.length / 4, `${thin.length} of ${raw.length}`);
  const known = new Set(raw.map((p) => p.t));
  assert.ok(thin.every((p) => known.has(p.t)), "every kept position was recorded");
  for (const q of raw) {
    const k = thin.findIndex((p) => p.t >= q.t), B = thin[k], A = thin[Math.max(0, k - 1)];
    const f = B.t === A.t ? 0 : (q.t - A.t) / (B.t - A.t);
    const off = Math.hypot((q.la - (A.la + (B.la - A.la) * f)) * M, (q.lo - (A.lo + (B.lo - A.lo) * f)) * M * Math.cos((q.la * Math.PI) / 180));
    assert.ok(off <= SKY_FINE.airM + 1, `${off} m at ${q.t}`);
    if (typeof q.alt === "number" && typeof A.alt === "number" && typeof B.alt === "number") assert.ok(Math.abs(q.alt - (A.alt + (B.alt - A.alt) * f)) <= SKY_FINE.altFt + 1);
  }
  for (let k = 1; k < thin.length; k++) assert.ok(thin[k].gap || thin[k].t - thin[k - 1].t <= SKY_MAX_SPAN_SEC + 60);
  // the moments of leaving and touching the ground are both kept
  const lift = raw.findIndex((p) => p.alt !== "ground");
  assert.ok(thin.some((p) => p.t === raw[lift].t) && thin.some((p) => p.t === raw[lift - 1].t));
});

test("a silence stays a gap, and so does a crossing of the 180 degree line", () => {
  const p = markGaps([{ t: 0, la: 0, lo: 179.9, alt: 30000 }, { t: 30, la: 0, lo: -179.9, alt: 30000 }, { t: 60, la: 0, lo: -179.8, alt: 30000 }, { t: 700, la: 0, lo: -179, alt: 30000 }]);
  assert.deepEqual(p.map((x) => !!x.gap), [false, true, false, true]);
  assert.deepEqual(thinTrack(p, SKY_FINE).map((x) => !!x.gap), [false, true, false, true]);
});

test("cut into cells and hours, then joined: the same track, with no gap made up at a seam", () => {
  const thin = thinTrack(markGaps(trip(T0 + 12_000).map(({ t, la, lo, alt }) => ({ t, la, lo, alt }))), SKY_FINE);
  const pieces = cutTrack(thin, T0, SKY_FINE_DEG);
  assert.ok(pieces.size >= 4, "the flight crosses cells and hours");
  const back = joinRuns(Array.from(pieces.values()));
  assert.deepEqual(back.map((p) => [p.t, !!p.gap]), thin.map((p) => [p.t, !!p.gap]));
  // one seam missing is a gap, never a straight line across the hole
  const some = Array.from(pieces.values()).filter((_, i) => i !== 1);
  assert.ok(joinRuns(some).length <= thin.length);
});

test("a plane that leaves a cell and comes back is not joined across its absence", () => {
  const p: SkyFix[] = [[1, 4.9], [2, 5.1], [3, 5.2], [4, 4.8], [5, 4.7]].map(([t, lo]) => ({ t: T0 + t, la: 1, lo, alt: 1000 }));
  const pieces = cutTrack(p, T0, 5);
  const west = pieces.get(cellOf(1, 4.9, 5)) as SkyFix[];
  assert.deepEqual(west.map((x) => [x.t - T0, !!x.gap]), [[1, false], [2, false], [3, true], [4, false], [5, false]]);
  assert.deepEqual(joinRuns(Array.from(pieces.values())).map((x) => !!x.gap), [false, false, false, false, false]);
});

test("cells of a box, across the 180 degree line too", () => {
  assert.deepEqual(cellsInBox({ w: 170, s: 0, e: -170, n: 1 }, 5).sort((a, b) => a - b), [cellOf(0, -180, 5), cellOf(0, -175, 5), cellOf(0, -170, 5), cellOf(0, 170, 5), cellOf(0, 175, 5)].sort((a, b) => a - b));
  assert.equal(cellsInBox({ w: -180, s: -90, e: 180, n: 90 }, 15).length, 24 * 12);
});

test("flights: from the stand to the stand, two trips are two, a touch and go is one", () => {
  const two = [...trip(T0, "AAL1"), ...trip(T0 + 9000, "AAL2").map((f) => ({ ...f }))];
  const fl = splitFlights(two);
  assert.deepEqual(fl.map((x) => x.callsign), ["AAL1", "AAL2"]);
  assert.ok(Math.abs(fl[0].from_t - (T0 + 1200)) <= 60, `leaves the stand, not the start of the day: ${fl[0].from_t - T0}`);
  assert.ok(Math.abs(fl[0].to_t - (T0 + 7170)) <= 60, `ends where it parks: ${fl[0].to_t - T0}`);
  assert.equal(fl[0].takeoff_t, T0 + 1810);
  assert.ok(fl[0].start_seen && fl[0].end_seen);
  const tg = [...leg(0, 600, [35, -80, 1500], [35.1, -80, 800]), ...leg(610, 30, [35.1, -80, "ground"], [35.11, -80, "ground"]), ...leg(650, 600, [35.11, -80, 900], [35.2, -80, 1500])];
  assert.equal(splitFlights(tg).length, 1);
  assert.equal(pickFlight(fl, T0 + 9000 + 3000, T0 + 9000 + 4000)?.callsign, "AAL2");
  assert.equal(pickFlight(fl, T0 + 80_000, T0 + 81_000), null);
});

test("a silence over an ocean is one flight; low, silent, low again is a landing; a new callsign is a new flight", () => {
  const a: CallFix = { t: 0, la: 45, lo: -55, alt: 37000, c: "BAW212" };
  assert.equal(sameFlight(a, { t: 3 * 3600, la: 52, lo: -15, alt: 37000, c: "BAW212" }), true);
  assert.equal(sameFlight(a, { t: 3 * 3600, la: 45.1, lo: -55, alt: 37000, c: "BAW212" }), false, "it did not cover the ground");
  assert.equal(sameFlight(a, { t: 3 * 3600, la: 52, lo: -15, alt: 37000, c: "BAW213" }), false);
  assert.equal(sameFlight({ ...a, alt: 1200 }, { t: 1500, la: 45.05, lo: -55, alt: 1500, c: "BAW212" }), false);
});

test("a taxi heard only at its start still begins the flight, under its own new callsign", () => {
  const f = [...trip(T0, "AAL1"), ...leg(T0 + 9000, 60, [...LGA, "ground"], [LGA[0] - 0.002, LGA[1], "ground"], "AAL2", 10, 0), ...leg(T0 + 10_200, 1200, [40.78, -73.88, 1000], [39, -76, 30000], "AAL2")];
  const x = splitFlights(f)[1];
  assert.equal(x.start_seen, true);
  assert.equal(x.from_t, T0 + 9000);
  const same = splitFlights(f.map((p) => ({ ...p, c: "N1" })))[1];
  assert.equal(same.start_seen, false, "a tail number says nothing about which flight the silence belongs to");
});

test("the source's trace: callsign carried forward, bad rows left out, flags read", () => {
  const tr = readTrace({ icao: "A08021", r: "N131NN", t: "A321", dbFlags: 8, timestamp: T0, trace: [[0, 35, -80, "ground", 0, null, 0, 0, null], [5, 35.1, -80, 1200, 0, null, 0, 0, { flight: "AAL1  " }], [5, 35.1, -80, 1300], [6, null, -80, 1300], [9, 35.2, -80, null]] });
  assert.deepEqual(tr?.fixes.map((f) => [f.t - T0, f.alt, f.c]), [[0, "ground", ""], [5, 1200, "AAL1"], [9, null, "AAL1"]]);
  assert.equal(tr?.flags, 2);
  assert.equal(readTrace({ icao: "nothex", timestamp: 1, trace: [] }), null);
  assert.equal(readTrace("<html>"), null);
});

test("a visitor sees scheduled airline flights only, and none marked private", () => {
  assert.equal(visitorMaySee("AAL3196", 0), true);
  assert.equal(visitorMaySee("AAL3196", 2), false);
  assert.equal(visitorMaySee("AAL3196", 4), false);
  assert.equal(visitorMaySee("N731L", 0), false);
  assert.equal(visitorMaySee("", 0), false);
});

test("a flight over midnight UTC is one flight in the list", () => {
  const f = trip(T0 + 86_400 - 4000), cut = T0 + 86_400;
  const [a, b] = [dayFlights(f.filter((p) => p.t < cut)), dayFlights(f.filter((p) => p.t >= cut))];
  assert.equal(a[0].end_seen, false);
  assert.equal(b[0].start_seen, false);
  const one = joinFlights([a, b]);
  assert.equal(one.length, 1);
  assert.equal(one[0].takeoff_t, T0 + 86_400 - 4000 + 1810);
  assert.ok(one[0].end_seen && one[0].start_seen);
});

// ── a whole day file, through the store and the routes ─────────────────────
interface Plane { hex: string; rg: string; ty: string; flags: number; fixes: CallFix[] }
const PLANES: Plane[] = [
  { hex: "a08021", rg: "N131NN", ty: "A321", flags: 0, fixes: trip(T0 + 50_000, "AAL3196") },
  { hex: "a11111", rg: "N100UW", ty: "A320", flags: 0, fixes: trip(T0 + 50_600, "AAL77") },
  { hex: "a22222", rg: "N731L", ty: "F7X", flags: 0, fixes: trip(T0 + 50_300, "N731L") },
  { hex: "a33333", rg: "N900XX", ty: "A320", flags: 2, fixes: trip(T0 + 50_900, "DAL9") },
  { hex: "a44444", rg: "N5", ty: "A320", flags: 0, fixes: leg(T0 + 52_000, 3000, [10, 10, 30000], [12, 12, 30000], "KLM5") },
];
const traceBytes = (p: Plane) => zlib.gzipSync(JSON.stringify({ icao: p.hex, r: p.rg, t: p.ty, dbFlags: p.flags ? 8 : 0, timestamp: T0, trace: p.fixes.map((f) => [+(f.t - T0).toFixed(1), +f.la.toFixed(6), +f.lo.toFixed(6), f.alt, 400, 90, 0, 0, { flight: f.c }]) }));
const PART = "https://github.com/adsblol/globe_history_2026/releases/download/v2026.12.22-planes-readsb-prod-0/v2026.12.22-planes-readsb-prod-0.tar";
let dir = "", server: Server, base = "", tar: Buffer, split = 0;
const asked: string[] = [];

function dayFile(planes: Plane[], url = PART): Buffer {
  const index: Array<{ key: number; off: number; size: number }> = [], tars: Buffer[] = [];
  const lv: Array<Map<number, ByteWriter>> = [new Map(), new Map()];
  const slots = Array.from({ length: FLIGHT_SLOTS }, () => new ByteWriter(16));
  let off = 0;
  for (const p of planes) {
    const b = traceBytes(p);
    index.push({ key: hexKey(p.hex), off, size: b.length });
    tars.push(b); off += b.length;
    const fl = dayFlights(p.fixes);
    for (const x of fl) nameEnds(x, T0);
    encodeFlights(slots[flightSlot(p.hex)], { hex: p.hex, flags: p.flags, flights: fl }, T0);
    ([[0, SKY_FINE, SKY_FINE_DEG], [1, SKY_COARSE, SKY_COARSE_DEG]] as const).forEach(([l, tol, deg]) => {
      const src = p.fixes.filter((f) => tol.ground || f.alt !== "ground").map(({ t, la, lo, alt }) => ({ t, la, lo, alt }));
      cutTrack(thinTrack(markGaps(src), tol), T0, deg).forEach((pts, key) => {
        const w = lv[l].get(key) ?? new ByteWriter(64);
        lv[l].set(key, w);
        encodeAircraft(w, { hex: p.hex, flags: p.flags, rg: p.rg, ty: p.ty, c: p.fixes[0].c, pts }, T0 + (key >>> 16) * 3600);
      });
    });
  }
  tar = Buffer.concat(tars); split = Math.floor(tars[0].length / 2);
  const gz = (m: Map<number, ByteWriter>) => new Map(Array.from(m, ([k, w]) => [k, zlib.gzipSync(w.done())] as [number, Buffer]));
  return Buffer.concat(buildSkyFile({ day: "2026-12-22", t0: T0, built_at: "2026-12-28T00:00:00Z", aircraft: planes.length, source_fixes: 1,
    source: { name: "adsb.lol daily archive", tag: "v2026.12.22-planes-readsb-prod-0", parts: [{ url: `${url}.aa`, size: split }, { url: `${url}.ab`, size: tar.length - split }] } },
  index, gz(lv[0]), gz(lv[1]), slots.map((w) => (w.n ? zlib.gzipSync(w.done()) : Buffer.alloc(0)))));
}
let refuse = 0;
const archive: FetchLike = async (url, init) => {
  asked.push(`${url.slice(-2)} ${init.headers.range}`);
  if (refuse) return new Response("no", { status: refuse });
  const [a, b] = init.headers.range.slice(6).split("-").map(Number), o = url.endsWith(".ab") ? split : 0;
  return new Response(new Uint8Array(tar.subarray(o + a, o + b + 1)), { status: 206 });
};

before(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "sky-"));
  fs.writeFileSync(path.join(dir, "2026-12-22.sky"), dayFile(PLANES));
  const app = express();
  const past = new PastSky({ store: new SkyStore([localSource(() => dir)]), fetchImpl: archive });
  const own = async (): Promise<PastSkyAnswer> => ({ recorded: true, status: "thin", reason: "own", hexes: [], hexes_seen: 0, held_back: 0, level: "own", credit: null });
  registerPastSkyRoutes(app, { ask: async (q) => zlib.gzipSync(JSON.stringify(await answerPast(past, q, own))), now: () => T0 + 2 * 86_400, isOwner: (req) => req.headers["x-test-owner"] === "1" });
  server = app.listen(0);
  await new Promise((ok) => server.once("listening", ok));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/data/aircraft`;
});
after(() => { server.close(); fs.rmSync(dir, { recursive: true, force: true }); });

type Body = PastTrackAnswer & PastSkyAnswer & PastFlightsAnswer; // a test reads the fields of the one it asked for
const ask = async (p: string, owner = false) => { const r = await fetch(`${base}/${p}`, { headers: owner ? { "x-test-owner": "1" } : {} }); return { status: r.status, cache: r.headers.get("cache-control"), body: (await r.json()) as Body }; };
const BOX = "bbox=-82,34,-73,42", MID = `from=${T0 + 53_000}&to=${T0 + 54_000}`;

test("past-track: a few minutes of a trip bring back all of it, with airports, from two parts of the archive", async () => {
  const { status, cache, body } = await ask(`past-track?hex=a08021&${MID}`);
  assert.equal(status, 200);
  assert.equal(cache, "no-store");
  assert.equal(body.status, "full");
  assert.equal(body.callsign, "AAL3196");
  assert.equal(body.flight.from_airport.id, "KCLT");
  assert.equal(body.flight.to_airport.id, "KLGA");
  assert.ok(body.flight.from_t <= T0 + 51_260 && Math.abs(body.flight.to_t - (T0 + 57_170)) <= 60, `${body.flight.from_t - T0} ${body.flight.to_t - T0}`);
  assert.equal(body.points[0][3], null, "on the ground at the stand");
  assert.equal(body.points[0][0], body.flight.from_t);
  assert.equal(body.gaps, undefined);
  assert.equal(body.credit.licence, "ODbL 1.0");
  assert.equal(asked.length, 2, "one member lying across two parts is two reads");
  await ask(`past-track?hex=a08021&${MID}`);
  assert.equal(asked.length, 2, "asked again, it is not read again");
});

test("past-track: max is kept to by thinning, never by cutting the end off", async () => {
  const { body } = await ask(`past-track?hex=a08021&${MID}&max=60`);
  assert.ok(body.points.length <= 60);
  assert.equal(body.points[body.points.length - 1][0], body.flight.to_t);
});

test("past-track: a private plane is held back from a visitor and given to the owner", async () => {
  const v = await ask(`past-track?hex=a22222&${MID}`), o = await ask(`past-track?hex=a22222&${MID}`, true);
  assert.deepEqual([v.body.status, v.body.reason, v.body.points.length, v.body.rg], ["none", HELD_REASON, 0, undefined]);
  assert.equal(o.body.status, "full");
  assert.equal((await ask(`past-track?hex=a33333&${MID}`)).body.status, "none", "an airline callsign does not lift a privacy mark");
});

test("past-track: not heard, no such time, no such day, archive refusing", async () => {
  assert.equal((await ask(`past-track?hex=a55555&${MID}`)).body.status, "none");
  assert.equal((await ask(`past-track?hex=a08021&from=${T0 + 100}&to=${T0 + 200}`)).body.status, "none");
  assert.match((await ask(`past-track?hex=a08021&from=${T0 - 90_000}&to=${T0 - 89_000}`)).body.reason, /isn't on the site yet/);
  refuse = 429;
  const r = await ask(`past-track?hex=a11111&${MID}`);
  refuse = 0;
  assert.equal(r.status, 502);
  assert.equal((await ask(`past-track?hex=a11111&${MID}`)).body.status, "full", "a refusal is not remembered as an empty day");
});

test("past-sky: the planes of that hour, without the picked one, at both levels of detail", async () => {
  for (const zoom of [5, 8]) {
    const { body } = await ask(`past-sky?${BOX}&${MID}&zoom=${zoom}&exclude=a08021`);
    assert.equal(body.status, "full");
    assert.deepEqual(body.hexes.map((h) => h.i), ["a11111"]);
    assert.equal(body.held_back, 2);
    assert.equal(body.level, zoom === 5 ? "coarse" : "fine");
    const h = body.hexes[0];
    assert.deepEqual([h.c, h.rg, h.ty, h.gaps], ["AAL77", "N100UW", "A320", undefined]);
    assert.ok(h.points[0][0] <= T0 + 53_000 && h.points[h.points.length - 1][0] >= T0 + 54_000, "it is there from the first second to the last");
  }
  const o = await ask(`past-sky?${BOX}&${MID}&zoom=8&exclude=a08021`, true);
  assert.deepEqual(o.body.hexes.map((h) => h.i).sort(), ["a11111", "a22222", "a33333"]);
  assert.equal(o.body.held_back, 0);
});

test("past-sky: a small box and a cap; an empty sky says full, a missing day says so", async () => {
  const far = await ask(`past-sky?bbox=11,11,11.5,11.5&from=${T0 + 53_500}&to=${T0 + 53_900}&zoom=9`);
  assert.deepEqual(far.body.hexes.map((h) => h.i), ["a44444"]);
  const one = await ask(`past-sky?${BOX}&${MID}&zoom=8&max=1`, true);
  assert.deepEqual([one.body.hexes.length, one.body.hexes_seen], [1, 4]);
  assert.match(one.body.reason, /1 of 4 planes are drawn/);
  const none = await ask(`past-sky?bbox=100,-10,101,-9&${MID}&zoom=8`);
  assert.deepEqual([none.body.status, none.body.hexes.length], ["full", 0]);
  const own = await ask(`past-sky?${BOX}&from=${T0 + 100_000}&to=${T0 + 101_000}`);
  assert.deepEqual([own.body.status, own.body.level], ["thin", "own"]);
  const old = await ask(`past-sky?${BOX}&from=${T0 - 900_000}&to=${T0 - 899_000}`);
  assert.equal(old.body.status, "none");
});

test("past-flights: each with both airports and its times, private ones for the owner only", async () => {
  const a = (await ask("past-flights?hex=a08021&days=3")).body;
  assert.equal(a.status, "thin");
  assert.match(a.reason, /1 of 3 days/);
  assert.deepEqual(a.flights.map((f) => [f.from_airport.id, f.to_airport.id, f.callsign, f.takeoff_t]), [["KCLT", "KLGA", "AAL3196", T0 + 51_810]]);
  assert.equal((await ask("past-flights?hex=a22222&days=3")).body.flights.length, 0);
  assert.equal((await ask("past-flights?hex=a22222&days=3", true)).body.flights.length, 1);
});

test("wrong questions are refused before anything is read", async () => {
  for (const p of ["past-track?hex=zz&from=1&to=2", `past-track?hex=a08021&from=${T0 + 10}&to=${T0}`, `past-track?hex=a08021&from=${T0}&to=${T0 + 90_000}`, `past-track?hex=a08021&${MID}&max=0`,
    `past-sky?bbox=1,2,3&${MID}`, `past-sky?bbox=-80,40,-70,30&${MID}`, `past-sky?${BOX}&${MID}&max=99999`, "past-flights?hex=a08021&days=400", "past-flights?hex="]) assert.equal((await ask(p)).status, 400, p);
});

test("a day file that names any other host, or is cut short, is not believed", async () => {
  const f = dayFile(PLANES, "https://example.com/x/v2026.12.22-planes-readsb-prod-0.tar");
  assert.equal(parseSkyHeader(f), null);
  assert.equal(parseSkyHeader(Buffer.from("not a sky file at all")), null);
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "sky-cut-"));
  try {
    const whole = dayFile(PLANES), p = parseSkyHeader(whole);
    assert.ok(p && "header" in p);
    fs.writeFileSync(path.join(d, "2026-12-22.sky"), whole.subarray(0, p.dataOff + p.header.fine.off + p.header.fine.count * 16 + 100));
    const past = new PastSky({ store: new SkyStore([localSource(() => d)]), fetchImpl: archive });
    await assert.rejects(past.sky({ box: { w: -82, s: 34, e: -73, n: 42 }, from: T0 + 53_000, to: T0 + 54_000, zoom: 8, max: 10, exclude: null, owner: true }), /read \d+ of \d+ bytes/);
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
});

test("part ranges: inside one part, and over an edge", () => {
  const parts = [{ url: "a", size: 100 }, { url: "b", size: 50 }];
  assert.deepEqual(partRanges(parts, 10, 20), [{ url: "a", from: 10, to: 29 }]);
  assert.deepEqual(partRanges(parts, 90, 20), [{ url: "a", from: 90, to: 99 }, { url: "b", from: 0, to: 9 }]);
});

test("flight slots: only the asked aircraft comes back", () => {
  const w = new ByteWriter(16), fl = dayFlights(trip(T0));
  encodeFlights(w, { hex: "a00001", flags: 0, flights: fl }, T0);
  encodeFlights(w, { hex: "a00401", flags: 2, flights: [] }, T0);
  assert.equal(decodeFlights(w.done(), T0, "a00001")?.flights[0].callsign, "AAL1");
  assert.deepEqual(decodeFlights(w.done(), T0, "a00401"), { hex: "a00401", flags: 2, flights: [] });
  assert.equal(decodeFlights(w.done(), T0, "a00002"), null);
});

test("the bucket is read by range, and an answer that ignores the range is a failure", async () => {
  const seen: Array<string | null> = [];
  let code = 206;
  const client = createR2Client({ accountId: "a", accessKeyId: "k", secretAccessKey: "s", bucket: "b", host: "a.r2.cloudflarestorage.com" } as Parameters<typeof createR2Client>[0], {
    fetchImpl: (async (_u: string, i: RequestInit) => { seen.push(new Headers(i.headers).get("range")); return new Response("abcd", { status: code }); }) as unknown as typeof fetch, maxRetries: 0 });
  const src = r2Source(client);
  assert.equal((await src.read("2026-12-22", 10, 4))?.toString(), "abcd");
  assert.deepEqual(seen, ["bytes=10-13"]);
  code = 200;
  assert.equal(await src.read("2026-12-22", 10, 4), null);
});

test("the helper process: answers from a real day file, one at a time, and ends when nobody asks", async () => {
  const was = process.env.SKY_DAY_DIR;
  process.env.SKY_DAY_DIR = dir;
  const h = new SkyHelper({ idleMs: 300 });
  try {
    assert.equal(h.running(), false, "nothing runs until somebody asks");
    const q = { op: "sky" as const, box: { w: -82, s: 34, e: -73, n: 42 }, from: T0 + 53_000, to: T0 + 54_000, zoom: 8, max: 10, exclude: "a08021", owner: false, nowSec: T0 + 9e5 };
    const [a, b] = await Promise.all([h.ask(q), h.ask({ ...q, exclude: null })]);
    const read = (g: Buffer) => (JSON.parse(zlib.gunzipSync(g).toString()) as PastSkyAnswer).hexes.map((x) => x.i).sort();
    assert.deepEqual([read(a), read(b)], [["a11111"], ["a08021", "a11111"]]);
    await assert.rejects(h.ask({ ...q, op: "nothing" } as unknown as Parameters<SkyHelper["ask"]>[0]), Error);
    assert.equal(h.running(), true, "a question it cannot answer does not end it");
    for (let i = 0; i < 40 && h.running(); i++) await new Promise((ok) => setTimeout(ok, 50));
    assert.equal(h.running(), false);
  } finally { h.stop(); if (was === undefined) delete process.env.SKY_DAY_DIR; else process.env.SKY_DAY_DIR = was; }
});

test("the helper process: too slow is ended, a full queue is refused, the server's own keys are not handed over", async () => {
  const f = path.join(dir, "slow.cjs");
  fs.writeFileSync(f, "process.on('message', () => {});");
  const h = new SkyHelper({ file: f, timeoutMs: 400 });
  const q = { op: "flights" as const, hex: "a08021", days: 1, nowSec: T0, owner: false };
  const all = Array.from({ length: HELPER_QUEUE_MAX }, () => h.ask(q).catch((e: Error) => e.message));
  await assert.rejects(h.ask(q), SkyBusy);
  assert.equal(await all[0], "the helper took too long");
  fs.writeFileSync(f, "process.exit(3);");
  assert.match(String((await Promise.all(all)).pop()), /helper ended/);
  h.stop();
  for (const k of ["ALPACA", "SESSION", "STRIPE", "OPENAI", "OWNER"]) assert.ok(!HELPER_ENV.some((e) => e.includes(k)), k);
});

test("an aircraft on the FAA's private list answers like one the day doesn't hold, for the owner too", async () => {
  const { IndustryLadd, setIndustryLaddForTests } = await import("./industryLadd");
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "sky-ladd-")), at = Date.parse("2026-12-29T12:00:00Z");
  const l = new IndustryLadd(d, () => at);
  const words = (o: unknown, hex: string) => JSON.stringify(o).split(hex).join("#");
  try {
    setIndustryLaddForTests(l);
    // the day file names this one N731L; the list holds its registration only
    l.install({ published: "2026-12-29", list: [...Array.from({ length: 120 }, (_, i) => `ZZ9Q${i}`), "N731L"].join("\n") });
    for (const owner of [true, false]) {
      for (const q of [(h: string) => `past-track?hex=${h}&${MID}`, (h: string) => `past-flights?hex=${h}&${MID}`]) {
        const a = await ask(q("a22222"), owner), b = await ask(q("a2222f"), owner);
        assert.equal(a.status, b.status);
        assert.equal(words(a.body, "a22222"), words(b.body, "a2222f"), q("a22222"));
      }
      const sky = await ask(`past-sky?${BOX}&${MID}&zoom=8`, owner);
      assert.doesNotMatch(JSON.stringify(sky.body), /a22222|N731L/);
    }
    assert.match(JSON.stringify((await ask(`past-sky?${BOX}&${MID}&zoom=8`, true)).body), /a08021/);
  } finally { setIndustryLaddForTests(null); fs.rmSync(d, { recursive: true, force: true }); }
});
