// Landing runway, touchdown, stop and taxi estimate at a timed airport (server/airportArrivals.ts,
// arrivalLog.ts, cltGround.ts). Positions are built on KCLT's real runway ends and gates.
// Run: npx tsx --test server/airportArrivals.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { ArrivalTracker, MIN_OWN, airlineOf, estimateTaxi, likelyArea, localHour, placeAt, spread, type ArrivalFix, type Landing } from "./airportArrivals";
import express from "express";
import { KCLT, board, fixOf, landingView, readLog, registerArrivalRoutes, startArrivalLog, tellable } from "./arrivalLog";
import { GROUND_POLL_MS, coversAirport, createGroundWatch, groundOffReason } from "./cltGround";

const T0 = Date.UTC(2026, 11, 28, 17, 0, 0); // noon at Charlotte
const end = (id: string) => { const r = KCLT.runways.find((x) => x.id === id); assert.ok(r); return r; };
const OPP: Record<string, string> = { "01L": "19R", "19R": "01L", "01R": "19L", "19L": "01R", "36": "18", "18": "36" };
/** a point `alongM` past the threshold of `id` on its centreline */
function on(id: string, alongM: number) {
  const a = end(id), b = end(OPP[id]), k = 111_320 * Math.cos((a.lat * Math.PI) / 180);
  const dx = (b.lon - a.lon) * k, dy = (b.lat - a.lat) * 110_540, L = Math.hypot(dx, dy);
  return { lat: a.lat + (dy / L) * alongM / 110_540, lon: a.lon + (dx / L) * alongM / k, trk: (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360 };
}
const base = { hex: "a5b760", reg: "N468AN", type: "A21N", callsign: "AAL2956" };
/** a landing as the feed would report it every 15 s: final, roll, taxi, stop at `gate` */
function fly(id: string, gate: [number, number], o: { taxiMin?: number; start?: number; who?: Partial<ArrivalFix> } = {}): ArrivalFix[] {
  const out: ArrivalFix[] = [], t0 = o.start ?? T0, v = 70; // m/s
  for (let s = -90; s < 0; s += 15) {
    const p = on(id, s * v);
    out.push({ ...base, ...o.who, ...p, altFt: 748 - (s * v * 0.0524) * 3.28084, onGround: false, gsKt: 136, vsFpm: -700, t: t0 + s * 1000 });
  }
  const roll = on(id, 800);
  out.push({ ...base, ...o.who, ...roll, altFt: null, onGround: true, gsKt: 95, t: t0 + 15_000 });
  const n = Math.round(((o.taxiMin ?? 7) * 60 - 15) / 15);
  for (let i = 1; i <= n; i++) {
    const f = i / n;
    out.push({ ...base, ...o.who, lat: roll.lat + (gate[0] - roll.lat) * f, lon: roll.lon + (gate[1] - roll.lon) * f, trk: null, altFt: null, onGround: true, gsKt: i === n ? 0 : 14, t: t0 + 15_000 + i * 15_000 });
  }
  const last = out[out.length - 1];
  for (let i = 1; i <= 14; i++) out.push({ ...last, t: last.t + i * 15_000 });
  return out;
}
const B9: [number, number] = [35.21834, -80.94561];

test("a landing on each runway end is named by the runway it used, timed, and placed at its gate", () => {
  for (const id of ["01L", "19R", "01R", "19L", "36", "18"]) {
    const closed: Landing[] = [], tr = new ArrivalTracker(KCLT, (l) => closed.push(l));
    for (const f of fly(id, B9)) tr.push(f);
    assert.equal(closed.length, 1, id);
    const l = closed[0];
    assert.equal(l.runway, id); assert.equal(l.place, "gate B9"); assert.equal(l.area, "B"); assert.equal(l.note, null);
    assert.ok(Math.abs(l.down_at - T0) < 15_000, `${id}: touchdown within a report of the real one`);
    assert.ok(l.taxi_s != null && Math.abs(l.taxi_s - 420) <= 30, `${id}: ${l.taxi_s} s of taxi`);
  }
});

test("a hole in the feed never becomes taxi time", () => {
  // the plane drops out half way in and is next heard standing at its gate: the restart-in-the-middle case
  const closed: Landing[] = [], tr = new ArrivalTracker(KCLT, (l) => closed.push(l));
  const all = fly("01L", B9), stop = all.findIndex((f) => f.gsKt === 0);
  for (const f of [...all.slice(0, 12), ...all.slice(stop + 2).map((f) => ({ ...f, t: f.t + 20 * 60_000 }))]) tr.push(f);
  assert.equal(closed.length, 1);
  assert.equal(closed[0].runway, "01L"); assert.equal(closed[0].place, "gate B9");
  assert.equal(closed[0].taxi_s, null); assert.match(closed[0].note ?? "", /gap in the feed/);
  assert.equal(closed[0].side_at, null, "the moment it reached the terminal side is not known either");
});

test("a go-around, a plane passing over, and a plane that only taxis are not landings", () => {
  const closed: Landing[] = [], tr = new ArrivalTracker(KCLT, (l) => closed.push(l));
  const up = fly("36", B9).slice(0, 6);
  for (const f of up) tr.push(f);
  for (let i = 1; i < 6; i++) tr.push({ ...base, ...on("36", 1500 + i * 1000), altFt: 1200 + i * 700, onGround: false, gsKt: 160, vsFpm: 2200, t: T0 + i * 15_000 });
  tr.tick(T0 + 10 * 60_000, T0 + 10 * 60_000);
  for (let i = 0; i < 20; i++) tr.push({ ...base, hex: "a00001", lat: 35.21 + i * 0.0003, lon: -80.949, trk: 356, altFt: null, onGround: true, gsKt: 12, t: T0 + i * 15_000 });
  assert.equal(closed.length + tr.taxiing().length, 0);
});

test("once a plane has flown again, its last landing is no longer told", () => {
  const tr = new ArrivalTracker(KCLT);
  const all = fly("36", B9), last = all[all.length - 1];
  for (const f of all) tr.push(f);
  assert.equal(tr.latest(base.hex, last.t)?.runway, "36");
  tr.push({ ...base, ...on("36", 6000), altFt: 2900, onGround: false, gsKt: 180, vsFpm: 2000, t: last.t + 60 * 60_000 });
  assert.equal(tr.latest(base.hex, last.t + 61 * 60_000), null);
});

test("a visitor is told about airline landings only; the owner about every plane", () => {
  for (const [cs, visitor] of [["AAL2956", true], ["JIA5534", true], ["N123AB", false], ["EJA846", false], ["XYZ12", false], ["AAL", false], [null, false]] as const) {
    const tr = new ArrivalTracker(KCLT), all = fly("36", B9, { who: { callsign: cs } }), t = all[all.length - 1].t;
    for (const f of all) tr.push(f);
    assert.equal(tellable(tr, base.hex, t, false), visitor); assert.equal(tellable(tr, base.hex, t, true), true);
  }
});

test("a private plane that parked on the same ramp twice is told its usual spot on the next landing; twice in different places, nothing", () => {
  const who = { hex: "aae267", reg: "N1", callsign: "N1", type: "C68A" }, GA: [number, number] = [35.2103, -80.9319], NR: [number, number] = [35.2203, -80.9312];
  for (const [second, want] of [[GA, "general aviation ramp"], [NR, null]] as const) {
    const tr = new ArrivalTracker(KCLT);
    for (const [i, g] of [GA, second].entries()) for (const f of fly("36", g as [number, number], { taxiMin: 3, start: T0 + i * 7200_000, who })) tr.push(f);
    assert.deepEqual(tr.history().map((l) => l.spot?.map((v) => Math.round(v * 1e4) / 1e4)), [GA, second]);
    const next = fly("18", GA, { start: T0 + 4 * 7200_000, who });
    for (const f of next.slice(0, 5)) tr.push(f);
    const v = landingView(tr, who.hex, next[4].t);
    assert.equal(v?.state, "on_final"); assert.equal(v?.usual, want); assert.equal(v?.estimate, null, "no time before there are timed ramp landings");
    assert.equal(tellable(tr, who.hex, next[4].t, false), false);
  }
});

test("silent after short final while the feed works: it landed, with no taxi time; with the feed down, nothing is claimed", () => {
  for (const feedUp of [true, false]) {
    const closed: Landing[] = [], tr = new ArrivalTracker(KCLT, (l) => closed.push(l));
    for (const f of fly("18", B9).slice(0, 6)) tr.push(f);
    tr.tick(T0 + 5 * 60_000, feedUp ? T0 + 5 * 60_000 : T0 - 20_000);
    tr.tick(T0 + 80 * 60_000, feedUp ? T0 + 80 * 60_000 : T0 - 20_000);
    assert.equal(closed.length, feedUp ? 1 : 0);
    if (feedUp) { assert.equal(closed[0].runway, "18"); assert.equal(closed[0].taxi_s, null); assert.equal(closed[0].note, "not seen to park"); }
  }
});

test("held short is not parked: standing on a taxiway keeps the clock running", () => {
  const closed: Landing[] = [], tr = new ArrivalTracker(KCLT, (l) => closed.push(l));
  const all = fly("01L", B9), cut = 14;
  for (const f of all.slice(0, cut)) tr.push(f);
  const held = { ...all[cut - 1], lat: 35.2102, lon: -80.9585, gsKt: 0 };
  for (let i = 1; i <= 20; i++) tr.push({ ...held, t: held.t + i * 15_000 });
  assert.equal(closed.length, 0);
  for (const f of all.slice(cut)) tr.push({ ...f, t: f.t + 300_000 });
  assert.equal(closed.length, 1);
  assert.ok((closed[0].taxi_s as number) > 420 + 270, "the hold is part of the taxi");
});

const row = (o: Partial<Landing>): Landing => ({ hex: "a1", reg: null, type: null, callsign: "AAL1", runway: "01L", down_at: T0 - 86_400_000, down_err_s: 7, side_at: null, side_seen: true, parked_at: 1, place: "gate B9", area: "B", taxi_s: 600, note: null, ...o });

test("estimate: the recorded days to the terminal side until MIN_OWN timed taxis exist, then the gate", () => {
  const q = { runway: "01L", downAt: T0, area: null, airline: true };
  const early = estimateTaxi(KCLT, Array.from({ length: MIN_OWN - 1 }, () => row({})), q);
  assert.ok(early); assert.equal(early.to, "side"); assert.equal(early.words, "Terminal side");
  assert.ok(early.early < early.at && early.at < early.late); assert.ok(early.late - early.early >= 2 * 60_000);
  const own = estimateTaxi(KCLT, Array.from({ length: MIN_OWN }, () => row({})), q);
  assert.ok(own); assert.equal(own.to, "gate"); assert.equal(own.at, T0 + 600_000); assert.match(own.basis, /^20 timed landings on 01L/);
});

test("estimate: a private jet gets no terminal time, and a ramp time only from ramp stops", () => {
  const q = { runway: "36", downAt: T0, area: "GA", airline: false };
  assert.equal(estimateTaxi(KCLT, [], q), null);
  assert.equal(estimateTaxi(KCLT, Array.from({ length: 40 }, () => row({ runway: "36" })), q), null, "gate taxis say nothing about the hangars");
  const e = estimateTaxi(KCLT, Array.from({ length: MIN_OWN }, () => row({ runway: "36", area: "GA", callsign: "N1", taxi_s: 180 })), q);
  assert.ok(e); assert.equal(e.words, "On the ramp"); assert.equal(e.at, T0 + 180_000);
});

test("where a plane parks: its own stops first, then its airline's, never a coin toss", () => {
  const jet = [row({ hex: "j", callsign: "N1", area: "NR" }), row({ hex: "j", callsign: "N1", area: "NR" })];
  assert.equal(likelyArea(jet, { hex: "j", callsign: "N1" }), "NR");
  assert.equal(likelyArea(jet.slice(1), { hex: "j", callsign: "N1" }), null, "one stop is not a habit");
  const air = Array.from({ length: 30 }, (_, i) => row({ hex: `h${i}`, callsign: `DAL${i}`, area: "A" }));
  assert.equal(likelyArea(air, { hex: "new", callsign: "DAL99" }), "A");
  assert.equal(likelyArea(air.map((l, i) => ({ ...l, area: i % 2 ? "B" : "C" })), { hex: "new", callsign: "DAL99" }), null);
  assert.equal(airlineOf("AAL1586"), "AAL"); assert.equal(airlineOf("N843S"), null);
});

test("places: a gate, a hangar ramp, and nowhere on a taxiway", () => {
  assert.deepEqual(placeAt(KCLT, ...B9), { place: "gate B9", area: "B" });
  assert.equal(placeAt(KCLT, 35.2103, -80.9319)?.area, "GA"); // where the site has seen Citations stand
  assert.equal(placeAt(KCLT, 35.2207, -80.9304)?.area, "NR");
  assert.equal(placeAt(KCLT, 35.2102, -80.9585), null);
});

test("spread and the airport's own clock", () => {
  assert.deepEqual(spread([1, 2, 3, 4, 5]), { n: 5, p10: 1.4, p25: 2, p50: 3, p75: 4, p90: 4.6 });
  assert.equal(spread([]), null); assert.equal(localHour(T0, KCLT.tz), 12);
});

test("the saved file's own numbers hang together: every strip end is a runway, every recorded spread is in order", () => {
  for (const s of KCLT.strips) for (const e of s.ends) assert.ok(KCLT.runways.some((r) => r.id === e));
  assert.ok(KCLT.prior);
  for (const [id, p] of Object.entries(KCLT.prior.by_runway)) {
    assert.ok(KCLT.runways.some((r) => r.id === id)); assert.ok(p.n >= 1 && p.p10 <= p.p25 && p.p25 <= p.p50 && p.p50 <= p.p75 && p.p75 <= p.p90);
  }
});

test("card view: on final, taxiing, parked; and the board hides private planes from visitors, not from the owner", () => {
  const tr = new ArrivalTracker(KCLT), all = fly("01L", B9);
  for (const f of all.slice(0, 5)) tr.push(f);
  let v = landingView(tr, base.hex, all[4].t);
  assert.equal(v?.state, "on_final"); assert.equal(v?.runway, "01L"); assert.equal(v?.down_expected, true); assert.ok(Math.abs((v?.down_at ?? 0) - T0) < 20_000);
  for (const f of all.slice(5, 9)) tr.push(f);
  v = landingView(tr, base.hex, all[8].t);
  assert.equal(v?.state, "taxiing"); assert.equal(v?.strip, "far runway, by I-485"); assert.equal(v?.estimate?.to, "side");
  assert.ok(v?.line && Math.abs(v.line[0][1] - end("01L").lat) < 1e-6 && Math.abs(v.line[1][1] - end("19R").lat) < 1e-6, "the landing end comes first");
  for (const f of all.slice(9)) tr.push(f);
  for (const f of fly("36", [35.2103, -80.9319], { taxiMin: 3, start: T0 + 3600_000, who: { hex: "aae267", reg: "N800FN", callsign: "N800FN", type: "C68A" } })) tr.push(f);
  const now = T0 + 2 * 3600_000;
  v = landingView(tr, base.hex, now);
  assert.equal(v?.state, "parked"); assert.equal(v?.place, "gate B9"); assert.equal(v?.taxi_min, 7); assert.equal(v?.estimate, null);
  const pub = board(tr, now, false), own = board(tr, now, true);
  assert.deepEqual(pub.recent.map((r) => r.callsign), ["AAL2956"]); assert.equal(pub.private_hidden, 1); assert.equal(pub.landings, 2);
  assert.ok(!JSON.stringify(pub).includes("N800FN"));
  assert.deepEqual(own.recent.map((r) => r.callsign), ["N800FN", "AAL2956"]);
  assert.equal(landingView(tr, "ffffff", now), null);
});

test("log: a landing is written once, read back at the next start, and a cut line is skipped", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "arrivals-"));
  const watch = createGroundWatch({ center: KCLT.center, tz: KCLT.tz, budget: null, lane: null });
  const log = startArrivalLog({ dir, watch, poll: false, now: () => T0 + 3600_000 });
  try {
    await log.ready;
    const fixes = fly("19R", B9);
    for (const f of fixes) {
      log.onBatch({ provider: "adsbfi", origin: "test", fetchedAt: f.t + 1000, upstreamNowMs: f.t + 500, aircraft: [{
        icao24: f.hex.toUpperCase(), callsign: f.callsign ?? "", registration: f.reg, type: f.type, lat: f.lat, lon: f.lon, altitude_m: f.altFt == null ? null : f.altFt / 3.28084,
        on_ground: f.onGround, velocity_ms: Math.round((f.gsKt ?? 0) * 0.5144), heading: f.trk, vertical_rate_ms: f.vsFpm == null ? null : f.vsFpm / 196.85, seen_pos: 0.5 } as never] });
    }
    assert.equal(log.tracker.history().length, 1); assert.equal(log.tracker.history()[0].runway, "19R");
    for (let i = 0; i < 50 && !fs.readdirSync(dir).length; i++) await new Promise((r) => setTimeout(r, 10));
    const fp = path.join(dir, "KCLT-2026-12.jsonl");
    for (let i = 0; i < 50 && !fs.readFileSync(fp, "utf8").endsWith("\n"); i++) await new Promise((r) => setTimeout(r, 10));
    fs.appendFileSync(fp, '{"hex":"a1","run');
    const back = await readLog(dir, "KCLT", T0 + 3600_000);
    assert.equal(back.length, 1); assert.equal(back[0].place, "gate B9");
  } finally { log.stop(); }
});

test("a row without its own time is not used", () => {
  const a = { icao24: "a1b2c3", lat: 35.2, lon: -80.9, altitude_m: null, on_ground: true, velocity_ms: 0, heading: null };
  const b = { provider: "adsbfi", origin: "t", fetchedAt: T0, upstreamNowMs: T0, aircraft: [a] };
  assert.equal(fixOf(b, a), null);
  assert.equal(fixOf(b, { ...a, seen_pos: 4 } as never)?.t, T0 - 4000);
});

// ── the feed (cltGround.ts) ──
const disc = (o: object) => ({ provider: "adsbfi", origin: "viewport", aircraft: [], fetchedAt: T0, disc: { ...KCLT.center, radiusNm: 25 }, ...o });
function rig(o: { now?: number; status?: number; reserve?: number | null; held?: number } = {}) {
  const asked: string[] = [], callers: string[] = [], published: unknown[] = [];
  let t = o.now ?? T0;
  const w = createGroundWatch({
    center: KCLT.center, tz: KCLT.tz, env: {}, now: () => t, sleep: async () => {}, publish: (b) => { published.push(b); },
    fetchImpl: (async (u: string) => { asked.push(u); const s = o.status ?? 200; return { ok: s === 200, status: s, headers: { get: () => null }, json: async () => ({ now: t / 1000, ac: [{ hex: "a1b2c3", lat: 35.21, lon: -80.94, alt_baro: "ground", gs: 0, seen_pos: 1 }] }) }; }) as never,
    budget: { reserve: (_n: number, c: string) => { callers.push(`turn ${c}`); return o.reserve === undefined ? 0 : o.reserve; } } as never,
    lane: { heldUntil: () => o.held ?? 0, send: async (c: string, f: () => Promise<unknown>) => { callers.push(`lane ${c}`); return { sent: true, res: await f() }; } } as never,
  });
  return { w, asked, callers, published, set: (x: number) => { t = x; } };
}
test("feed: one small area, through adsb.fi's shared turn and lane, published on the bus", async () => {
  const r = rig();
  assert.equal(await r.w.round(), "ok");
  assert.equal(r.asked.length, 1); assert.match(r.asked[0], /^https:\/\/opendata\.adsb\.fi\/api\/v3\/lat\/35\.214\/lon\/-80\.950\/dist\/10$/);
  assert.deepEqual(r.callers, ["turn clt-ground", "lane clt-ground"]); assert.equal(r.published.length, 1);
});
test("feed: skips without asking at night, with no turn, while the lane is held, and when another path just brought CLT", async () => {
  const night = rig({ now: Date.UTC(2026, 11, 28, 8, 0, 0) }); assert.equal(await night.w.round(), "hours");
  const noTurn = rig({ reserve: null }); assert.equal(await noTurn.w.round(), "turn");
  const held = rig({ held: T0 + 1 }); assert.equal(await held.w.round(), "turn");
  const fresh = rig(); fresh.w.onBatch(disc({ fetchedAt: T0 - GROUND_POLL_MS + 1000 }) as never); assert.equal(await fresh.w.round(), "fresh");
  for (const r of [night, noTurn, held, fresh]) assert.equal(r.asked.length, 0);
  fresh.set(T0 + GROUND_POLL_MS); assert.equal(await fresh.w.round(), "ok");
  assert.equal(coversAirport(disc({ provider: "adsblol" }) as never, KCLT.center), false, "adsb.lol does not hear the gates");
  assert.equal(coversAirport(disc({ disc: { lat: 35.9, lon: -80.95, radiusNm: 25 } }) as never, KCLT.center), false);
});
test("feed: a refusal is counted, not retried; the off switch and commercial mode stop it", async () => {
  const r = rig({ status: 429 }); assert.equal(await r.w.round(), "failed"); assert.equal(r.asked.length, 1); assert.equal(r.w.status().failed, 1);
  assert.equal(groundOffReason({}), null);
  assert.equal(groundOffReason({ CLT_GROUND_ENABLED: "0" }), "CLT_GROUND_ENABLED=0");
  assert.match(groundOffReason({ AIRCRAFT_MODE: "commercial" }) ?? "", /non-commercial/);
});

test("the routes: a visitor's airport list and plane answer leave out private, charter and company landings; the owner gets them", async () => {
  const tr = new ArrivalTracker(KCLT), now = Date.now(), start = now - 40 * 60_000;
  const who = [{ hex: "a00001", reg: "N1AA", callsign: "AAL2956", type: "A321" }, { hex: "a00002", reg: "N22PV", callsign: "N22PV", type: "C68A" }, { hex: "a00003", reg: "N33QS", callsign: "EJA846", type: "E55P" }, { hex: "a00004", reg: "N44CO", callsign: null, type: "GLF6" }];
  for (const w of who) for (const f of fly("36", B9, { taxiMin: 3, start, who: w as never })) tr.push(f);
  const app = express(); registerArrivalRoutes(app, { tracker: tr, watch: { status: () => ({}) } } as never);
  const srv = app.listen(0); await new Promise((r) => srv.once("listening", r));
  try {
    const url = `http://127.0.0.1:${(srv.address() as { port: number }).port}/api/data`;
    const r = await fetch(`${url}/airport-arrivals/kclt`), text = await r.text(), j = JSON.parse(text);
    assert.deepEqual([...j.recent, ...j.taxiing].map((x: { callsign: string }) => x.callsign), ["AAL2956"]); assert.equal(j.private_hidden, 3); assert.equal(j.landings, 4);
    for (const w of who.slice(1)) for (const v of [w.hex, w.reg]) assert.ok(!text.includes(v), `${v} is not in a visitor's list`);
    for (const w of who) assert.equal((await (await fetch(`${url}/aircraft/landing/${w.hex}`)).json()).landing != null, w.callsign === "AAL2956", w.reg);
    assert.equal(board(tr, now, true).recent.length, 4);
  } finally { srv.close(); }
});

test("a plane heard last on short final keeps its runway until it is heard on the ground, and no longer than a minute past its time", () => {
  const tr = new ArrivalTracker(KCLT), all = fly("01L", B9); let last = all[0];
  for (const f of all) { if (f.onGround) break; tr.push(f); last = f; }
  const fin = tr.onFinal(base.hex, last.t); assert.ok(fin);
  assert.equal(landingView(tr, base.hex, Math.max(fin.lands_at, last.t) + 55_000)?.runway, "01L");
  assert.equal(landingView(tr, base.hex, Math.max(fin.lands_at, last.t) + 61_000), null);
});
