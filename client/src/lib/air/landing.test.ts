// The words and the picture's geometry for landings at a timed airport (landing.ts, airportArrivals.ts).
// Run: npx tsx --test client/src/lib/air/landing.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { agoWords, landingLines, parseLanding } from "./landing";
import { byDirection, fieldFit, headline, niceMax, parseBoard, shown, type ArrivalsBoard } from "./airportArrivals";

const T = 1_798_480_000_000, clock = (ms: number) => `T${(ms - T) / 60_000 >= 0 ? "+" : ""}${Math.round((ms - T) / 60_000)}`;
const est = { to: "side", words: "Terminal side", at: T + 7 * 60_000, early: T + 6 * 60_000, late: T + 9 * 60_000, basis: "204 recorded landings on 01L" };
const raw = { airport: "KCLT", state: "taxiing", runway: "01L", strip: "far runway, by I-485", down_at: T, parked_at: null, place: null, taxi_min: null, estimate: est, honesty: "h" };

test("a landed plane: runway, how long ago, and a countdown that is always 'about', with its time and range", () => {
  const l = parseLanding(raw); assert.ok(l);
  const s = landingLines(l, T + 4 * 60_000, clock);
  assert.equal(s.landed, "Landed T+0 on runway 01L, 4 min ago");
  assert.equal(s.arrival, "Terminal side in about 3 min"); assert.equal(s.estimated, true);
  assert.equal(s.detail, "About T+7. Far runway, by I-485. Usually 6 to 9 min, from 204 recorded landings on 01L");
  assert.equal(landingLines(l, T + 12 * 60_000, clock).arrival, "Terminal side any minute");
  // there already, with no gate time to give yet
  const side = parseLanding({ ...raw, on_side: true, estimate: null }); assert.ok(side);
  assert.deepEqual([landingLines(side, T, clock).arrival, landingLines(side, T, clock).estimated], ["On the terminal side, taxiing to its gate", false]);
});
test("on final it has not landed yet; parked is a fact, not an estimate", () => {
  const f = parseLanding({ ...raw, state: "on_final", down_at: T + 3 * 60_000 }); assert.ok(f);
  assert.equal(landingLines(f, T, clock).landed, "Lining up for runway 01L, down T+3");
  const p = parseLanding({ ...raw, state: "parked", parked_at: T + 8 * 60_000, place: "gate B9", taxi_min: 8, estimate: null }); assert.ok(p);
  assert.deepEqual(landingLines(p, T + 60 * 60_000, clock), { landed: "Landed T+0 on runway 01L", arrival: "At gate B9 since T+8", estimated: false, detail: "8 min taxi. Far runway, by I-485" });
  const r = parseLanding({ ...raw, state: "parked", parked_at: T + 3 * 60_000, place: "north hangar ramp", estimate: null }); assert.ok(r);
  assert.equal(landingLines(r, T, clock).arrival, "On the north hangar ramp since T+3");
});
test("a private plane's usual ramp is said without a time; an airline's concourse goes beside the countdown", () => {
  const jet = parseLanding({ ...raw, usual: "north hangar ramp", estimate: null }); assert.ok(jet);
  assert.deepEqual(landingLines(jet, T + 60_000, clock), { landed: "Landed T+0 on runway 01L, 1 min ago", arrival: "Usual spot: north hangar ramp", estimated: false, detail: "Far runway, by I-485" });
  // the hangars are not at the terminal, so being between the runways says nothing about a gate
  assert.equal(landingLines({ ...jet, on_side: true }, T, clock).arrival, "Usual spot: north hangar ramp");
  const air = parseLanding({ ...raw, usual: "Concourse C" }); assert.ok(air);
  assert.match(landingLines(air, T, clock).detail ?? "", /^About T\+7\. Usual spot: Concourse C\. Far runway/);
  const timed = parseLanding({ ...raw, usual: "north hangar ramp", estimate: { ...est, to: "ramp", words: "On the ramp" } }); assert.ok(timed);
  assert.ok(!landingLines(timed, T, clock).detail?.includes("Usual spot"));
});
test("no estimate means no arrival line, and an answer in another form is nothing", () => {
  const l = parseLanding({ ...raw, estimate: null }); assert.ok(l); assert.equal(landingLines(l, T, clock).arrival, null);
  for (const bad of [null, undefined, "x", {}, { ...raw, state: "?" }, { ...raw, down_at: "soon" }]) assert.equal(parseLanding(bad), null);
  assert.equal(agoWords(20_000), "just now"); assert.equal(agoWords(75 * 60_000), "1 h 15 min ago");
});

const sp = (p50: number, n = 200) => ({ n, p10: p50 - 1, p25: p50 - 0.5, p50, p75: p50 + 0.5, p90: p50 + 1 });
const b = {
  airport: "KCLT", name: "Charlotte Douglas", at: T, strips: [{ key: "far", name: "far runway", ends: ["01L", "19R"] }, { key: "near", name: "east runway", ends: ["18", "36"] }],
  runways: [{ id: "01L", lat: 35.2006, lon: -80.9653, heading: 356, length_m: 2743 }, { id: "19R", lat: 35.2253, lon: -80.9674, heading: 176, length_m: 2743 }, { id: "36", lat: 35.201, lon: -80.9341, heading: 356, length_m: 2644 }, { id: "18", lat: 35.2247, lon: -80.9362, heading: 176, length_m: 2644 }],
  taxi: [{ runway: "36", strip: "near", landings: 3, gate: sp(4, 5), ramp: null, side: sp(1.5) }, { runway: "01L", strip: "far", landings: 30, gate: sp(11, 24), ramp: null, side: sp(6.6) }, { runway: "18", strip: "near", landings: 0, gate: null, ramp: null, side: sp(3) }, { runway: "19R", strip: "far", landings: 0, gate: null, ramp: null, side: null }],
  min_own: 20, prior: null, since: null, landings: 0, landings_24h: 0, landing_now: [], taxiing: [], recent: [], private_hidden: 0, honesty: "",
} as ArrivalsBoard;

test("plot rows: the gate time only once there are enough, by direction, longest first", () => {
  assert.equal(shown(b.taxi[0], 20)?.to, "side"); assert.equal(shown(b.taxi[1], 20)?.to, "gate"); assert.equal(shown(b.taxi[3], 20), null);
  const g = byDirection(b);
  assert.deepEqual(g.map((x) => [x.words, x.rows.map((r) => r.row.runway)]), [["Landing north", ["01L", "36"]], ["Landing south", ["18"]]]);
  assert.equal(niceMax(9.4), 10); assert.equal(niceMax(61), 90);
});
test("the field is drawn north up, west to the left, in true proportion", () => {
  const f = fieldFit(b, 324, 34), [x1, y1] = f.at(35.2006, -80.9653), [x2, y2] = f.at(35.2253, -80.9674), [x3] = f.at(35.201, -80.9341);
  assert.ok(y2 < y1 && x1 < x3 && x2 < x1); assert.ok(Math.abs(Math.hypot(x2 - x1, y2 - y1) / (x3 - x1) - 2743 / 2835) < 0.02);
  assert.equal(parseBoard({ airport: "KCLT" }), null); assert.equal(parseBoard(b), b);
});
test("the airport row stays out of sight until a landing is heard, and a silent feed is not an empty runway", () => {
  const b = { landings: 0, landings_24h: 0, landing_now: [], recent: [], feed: { enabled: true, off_reason: null, last_ok_at: T } } as unknown as ArrivalsBoard, ago = (ms: number) => `${ms / 60_000} min ago`;
  assert.equal(headline(b, T, ago), null);
  const some = { ...b, landings: 5, landings_24h: 2, recent: [{ down_at: T - 70 * 60_000 }] } as unknown as ArrivalsBoard;
  assert.equal(headline(some, T, ago), "No landing in the last hour");
  assert.equal(headline(some, T + 11 * 60_000, ago), "Last landing heard 81 min ago");
  assert.equal(headline({ ...some, landing_now: [{ runway: "01L", n: 2 }, { runway: "36", n: 1 }] }, T, ago), "Landing now on 01L and 36");
});
