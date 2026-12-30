// The craft far from Earth: JPL's rows give the place back, the axes are turned to the frame's, the card says how far,
// how long a signal takes and how old the position is, and a craft without a position for the moment is not drawn.
import test from "node:test";
import assert from "node:assert/strict";
import { CRAFT_ORBITS, HORIZONS_CENTER, between, thinTrack, trackTo, type CraftTrack, type DeepSpaceAnswer } from "../../../../shared/deepSpace.ts";
import { CRAFT_FACTS } from "./craftFacts.ts";
import { ageWords, craftBodies, craftCard, craftOffsetM, farWords, layerLine, signalTime, toDateAxes } from "./deepSpace.ts";
import { eclipticOfDateToJ2000LonDeg } from "./solarSystem.ts";
import { LUNAR_SITES } from "./lunarMissions.ts";
import { MOON_IDS } from "./moons.ts";

/** Webb from the middle of the Earth, read from ssd.jpl.nasa.gov on Dec 29, 2026: [days from Dec 29 17:01 TDB, km, km/s]. */
export const WEBB: number[][] = [
  [-20, 270199.7833, 1638007.1417, -356817.4324, -0.01737768, 0.0013744930, -0.0125206317],
  [-10, 249813.5144, 1647188.0887, -351085.9817, -0.03986826, 0.0137719621, 0.0249271101],
  [0, 200756.6987, 1647507.9393, -314794.8373, -0.06696651, -0.0121751645, 0.0592751832],
  [10, 129183.7229, 1636916.7977, -248910.2400, -0.10926942, -0.0113479031, 0.0920943777],
  [20, -3526.2320, 1615239.2796, -158930.1736, -0.19981198, -0.0525086429, 0.1140354269],
];
const T0 = Date.UTC(2026, 11, 29, 16, 59, 51);
const webb = (): CraftTrack => ({ t0: T0, gotAt: T0, rows: WEBB.map(([d, ...r]) => [d * 86400, ...r]) });

const kepler = (a: number, e: number, gm: number, s: number): number[] => {
  const n = Math.sqrt(gm / a ** 3), M = n * s;
  let lo = M - 1.1, hi = M + 1.1;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (m - e * Math.sin(m) < M) lo = m; else hi = m; }
  const E = (lo + hi) / 2;
  const b = a * Math.sqrt(1 - e * e), dE = n / (1 - e * Math.cos(E));
  return [s, a * (Math.cos(E) - e), b * Math.sin(E), 0, -a * Math.sin(E) * dE, b * Math.cos(E) * dE, 0];
};

test("every craft in the list has its card, its body and an id of its own", () => {
  const ids = CRAFT_ORBITS.map((o) => o.id);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(CRAFT_ORBITS.map((o) => o.naif)).size, ids.length);
  assert.deepEqual([...ids].sort(), Object.keys(CRAFT_FACTS).sort());
  // the view picks things by id: a craft may not share one with a landing site or a body
  for (const id of [...LUNAR_SITES.map((s) => s.id), ...MOON_IDS, "sun", "mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus", "neptune"]) assert.ok(!ids.includes(id), id);
  for (const o of CRAFT_ORBITS) assert.ok(HORIZONS_CENTER[o.home]);
  for (const [id, f] of Object.entries(CRAFT_FACTS)) {
    assert.match(f.launched, /^(19[6-9]\d|20[0-2]\d)-\d\d-\d\d$/, id);
    assert.ok(f.state === "working" || f.state === "unsure" || f.since, `${id} says when it stopped`);
    assert.doesNotMatch(f.what, /[—–]/, id);
  }
});

test("between two of JPL's rows the place is right to a few ten thousandths of the distance, also at the fast end of a long loop", () => {
  // Juno's kind of path (32 days, 75,600 km to 8 million km from Jupiter's middle) at the plan's ten minutes
  for (const [a, e, gm, step] of [[4.05e6, 0.981, 1.267e8, 600], [1.6e8 * 0.42, 0.88, 1.327e11, 3 * 3600], [1840, 0.01, 4903, 300], [3640, 0.01, 42828, 300], [2930, 0.1, 22032, 300]]) {
    const T = 2 * Math.PI * Math.sqrt(a ** 3 / gm), rows: number[][] = [], p = [0, 0, 0];
    for (let s = -0.55 * T; s <= 0.55 * T; s += step) rows.push(kepler(a, e, gm, s));
    const thin = thinTrack(rows);
    assert.ok(thin.length < rows.length * 0.7, `${rows.length} rows stay ${thin.length}`);
    if (process.env.SAY) console.log(a, rows.length, "->", thin.length);
    let worst = 0;
    for (let i = 0; i < thin.length - 1; i++) for (const u of [0.25, 0.5, 0.75]) {
      const s = thin[i][0] + u * (thin[i + 1][0] - thin[i][0]), k = kepler(a, e, gm, s);
      between(thin[i], thin[i + 1], s, p);
      worst = Math.max(worst, Math.hypot(p[0] - k[1], p[1] - k[2], p[2] - k[3]) / Math.hypot(k[1], k[2], k[3]));
    }
    if (process.env.SAY) console.log("worst", worst);
    assert.ok(worst < 6e-4, `off by ${worst} of the distance (a ${a} km)`);
  }
});

test("Webb: a row gives back its own place, turned from the axes of 2000 to the ones of the day", () => {
  const p = [0, 0, 0], t = webb();
  craftOffsetM(t, T0, p);
  assert.ok(Math.abs(Math.hypot(...p) / 1000 - Math.hypot(200756.6987, 1647507.9393, 314794.8373)) < 1);
  const lon = (Math.atan2(p[1], p[0]) * 180) / Math.PI, was = (Math.atan2(1647507.9393, 200756.6987) * 180) / Math.PI;
  assert.ok(Math.abs(eclipticOfDateToJ2000LonDeg(lon, T0) - was) < 1e-9);
  assert.ok(lon - was > 0.37 && lon - was < 0.38);
  const v = [1, 0, 0]; toDateAxes(v, 0, T0); assert.ok(v[1] > 0);
  // outside the rows there is no guess: it stays at the end, and the frame is told it is not there
  const end = [0, 0, 0], later = [0, 0, 0];
  craftOffsetM(t, trackTo(t), end); craftOffsetM(t, trackTo(t) + 5 * 86_400_000, later);
  assert.ok(Math.hypot(end[0] - later[0], end[1] - later[1], end[2] - later[2]) < 1e4);
});

test("a craft rides its own body", () => {
  const a: DeepSpaceAnswer = { source: "NASA/JPL Horizons", missing: {}, craft: { webb: webb(), nobody: webb() } };
  const [b, ...rest] = craftBodies(a, (id) => (assert.equal(id, "earth"), { x: 1e11, y: 0, z: 0 }));
  assert.equal(rest.length, 0);
  assert.equal(b.parentId, "earth");
  assert.ok(Math.abs(b.ephemeris(T0).y - 1.6488e9) < 2e6);
  assert.equal(b.craft!.toMs, T0 + 20 * 86_400_000);
});

test("the card: who, how far, how long a signal takes, how old the position is", () => {
  const a: DeepSpaceAnswer = { source: "NASA/JPL Horizons", missing: {}, craft: { webb: webb() } };
  const c = craftCard("webb", a, 1.6893e9, 1.6893e9, T0, T0 + 3 * 3_600_000)!;
  assert.equal(c.title, "James Webb");
  assert.deepEqual(c.stats.map((s) => s.label), ["From Earth", "Signal takes", "State"]);
  assert.equal(c.stats[1].value, "5.6 s");
  assert.ok(c.facts.some((f) => f.label === "Run by" && /NASA/.test(String(f.value))));
  assert.ok(c.technical!.some((f) => f.label === "Fetched" && /3 hours ago/.test(String(f.value))));
  // set the clock past JPL's dates: the card says so and gives no distance
  const late = craftCard("webb", a, 1, 1, T0 + 90 * 86_400_000, T0)!;
  assert.deepEqual(late.stats.map((s) => s.label), ["State"]);
  assert.match(late.body!, /not drawn at the time you have set/);
  assert.equal(craftCard("moon", a, 1, 1, T0), null);
  assert.match(layerLine(a, T0 + 86_400_000 * 3), /^1 craft, positions from NASA\/JPL Horizons, the oldest fetched 3 days ago$/);
  assert.match(layerLine({ source: "", craft: {}, missing: {} }), /not come in yet/);
});

test("figures read as people say them", () => {
  assert.equal(farWords(25.6e9, "imperial"), "15.9 billion mi");
  assert.equal(farWords(1.6893e6, "imperial"), "1,050,000 mi");
  assert.equal(farWords(2.2e8, "metric"), "220.0 million km");
  assert.equal(farWords(1840, "metric"), "1,840 km");
  assert.equal(signalTime(299792.458 * 1.28), "1.3 s");
  assert.equal(signalTime(299792.458 * (8 * 3600 + 52 * 60)), "8 h 52 min");
  assert.equal(signalTime(299792.458 * 86340), "23 h 59 min");
  assert.equal(ageWords(60_000), "1 minute ago");
  assert.equal(ageWords(50 * 3_600_000), "2 days ago");
});
