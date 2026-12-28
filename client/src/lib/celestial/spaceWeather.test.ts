// The Sun's weather in the space view: the geometry has to be right (a cloud on
// the wrong side of the Sun is a wrong claim about whether Earth is hit), and the
// words must never say more than the sources do.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  FRONT_MAX_AU, MAX_CLOUDS, MAX_FRONTS, cloudsOf, PUFFS, SUN_R_M, arrivalMs, asSpaceWeather, carringtonDir, createSpaceWeatherLayer, earthPos, frontRadiusM, frontsAt,
  gScale, getSpaceWeatherLayers, kpAt, magnetopause, parseSunPlace, puffs, regionsAt, setSpaceWeatherLayer, spaceWeatherLines, speedColor, spiralAngleDeg,
  stonyhurstAxes, stonyhurstDir, subscribeSpaceWeatherLayers, type Cme, type DrawEnv, type SunRegion, type Vec3,
} from "./spaceWeather";

import { AU_M as AU } from "./solarSystem";

const T = Date.parse("2026-12-27T20:30:00Z"), H = 3_600_000;
const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const len = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);
const cme = (o: Partial<Cme> = {}): Cme => ({ id: "c", start: new Date(T - 24 * H).toISOString(), at21_5: new Date(T - 21 * H).toISOString(), lat: 0, lon: 0, halfAngle: 30, speedKms: 800, nasa: null, ...o } as Cme);
const spot = (o: Partial<SunRegion> = {}): SunRegion => ({ region: 4598, date: "2026-12-27", lat: 17, carrLon: 210, where: "N17E04", area: 100, spots: 5, mProb: 5, xProb: 1, ...o });

test("Stonyhurst zero faces Earth, and WEST is the side the Sun turns toward", () => {
  const e = earthPos(T), ed = { x: e.x / len(e), y: e.y / len(e), z: e.z / len(e) }, ax = stonyhurstAxes(T);
  assert.ok(len(e) / AU > 0.98 && len(e) / AU < 1.0, "Earth is just inside 1 AU in late December");
  // Earth may stand up to 7.25 degrees off the Sun's equator, never more
  assert.ok(Math.abs(Math.asin(dot(ed, ax.z)) * 57.2958) < 7.3);
  assert.ok(dot(ax.x, ed) > 0.99);
  // west = ahead along Earth's own motion: planets go round the way the Sun turns
  const later = earthPos(T + 24 * H), motion = { x: later.x - e.x, y: later.y - e.y, z: later.z - e.z };
  assert.ok(dot(stonyhurstDir(0, 90, T), motion) > 0, "W90 must lead Earth, not trail it");
  assert.ok(dot(cross(ax.x, ax.y), ax.z) > 0.999);
});

test("NOAA's two ways of placing one spot group agree (region 4598, N17E04, Carrington 210, Dec 27)", () => {
  const p = parseSunPlace("N17E04")!;
  assert.deepEqual(p, { lat: 17, lonWest: -4 });
  assert.equal(parseSunPlace("S08W61")!.lonWest, 61);
  assert.equal(parseSunPlace("somewhere"), null);
  const t = Date.parse("2026-12-28T00:00:00Z"); // NOAA gives places for the END of the observed day
  const off = Math.acos(dot(stonyhurstDir(p.lat, p.lonWest, t), carringtonDir(17, 210, t))) * 57.2958;
  assert.ok(off < 1.5, `the two places are ${off.toFixed(1)} degrees apart`);
});

test("an eruption moves out, a fast one is slowed by the wind and a slow one is carried by it", () => {
  const fast = cme({ speedKms: 2000 }), slow = cme({ speedKms: 300 });
  const at = (c: Cme, h: number): number => frontRadiusM(c, Date.parse(c.at21_5) + h * H, 450);
  assert.ok(Math.abs(at(fast, 0) / SUN_R_M - 21.5) < 0.01, "NASA's clock starts at 21.5 solar radii");
  assert.ok(at(fast, 24) < 21.5 * SUN_R_M + 2_000_000 * 24 * 3600, "slower than no drag");
  assert.ok(at(slow, 72) > 21.5 * SUN_R_M + 300_000 * 72 * 3600, "faster than no drag");
  for (const c of [fast, slow]) for (let h = 1; h < 100; h++) assert.ok(at(c, h) > at(c, h - 1));
  const t = arrivalMs(fast, AU, 450)!;
  assert.ok(Math.abs(frontRadiusM(fast, t, 450) / AU - 1) < 0.005, "arrival and radius must be the same model");
});

test("only an eruption whose width covers Earth may touch it, and NASA's own arrival wins over ours", () => {
  const [to] = frontsAt([cme()], T, 450);
  assert.equal(to.towardEarth, true); assert.equal(to.earthAtBy, "estimate");
  const [away] = frontsAt([cme({ lon: 180 })], T, 450);
  assert.ok(away.offEarthDeg > 170); assert.equal(away.earthAt, null); assert.equal(away.earthAtBy, null);
  const nasa = new Date(T + 30 * H).toISOString();
  const [n] = frontsAt([cme({ nasa: { earthAt: nasa } as any })], T, 450);
  assert.equal(n.earthAt, Date.parse(nasa)); assert.equal(n.earthAtBy, "NASA");
  assert.equal(frontsAt([cme({ start: new Date(T + H).toISOString() })], T, 450).length, 0, "nothing before it left");
  assert.equal(frontsAt([cme({ start: new Date(T - 40 * 24 * H).toISOString(), at21_5: new Date(T - 40 * 24 * H).toISOString() })], T, 450).length, 0, `gone past ${FRONT_MAX_AU} AU`);
});

test("the words count every eruption, though only the first ones are drawn", () => {
  const many = Array.from({ length: MAX_FRONTS + 6 }, (_, i) => cme({ id: `c${i}`, lon: 180 }));
  assert.equal(frontsAt(many, T, 450).length, MAX_FRONTS);
  const c = cloudsOf(frontsAt(many, T, 450));
  assert.ok(c.length <= MAX_CLOUDS && c.length > 0, "a busy week must not hide the planets");
  const d = asSpaceWeather({ cmes: many, at: { cmes: T } }, null);
  assert.match(spaceWeatherLines(d, T, String).storms, new RegExp(`^${MAX_FRONTS + 6} eruptions on the way out, none aimed at Earth`));
});

test("the wind spiral trails the turning Sun: Earth's line starts about 60 degrees west", () => {
  const foot = -spiralAngleDeg(0, AU, 400);
  assert.ok(foot > 50 && foot < 68, `${foot.toFixed(1)}`);
  assert.ok(-spiralAngleDeg(0, AU, 800) < foot / 1.8, "faster wind, straighter line");
});

test("the shield is pushed in by faster wind and southward field; Kp and G follow NOAA's scale", () => {
  const calm = magnetopause(400, 0), storm = magnetopause(800, -15);
  assert.ok(calm.r0 > 9.5 && calm.r0 < 12, `${calm.r0}`); assert.ok(storm.r0 < calm.r0);
  assert.deepEqual([3.67, 4.33, 4.67, 5, 6, 7, 8, 9].map(gScale), [0, 0, 1, 1, 2, 3, 4, 5]);
  const rows = [{ t: T - 5 * H, kp: 2 }, { t: T - 2 * H, kp: 5 }];
  assert.equal(kpAt(rows, T), 5); assert.equal(kpAt(rows, T - 3 * H), 2); assert.equal(kpAt([], T), null);
});

test("sunspot regions are shown only around the day NOAA mapped them", () => {
  assert.equal(regionsAt([spot()], T).length, 1);
  assert.equal(regionsAt([spot()], T - 9 * 24 * H).length, 0);
});

test("the words never claim what was not read, and never say a storm that is not there", () => {
  const none = spaceWeatherLines(asSpaceWeather(null, null), T, String);
  assert.match(none.storms, /not been read yet.*Kp not read/); assert.match(none.radiation, /not read/); assert.match(none.wind, /not read; drawn for a typical/); assert.match(none.flares, /not read/);
  for (const s of Object.values(none)) assert.doesNotMatch(s, /NaN|undefined|null|—|–/);
  const quiet = spaceWeatherLines(asSpaceWeather({ cmes: [], flares: [], regions: [spot()], at: { cmes: T } }, null), T, String);
  assert.match(quiet.storms, /^no eruption on its way out/); assert.match(quiet.flares, /1 sunspot region;/);
});

test("the specks are the same every time, so a cloud never flickers", () => {
  assert.equal(puffs("a").length, PUFFS * 5);
  assert.deepEqual(puffs("a"), puffs("a")); assert.notDeepEqual(puffs("a"), puffs("b"));
  assert.notDeepEqual(speedColor(300), speedColor(2000));
});

test("each switch turns off its own drawing, tells the panel, and all four off draw nothing", () => {
  let calls = 0;
  const ctx = new Proxy({} as any, {
    get: (t, k) => (k in t ? t[k] : k === "measureText" ? (s: string) => ({ width: s.length * 7 }) : k === "createRadialGradient" ? () => ({ addColorStop() {} }) : () => { calls++; }),
    set: (t, k, v) => { t[k] = v; return true; },
  });
  const layer = createSpaceWeatherLayer(() => ({ width: 0, height: 0, getContext: () => ctx }) as any);
  const e = earthPos(T);
  const env: DrawEnv = {
    ctx, w: 1400, h: 850, timeMs: T, k: 1000, compress: (r) => r,
    project: (p) => ({ x: 700 + (p.x / AU) * 200, y: 425 - (p.y / AU) * 200, depth: 5 * AU }),
    basis: { f: { x: 0, y: 0, z: -1 }, r: { x: 1, y: 0, z: 0 }, u: { x: 0, y: 1, z: 0 } },
    sun: { x: 700, y: 425, discPx: 60, behind: false }, earth: { pos: e, x: 700, y: 625, discPx: 4, behind: false }, labels: true,
  } as DrawEnv;
  const paint = () => { calls = 0; layer.drawUnder(env); layer.drawOver(env); layer.drawLabels(env, []); return layer.state(); };
  paint(); assert.equal(calls, 0, "no data, no drawing");
  layer.set(asSpaceWeather({ cmes: [cme()], flares: [], regions: [spot({ carrLon: 210 })], at: { cmes: T } }, null));
  const all = paint();
  assert.equal(all.fronts, 1); assert.ok(all.magnetosphere && all.radiationPath && all.windArms > 0 && calls > 0);
  // Earth's own name sits on a cloud headed for Earth: the eruption's name moves to a free line, it is not dropped
  assert.equal(all.labels.length, 1);
  layer.drawUnder(env); layer.drawLabels(env, [{ x: 0, y: 409, w: 1400, h: 32 }]); assert.equal(layer.state().labels.length, 1);
  layer.drawUnder(env); layer.drawLabels(env, [{ x: 0, y: 0, w: 1400, h: 850 }]); assert.equal(layer.state().labels.length, 0, "no room, no name");
  let told = 0; const off = subscribeSpaceWeatherLayers(() => { told++; });
  setSpaceWeatherLayer("wind", false); assert.equal(paint().windArms, 0); assert.equal(layer.state().fronts, 1);
  setSpaceWeatherLayer("storms", false); assert.equal(paint().fronts, 0); assert.equal(layer.state().magnetosphere, false);
  setSpaceWeatherLayer("radiation", false); setSpaceWeatherLayer("flares", false);
  paint(); assert.equal(calls, 0, "all four off must cost nothing");
  assert.equal(told, 4); off();
  for (const k of ["flares", "radiation", "storms", "wind"] as const) setSpaceWeatherLayer(k, true);
  assert.equal(told, 4, "an unsubscribed listener hears nothing"); assert.equal(getSpaceWeatherLayers().wind, true);
  layer.dispose(); assert.equal(layer.data(), null);
});
