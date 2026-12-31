// The Sun's facts: NOAA's lists read right, groups where they really are, the replay in order and at the pace it says.
import test from "node:test";
import assert from "node:assert/strict";
import {
  FlareShow, MAX_REGIONS, MAX_SPOTS, STAND_INS, SUN_SPEEDUP, driftDegPerDay, flareLight, flareNow, flareSize, flareWm2, noaaMs, parseFlares, parseRegions, regionLon, regionShape,
  standInFlares, strandsOf, subEarthLon,
} from "./sunModel.ts";

const DAY = 86_400_000, NOW = Date.parse("2026-12-30T03:00:00Z");
const off = (a: number, b: number): number => Math.abs(((a - b + 540) % 360) - 180);
// as NOAA wrote them on Dec 29, 2026
const row = (region: number, latitude: number, longitude: number, area: number | null, number_spots: number | null, mag_class: string | null, observed_date = "2026-12-29") => ({ region, latitude, longitude, area, number_spots, mag_class, extent: 2, observed_date });
const LIST = [row(4594, 13, -102, null, null, null), row(4600, 7, 32, 90, 1, "A"), row(4600, 7, 45, 100, 1, "A", "2026-12-28"), row(4598, 17, -24, 30, 4, "B"), row(4590, 14, -80, 420, 22, "BGD", "2026-12-24"), row(4585, 5, 10, 60, 2, "B", "2026-12-20"), row(4500, 5, -80, 60, 2, "B", "2026-11-20")];
const xra = (region: number | null, a: string, m: string, e: string, c: string, sat = "G19") => ({ type: "XRA", observatory: sat, region, begin_datetime: `2026-12-${a}:00`, max_datetime: `2026-12-${m}:00`, end_datetime: `2026-12-${e}:00`, particulars1: c });

test("the side facing Earth is the one the almanac gives (Meeus, Astronomical Algorithms, example 29.a: 1992 Oct 13, 238.63)", () => {
  assert.ok(off(subEarthLon(Date.UTC(1992, 9, 13)), 238.63) < 0.4, String(subEarthLon(Date.UTC(1992, 9, 13))));
});

test("a group east on the disc stands behind the middle in the way the Sun turns, and reaches it days later", () => {
  const r = parseRegions(LIST, subEarthLon).find((x) => x.id === 4600)!;
  assert.equal(r.area, 90, "the newest look counts");
  const middle = (ms: number): number => ((regionLon(r, ms) - subEarthLon(ms) + 540) % 360) - 180;
  assert.ok(Math.abs(middle(r.atMs) + 32) < 0.2, `32 east, got ${middle(r.atMs)}`);
  const later = r.atMs + (32 / 13.3) * DAY;
  assert.ok(Math.abs(middle(later)) < 1.5, `in the middle after two and a half days, got ${middle(later)}`);
});

test("groups that turned away stay on the far side for two weeks; ones that faded or are long gone do not", () => {
  const list = parseRegions(LIST, subEarthLon), ids = list.map((r) => r.id);
  assert.deepEqual(ids.sort(), [4590, 4598, 4600]);
  assert.equal(list.find((r) => r.id === 4590)!.facing, false);
  assert.ok(list.find((r) => r.id === 4590)!.complex);
});

test("a list that is empty, broken or not a list gives nothing and does not throw", () => {
  for (const j of [null, undefined, {}, [], [null, 3, "x"], [{ region: "x" }], [{ region: 1, observed_date: "?" }]]) assert.deepEqual(parseRegions(j, subEarthLon), []);
  assert.deepEqual(parseFlares(null, "x"), []);
  assert.equal(flareNow({}, NOW), null);
});

test("each flare once, though two satellites report it and a second list repeats it; its group is kept", () => {
  const f = parseFlares(
    [xra(4600, "28T10:00", "28T10:12", "28T10:30", "M1.2"), xra(null, "28T10:01", "28T10:12", "28T10:31", "M1.2", "G18"), { type: "FLA" }, xra(4598, "28T20:00", "28T20:09", "28T20:20", "C2.1")],
    [{ begin_time: "2026-12-28T10:00:00Z", max_time: "2026-12-28T10:13:00Z", end_time: "2026-12-28T10:30:00Z", max_class: "M1.2" }, { begin_time: "2026-12-30T01:00:00Z", max_time: "2026-12-30T01:08:00Z", end_time: null, max_class: "C1.0" }],
  );
  assert.deepEqual(f.map((x) => [x.label, x.region]), [["M1.2", 4600], ["C2.1", 4598], ["C1.0", 0]]);
  assert.ok(f.every((x) => x.endMs > x.maxMs && x.maxMs >= x.beginMs));
  assert.equal(noaaMs("2026-12-28T10:12:00"), Date.UTC(2026, 11, 28, 10, 12), "NOAA's times are UTC with or without the letter");
});

test("strength: NOAA's scale, and a stronger flare is drawn bigger", () => {
  assert.ok(Math.abs(flareWm2("M1.2") - 1.2e-5) < 1e-12);
  assert.equal(flareWm2("3B"), 0);
  const s = ["B5.0", "C1.0", "C9.0", "M5.0", "X1.0", "X20"].map((c) => flareSize(flareWm2(c)));
  assert.ok(s.every((v, i) => v > 0 && v <= 1 && (i === 0 || v >= s[i - 1])));
});

test("going on now: a flare that peaked minutes ago; not an old one, nor a faint one", () => {
  const at = (max: number, c = "M2.0", end: string | null = null) => [{ begin_time: new Date(max - 6e5).toISOString(), max_time: new Date(max).toISOString(), end_time: end, max_class: c }];
  assert.equal(flareNow(at(NOW - 5 * 60_000), NOW)?.label, "M2.0");
  assert.equal(flareNow(at(NOW - 40 * 60_000), NOW), null);
  assert.equal(flareNow(at(NOW - 5 * 60_000, "B3.0"), NOW), null);
  assert.equal(flareNow(at(NOW - 5 * 60_000, "M2.0", new Date(NOW - 60_000).toISOString()), NOW), null);
});

test("the replay: oldest first, one at a time, round again, each about as much faster as the card says", () => {
  const regions = parseRegions(LIST, subEarthLon);
  const flares = parseFlares([xra(4600, "28T10:00", "28T10:12", "28T10:20", "M1.2"), xra(4598, "28T20:00", "28T20:09", "28T20:18", "C2.1"), xra(9999, "29T20:00", "29T20:09", "29T20:18", "C2.1"), xra(4600, "29T04:00", "29T04:08", "29T04:20", "C5.0"), xra(4600, "29T09:00", "29T09:08", "29T09:20", "C5.5")], []);
  const show = new FlareShow(flares, regions, NOW);
  assert.equal(show.count, 4, "one whose group is on no list has no place, so it is not shown");
  assert.equal(show.biggest?.label, "M1.2");
  const seen: string[] = [];
  let last = "", from = 0;
  const long: number[] = [];
  for (let t = 0; t < 120; t += 0.05) {
    const p = show.at(t), id = p ? p.flare.label : "";
    if (id !== last) { if (last) long.push(t - from); if (id) { seen.push(id); from = t; assert.ok(p!.at < 0.02); } last = id; }
    if (p) { assert.ok(p.at >= 0 && p.at < 1); assert.equal(regions[p.region].id, p.flare.region); }
  }
  assert.deepEqual(seen.slice(0, 5), ["M1.2", "C2.1", "C5.0", "C5.5", "M1.2"]);
  assert.ok(long.every((s) => Math.abs((20 * 60) / s / SUN_SPEEDUP - 1) < 0.15 || Math.abs((18 * 60) / s / SUN_SPEEDUP - 1) < 0.15), long.join(" "));
  assert.equal(new FlareShow([], regions, NOW).at(5), null);
  const now = { ...flares[0], region: 0, label: "X1.0" };
  assert.equal(new FlareShow(flares, regions, NOW, now).at(3)?.now, true);
});

test("a flare comes up fast, goes down slowly, and starts and ends at nothing: no pop", () => {
  assert.equal(flareLight(0), 0);
  assert.ok(flareLight(0.9999) < 1e-3);
  let top = 0, at = 0;
  for (let i = 0; i <= 1000; i++) { const v = flareLight(i / 1000); assert.ok(Math.abs(v - flareLight(Math.max(0, i - 1) / 1000)) < 0.02); if (v > top) { top = v; at = i / 1000; } }
  assert.ok(at > 0.1 && at < 0.25 && top > 0.95);
});

test("what is drawn from a group: spots add up to NOAA's area, feet stand on the surface, the same every time", () => {
  for (const [i, r] of [...parseRegions(LIST, subEarthLon), ...STAND_INS].entries()) {
    const s = regionShape(r, i, NOW), hemisphere = s.spots.reduce((a, p) => a + (p.r * p.r) / 2, 0);
    assert.ok(Math.abs(hemisphere * 1e6 - r.area) < 0.01 * r.area + 1e-6, `${r.id}`);
    assert.ok(s.spots.length <= MAX_SPOTS && s.half > 0.01 && s.half < 0.14);
    const a = strandsOf(s, i, r.id), b = strandsOf(s, i, r.id);
    assert.deepEqual(a, b);
    for (const x of a) assert.ok(Math.abs(Math.hypot(x.a.x, x.a.y, x.a.z) - 1) < 1e-9 && x.width > 0 && x.high > 0 && Object.values(x.b).every(Number.isFinite));
  }
  assert.ok(STAND_INS.length <= MAX_REGIONS);
});

test("made-up flares have groups to stand on and claim no strength", () => {
  const show = new FlareShow(standInFlares(NOW), STAND_INS, NOW);
  assert.equal(show.count, 5);
  assert.equal(show.at(5)!.flare.label, "");
});

test("the middle turns faster than the poles", () => {
  assert.ok(driftDegPerDay(0) > 0.4 && driftDegPerDay(60) < -1);
});
