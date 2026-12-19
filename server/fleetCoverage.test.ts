// fleetCoverage battery (2026-12-18, open_questions (fl1)): the fleet series'
// archive-wide coverage index and its breaks. The fl1 testable form: a
// synthetic archive-wide tripling is found as a break and leaves every owner's
// hours / index flat; an owner's own change survives. Parity with
// scripts/fleet_coverage_check.py (its source) is pinned on a fixed fixture.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { fleetCoverage, findBreaks, mondayOf, COVERAGE, type FleetCoverage, type CoverageUnavailable, type WeeklyOwner } from "./fleetCoverage";
import { installFleetSeries, peekFleetSeries, servedOwners, _resetFleetCache, type OwnerSeries } from "./fleetUtilization";

const AS_OF = Date.parse("2027-01-01T00:00:00Z");
const isOk = (c: FleetCoverage | CoverageUnavailable): c is FleetCoverage => !("unavailable" in c);

function weeksFrom(start: string, n: number): string[] {
  const t0 = Date.parse(start + "T00:00:00Z");
  return Array.from({ length: n }, (_, i) => new Date(t0 + i * 7 * 86400_000).toISOString().slice(0, 10));
}

/** n owners, each at its own level, every week multiplied by cov(i). */
function owners(n: number, weeks: string[], cov: (i: number) => number, own?: (o: number, i: number) => number) {
  return Array.from({ length: n }, (_, o) => ({
    owner: `O${o}`,
    weekly: Object.fromEntries(weeks.map((w, i) => [w, { f: 1, h: +((10 + 3 * o) * cov(i) * (own ? own(o, i) : 1)).toFixed(4) }])),
  }));
}

beforeEach(() => _resetFleetCache());

test("mondayOf: any instant maps to its week's Monday", () => {
  assert.equal(mondayOf(Date.parse("2026-12-18T23:59:00Z")), "2026-12-14"); // a Friday
  assert.equal(mondayOf(Date.parse("2026-12-20T12:00:00Z")), "2026-12-14"); // Sunday
  assert.equal(mondayOf(Date.parse("2026-12-14T00:00:00Z")), "2026-12-14");
});

test("an archive-wide tripling is a break, and hours / index come out flat (fl1)", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const os = owners(12, ws, (i) => (i >= 7 ? 3 : 1));
  const c = fleetCoverage(os, AS_OF);
  assert.ok(isOk(c));
  assert.equal(c.panel_n, 12);
  assert.deepEqual(c.breaks.map((b) => b.first_week_after), [ws[7]]);
  assert.ok(Math.abs(c.breaks[0].ratio - 3) < 1e-3, `ratio ${c.breaks[0].ratio}`);
  assert.equal(c.comparable_from, ws[7]);
  for (const o of os) {
    const norm = ws.map((w) => o.weekly[w].h / c.index[w]);
    const spread = Math.max(...norm) / Math.min(...norm);
    assert.ok(spread < 1.001, `${o.owner} normalized spread ${spread}`);
  }
  assert.match(c.note, /do not compare/);
});

test("an owner's own doubling survives normalization (the panel is not moved by one owner)", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const os = owners(12, ws, (i) => (i >= 7 ? 3 : 1), (o, i) => (o === 0 && i >= 9 ? 2 : 1));
  const c = fleetCoverage(os, AS_OF);
  assert.ok(isOk(c));
  const n = ws.map((w) => os[0].weekly[w].h / c.index[w]);
  assert.ok(Math.abs(n[10] / n[2] - 2) < 0.01, `owner 0 after/before ${n[10] / n[2]}`);
  assert.ok(Math.abs(n[8] / n[2] - 1) < 0.01, "before its own change it reads flat across the archive's break");
});

test("no break: a flat archive says weeks compare", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const c = fleetCoverage(owners(12, ws, (i) => 1 + 0.1 * (i % 3)), AS_OF);
  assert.ok(isOk(c));
  assert.deepEqual(c.breaks, []);
  assert.equal(c.comparable_from, null);
  assert.match(c.note, /no coverage break/);
});

test("a halving is a break too (either direction)", () => {
  const ws = weeksFrom("2026-08-10", 10);
  const c = fleetCoverage(owners(12, ws, (i) => (i >= 5 ? 0.5 : 1)), AS_OF);
  assert.ok(isOk(c));
  assert.equal(c.breaks.length, 1);
  assert.equal(c.breaks[0].first_week_after, ws[5]);
  assert.ok(Math.abs(c.breaks[0].ratio - 0.5) < 1e-3);
});

test("two feed-chain changes are both found (binary segmentation), latest sets comparable_from", () => {
  const ws = weeksFrom("2026-08-10", 16);
  const c = fleetCoverage(owners(12, ws, (i) => (i >= 10 ? 6 : i >= 5 ? 2 : 1)), AS_OF);
  assert.ok(isOk(c));
  assert.deepEqual(c.breaks.map((b) => b.first_week_after), [ws[5], ws[10]]);
  assert.equal(c.comparable_from, ws[10]);
});

test("a shift smaller than SHIFT_FLAG is not a break", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const c = fleetCoverage(owners(12, ws, (i) => (i >= 6 ? COVERAGE.SHIFT_FLAG - 0.1 : 1)), AS_OF);
  assert.ok(isOk(c));
  assert.deepEqual(c.breaks, []);
});

test("the week still in progress at as_of is left out of the fit and named", () => {
  const ws = weeksFrom("2026-10-19", 9); // last = 2026-12-14
  const os = owners(12, ws, () => 1, (_o, i) => (i === 8 ? 0.2 : 1)); // a partial last week reads low
  const c = fleetCoverage(os, Date.parse("2026-12-18T00:00:00Z"));
  assert.ok(isOk(c));
  assert.equal(c.in_progress_week, "2026-12-14");
  assert.ok(!c.weeks.includes("2026-12-14"));
  assert.equal(c.weeks.length, 8);
  assert.ok(c.weeks.every((w) => c.index[w] === 1));
});

test("weeks before START are outside the window", () => {
  const ws = weeksFrom("2026-07-06", 16);
  const c = fleetCoverage(owners(12, ws, () => 1), AS_OF);
  assert.ok(isOk(c));
  assert.ok(c.weeks.every((w) => w >= COVERAGE.START));
});

test("too few weeks or too small a panel: no index, said why", () => {
  const short = fleetCoverage(owners(12, weeksFrom("2026-08-10", 7), () => 1), AS_OF);
  assert.ok(!isOk(short) && /complete weeks/.test(short.unavailable));
  const ws = weeksFrom("2026-08-10", 12);
  const gappy = owners(12, ws, () => 1).map((o, k) => {
    if (k < 4) return o;
    const weekly = { ...o.weekly };
    delete weekly[ws[3]];
    return { ...o, weekly };
  });
  const small = fleetCoverage(gappy, AS_OF);
  assert.ok(!isOk(small) && /control panel has 4 owners/.test(small.unavailable));
});

test("an owner with a missing week or a zero mean is outside the panel", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const os: WeeklyOwner[] = owners(12, ws, () => 1);
  os.push({ weekly: Object.fromEntries(ws.map((w) => [w, { f: 0, h: 0 }])) });
  const gap = owners(1, ws, () => 1)[0];
  delete gap.weekly[ws[4]];
  os.push(gap);
  const c = fleetCoverage(os, AS_OF);
  assert.ok(isOk(c));
  assert.equal(c.panel_n, 12);
});

// Generator shared with the parity run of scripts/fleet_coverage_check.py
// (--panel-type any) recorded 2026-12-18; the script's printed index and shift
// are pinned below.
function parityFixture() {
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
  const weeks: string[] = [];
  for (let i = 0; i < 12; i++) weeks.push(new Date(Date.UTC(2026, 7, 10 + 7 * i)).toISOString().slice(0, 10));
  const os = [];
  for (let o = 0; o < 14; o++) {
    const base = 5 + 40 * rnd();
    const weekly: Record<string, { f: number; h: number }> = {};
    weeks.forEach((w, i) => { const cov = i >= 7 ? 3 : 1; weekly[w] = { f: 1, h: +(base * cov * (0.7 + 0.6 * rnd())).toFixed(2) }; });
    os.push({ owner: `OWNER ${o}`, weekly });
  }
  return os;
}

test("parity with scripts/fleet_coverage_check.py on a fixed fixture", () => {
  const c = fleetCoverage(parityFixture(), AS_OF);
  assert.ok(isOk(c));
  const script: Record<string, number> = {
    "2026-08-10": 0.5238, "2026-08-17": 0.5545, "2026-08-24": 0.6114, "2026-08-31": 0.5676,
    "2026-09-07": 0.5452, "2026-09-14": 0.6081, "2026-09-21": 0.5562, "2026-09-28": 1.5762,
    "2026-10-05": 1.6792, "2026-10-12": 1.7095, "2026-10-19": 1.524, "2026-10-26": 1.7095,
  };
  assert.equal(c.panel_n, 14);
  assert.deepEqual(c.index, script);
  assert.equal(c.breaks.length, 1);
  assert.equal(c.breaks[0].first_week_after, "2026-09-28");
  assert.ok(Math.abs(c.breaks[0].ratio - 2.894) < 0.002, `ratio ${c.breaks[0].ratio}`);
});

test("findBreaks on a series too short for two sides finds nothing", () => {
  const ws = weeksFrom("2026-08-10", 7);
  const idx = Object.fromEntries(ws.map((w, i) => [w, i > 3 ? 3 : 1]));
  assert.deepEqual(findBreaks(idx, ws), []);
});

test("installFleetSeries computes coverage once over every served owner; peek returns it", () => {
  const ws = weeksFrom("2026-08-10", 12);
  const series: OwnerSeries[] = owners(12, ws, (i) => (i >= 7 ? 3 : 1)).map((o) => ({
    owner: o.owner, group: o.owner, resolution: { callsign: 0, registrant: 2 }, trustee_airframes: 0,
    registrant_type: "corporation", n_airframes: 2, weekly: o.weekly,
  }));
  // a single-airframe registrant is not served, so it is not in the panel
  series.push({ ...series[0], owner: "SINGLE", n_airframes: 1 });
  assert.equal(servedOwners(series).length, 12);
  installFleetSeries(AS_OF, series);
  const held = peekFleetSeries()!;
  assert.ok(isOk(held.coverage));
  assert.equal((held.coverage as FleetCoverage).panel_n, 12);
  assert.equal((held.coverage as FleetCoverage).comparable_from, ws[7]);
});

test("installFleetSeries with too little history serves the reason, not an index", () => {
  installFleetSeries(AS_OF, []);
  const held = peekFleetSeries()!;
  assert.ok("unavailable" in held.coverage);
});
