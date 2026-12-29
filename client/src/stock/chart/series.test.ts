// The stock chart's arithmetic: ranges, views, indicators, comparing, grouping, labels and marks.
import test from "node:test";
import assert from "node:assert/strict";
import {
  alignTo, askFrom, clampView, group, macd, panBy, pct, placeMarks, rangeFirst, rangeView, rsi, seesAll, sma, ticks, toSeries, vwap, withToday, zoomBy, type Bar, type Series,
} from "./series";
import { readChoices, SIMPLE } from "./useChart";

const NOW = Date.parse("2026-12-29T18:40:00Z"), DAY = 86_400;
const bar = (time: number, close: number, volume = 10): Bar => ({ time, open: close, high: close + 1, low: close - 1, close, volume });
/** weekdays from `from` to Dec 29, stamped at midnight in New York as the source does */
const daily = (from: string): Series => { const b: Bar[] = []; for (let t = Date.parse(`${from}T05:00:00Z`) / 1000; t * 1000 < NOW; t += DAY) if (![0, 6].includes(new Date(t * 1000).getUTCDay())) b.push(bar(t, 100 + b.length)); return toSeries(b, "day"); };
const close = (a: number | null, b: number, eps = 1e-6) => assert.ok(a !== null && Math.abs(a - b) < eps, `${a} vs ${b}`);

test("bars: cleaned, in order, regular hours only, each with its New York day", () => {
  const nine = Date.parse("2026-12-29T14:00:00Z") / 1000; // 9:00 in New York
  const s = toSeries([bar(nine + 3600, 3), bar(nine, 1), bar(nine + 1800, 2), { time: NaN }, bar(nine + 7 * 3600, 9)], "min");
  assert.deepEqual(s.bars.map((b) => b.close), [2, 3]);
  assert.deepEqual(s.days, ["2026-12-29", "2026-12-29"]);
  assert.equal(toSeries([bar(nine, 1)], "hour").bars.length, 1, "the 9 o'clock hour holds the open");
});

test("ranges start from the close before them, and need more than today", () => {
  const s = daily("2016-01-04"), d = (r: Parameters<typeof rangeFirst>[0]) => s.days[rangeFirst(r, s, NOW)!];
  assert.equal(d("All"), "2016-01-04");
  assert.equal(d("YTD"), "2025-12-31");
  assert.equal(d("1Y"), "2025-12-26");
  assert.equal(d("3M"), "2026-09-28");
  assert.equal(d("5Y"), "2021-12-28");
  assert.equal(rangeFirst("1Y", daily("2026-12-29"), NOW), null, "only today: no year to draw");
  assert.equal(rangeFirst("1Y", daily("2026-12-01"), NOW), 0, "a new listing draws what there is");
  assert.equal(rangeFirst("1D", s, NOW), null, "daily bars can't draw a day");
  assert.equal(askFrom("day", NOW), "2016-01-01");
  assert.equal(askFrom("min", NOW), "2026-12-19");
  const last = s.bars[s.bars.length - 1];
  assert.equal(withToday(s, { ...last, day: "2026-12-29" }).bars.length, s.bars.length, "today is there already");
  assert.equal(withToday(s, { ...last, day: "2026-12-30" }).bars.length, s.bars.length + 1);
});

test("the view keeps to the bars: drag stops at the ends, zoom holds its place and its limits", () => {
  const n = 1000, vp = rangeView(700, n);
  assert.equal(panBy(vp, 1e6, n).to, rangeView(0, n).to);
  assert.equal(panBy(vp, -1e6, n).from, 0);
  const z = zoomBy(vp, 0.5, 850, n), part = (v: { from: number; to: number }) => (850 - v.from) / (v.to - v.from);
  close(part(z), part(vp));
  assert.ok(zoomBy(vp, 1e-9, 850, n).to - zoomBy(vp, 1e-9, 850, n).from >= 7.99);
  assert.ok(seesAll(zoomBy(vp, 1e9, 850, n), n) && !seesAll(vp, n));
  const two = clampView({ from: -5, to: 90 }, 2); assert.ok(two.from === 0 && two.to < 3);
});

test("indicators match their definitions", () => {
  assert.deepEqual(sma([1, 2, 3, 4], 2), [null, 1.5, 2.5, 3.5]);
  // Wilder's own worked series (14 periods): the first value is 70.46, then 66.25
  const w = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.1, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.0];
  const r = rsi(w); assert.equal(r[13], null); close(r[14], 70.46, 0.1); close(r[15], 66.25, 0.1);
  close(rsi(new Array(20).fill(5))[19], 50);
  const m = macd(Array.from({ length: 60 }, (_, i) => i));
  assert.equal(m.line[24], null); close(m.line[25], 7); assert.equal(m.signal[32], null); close(m.signal[33], 7); close(m.hist[59], 0);
  const t = Date.parse("2026-12-28T15:00:00Z") / 1000, s = toSeries([bar(t, 10, 1), bar(t + 300, 20, 3), bar(t + DAY, 50, 2)], "min");
  assert.deepEqual(vwap(s), [10, 17.5, 50], "a new day starts again");
});

test("comparing lines days up, and a stock that began later has no value before", () => {
  const a = daily("2026-12-21"), b = daily("2026-12-23");
  const v = alignTo(a, b);
  assert.deepEqual(v.slice(0, 3), [null, null, 100]);
  assert.equal(v[v.length - 1], b.bars[b.bars.length - 1].close);
  const gap: Series = { ...b, bars: [b.bars[0]], days: [b.days[0]] };
  assert.equal(alignTo(a, gap)[a.bars.length - 1], 100, "a day it didn't trade keeps its last price");
  assert.deepEqual([pct(1.234), pct(-1.234), pct(0), pct(250.4)], ["+1.23%", "\u22121.23%", "0.00%", "+250%"]);
});

test("grouped bars keep the true open, close, extremes and volume", () => {
  const b = [bar(1, 5), bar(2, 9), bar(3, 7), bar(4, 6)], [g, h] = group(b, 0, 3, 2);
  assert.deepEqual([g.open, g.close, g.high, g.low, g.volume, g.i], [5, 9, 10, 4, 20, 1]);
  assert.equal(h.close, 6);
  assert.deepEqual(group(b, 1, 3, 2).map((x) => x.i), [1, 3], "groups don't shift as the view moves");
});

test("labels have room at every width and every zoom", () => {
  const s = daily("2016-01-04"), n = s.bars.length;
  for (const from of [0, n - 1300, n - 251, n - 64, n - 22]) for (const w of [270, 700, 1180]) {
    const vp = rangeView(from, n), t = ticks(s, vp, w);
    assert.ok(t.length >= 1, `labels from ${from} at ${w}`);
    for (let k = 1; k < t.length; k++) assert.ok(((t[k].i - t[k - 1].i) / (vp.to - vp.from)) * w >= 49, `${t[k - 1].label} ${t[k].label} at ${w}`);
  }
  const m = Date.parse("2026-12-29T14:30:00Z") / 1000, d = toSeries(Array.from({ length: 78 }, (_, i) => bar(m + i * 300, 5)), "min");
  assert.ok(ticks(d, rangeView(0, 78), 700).some((x) => x.label === "12 PM"));
});

test("marks sit on their own day, or the next that traded, and never outside the record", () => {
  const s = daily("2026-12-01"), at = (day: string, end?: string) => placeMarks([{ kind: "report", day, end, text: "", source: "" }], s);
  assert.equal(s.days[at("2026-12-10")[0].i], "2026-12-10");
  assert.equal(s.days[at("2026-12-12")[0].i], "2026-12-14", "a Saturday moves to Monday");
  assert.deepEqual([at("2026-11-02"), at("2027-01-20")], [[], []]);
  assert.equal(at("2026-11-02", "2026-12-03")[0].i, 0, "a shutdown already under way starts at the edge");
});

test("saved choices: anything unknown is dropped", () => {
  assert.deepEqual(readChoices(null), SIMPLE);
  assert.deepEqual(readChoices("[1"), SIMPLE);
  const c = readChoices(JSON.stringify({ style: "pie", volume: false, rsi: 1, lines: ["a50", "x"], compare: ["SPY", "<b>", 4, "A", "B", "C"], marks: [] }));
  assert.deepEqual(c, { ...SIMPLE, volume: false, lines: ["a50"], compare: ["SPY", "A", "B"], marks: [] });
});
