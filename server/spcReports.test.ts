// spcReports — parser on a REAL archived SPC report day (2024-05-06, filtered
// CSV from spc.noaa.gov/climo/reports/240506_rpts_filtered.csv) and the
// archived Day 1 1630Z categorical outlook of the same day (a HIGH risk day).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  parseReportsCsv, reportDayOf, reportTime, magnitudeOf, isSignificant, parseOutlook, payloadFromFixture,
  refreshReports, buildPayload, _resetReports, SPC_TODAY_URL, SPC_YESTERDAY_URL, SPC_OUTLOOK_URL,
} from "./spcReports";

const CSV = readFileSync(new URL("./__fixtures__/spc_240506_rpts_filtered.csv", import.meta.url), "utf8");
const OTLK = JSON.parse(readFileSync(new URL("./__fixtures__/spc_day1otlk_20240506_1630_cat.geojson", import.meta.url), "utf8"));

test("the three sections parse with SPC's own units", () => {
  const { rows, skipped } = parseReportsCsv(CSV, "2024-05-06", "today");
  assert.equal(skipped, 0);
  const n = (k: string) => rows.filter((r) => r.k === k).length;
  // section sizes straight from the file (header lines at 1, 48, 306; 385 lines)
  assert.equal(n("tornado"), 46);
  assert.equal(n("wind"), 257);
  assert.equal(n("hail"), 79);
  const hail = rows.find((r) => r.k === "hail" && r.loc === "Gatlinburg")!;
  assert.equal(hail.magRaw, "150");
  assert.equal(hail.mag, 1.5, "hundredths of an inch: 150 = 1.50 in ('Ping Pong Sized')");
  assert.equal(hail.t, "2024-05-06T21:55:00.000Z");
  assert.equal(hail.office, "MRX");
  assert.equal(hail.county, "Sevier");
  assert.equal(hail.st, "TN");
  const torn = rows.find((r) => r.k === "tornado")!;
  assert.equal(torn.magRaw, "UNK");
  assert.equal(torn.mag, null, "an unrated tornado has no magnitude, not zero");
  assert.match(torn.cmt, /Landspout/);
});

test("report day runs 1200 UTC to 1159 UTC the next date", () => {
  assert.equal(reportDayOf(Date.parse("2026-12-16T09:00:00Z")), "2026-12-15");
  assert.equal(reportDayOf(Date.parse("2026-12-16T12:00:00Z")), "2026-12-16");
  assert.equal(reportTime("2026-12-15", "2058"), "2026-12-15T20:58:00.000Z");
  assert.equal(reportTime("2026-12-15", "0017"), "2026-12-16T00:17:00.000Z");
  assert.equal(reportTime("2026-12-31", "1159"), "2027-01-01T11:59:00.000Z");
  assert.equal(reportTime("2026-12-15", "2575"), null);
});

test("magnitudes and SPC's significant-severe thresholds", () => {
  assert.equal(magnitudeOf("wind", "70"), 70);
  assert.equal(magnitudeOf("wind", "UNK"), null);
  assert.equal(magnitudeOf("hail", "175"), 1.75);
  assert.equal(magnitudeOf("tornado", "EF2"), 2);
  assert.equal(magnitudeOf("tornado", "2"), 2);
  assert.equal(isSignificant({ k: "tornado", mag: 2 }), true);
  assert.equal(isSignificant({ k: "tornado", mag: 1 }), false);
  assert.equal(isSignificant({ k: "wind", mag: 75 }), true);
  assert.equal(isSignificant({ k: "hail", mag: 1.75 }), false);
  assert.equal(isSignificant({ k: "hail", mag: 2 }), true);
  assert.equal(isSignificant({ k: "wind", mag: null }), false);
});

test("comments with commas stay whole; malformed rows are counted, not guessed", () => {
  const csv = "Time,Speed,Location,County,State,Lat,Lon,Comments\n1258,70,Charleston Airport,Charleston,SC,32.9,-80.04,61 kt gust, ASOS, measured. (CHS)\n1300,UNK,Nowhere,X,SC,abc,-80,bad (CHS)\nnot,a,row\n";
  const { rows, skipped } = parseReportsCsv(csv, "2026-12-15", "yesterday");
  assert.equal(rows.length, 1);
  assert.equal(rows[0].cmt, "61 kt gust, ASOS, measured. (CHS)");
  assert.equal(rows[0].day, "yesterday");
  assert.equal(skipped, 2);
});

test("the Day 1 outlook: every category, lowest first, with SPC's own colours and times", () => {
  const o = parseOutlook(OTLK)!;
  assert.deepEqual(o.areas.map((a) => a.label), ["TSTM", "MRGL", "SLGT", "ENH", "MDT", "HIGH"]);
  assert.equal(o.areas[5].label2, "High Risk");
  assert.match(o.areas[5].fill, /^#[0-9A-Fa-f]{6}$/);
  assert.equal(o.issued, "2024-05-06T16:02:00.000Z");
  assert.equal(o.valid, "2024-05-06T16:30:00.000Z");
  assert.equal(o.expires, "2024-05-07T12:00:00.000Z");
  assert.equal(parseOutlook({ features: [{ geometry: {}, properties: { LABEL: "TSTM", DN: 2, ISSUE_ISO: "2026-12-16T05:18:00+00:00" } }] })!.issued, "2026-12-16T05:18:00.000Z");
  assert.deepEqual(parseOutlook({ type: "FeatureCollection", features: [] })!.areas, []);
});

test("fixture payload", () => {
  const p = payloadFromFixture(CSV, "2024-05-06", OTLK, "2026-12-16T09:00:00.000Z", "spc_20240506");
  assert.deepEqual(p.counts, { tornado: 46, wind: 257, hail: 79 });
  assert.equal(p.days[0].from, "2024-05-06T12:00:00.000Z");
  assert.equal(p.outlook!.areas.length, 6);
});

function fake(routes: Record<string, string | Error>, calls: string[]) {
  return async (url: string) => {
    calls.push(url);
    const v = routes[url];
    if (v === undefined) return { ok: false, status: 404, text: async () => "" };
    if (v instanceof Error) throw v;
    return { ok: true, status: 200, text: async () => v };
  };
}

test("poll cadence: today every call; yesterday + outlook hourly; a failure is loud and flagged", async () => {
  _resetReports();
  assert.equal(buildPayload(), null);
  const calls: string[] = [];
  const routes: Record<string, string | Error> = {
    [SPC_TODAY_URL]: "Time,F_Scale,Location,County,State,Lat,Lon,Comments\nTime,Speed,Location,County,State,Lat,Lon,Comments\n2058,UNK,Roanoke,City of Roanoke,VA,37.27,-79.96,Large tree fell. (RNK)\nTime,Size,Location,County,State,Lat,Lon,Comments\n",
    [SPC_YESTERDAY_URL]: CSV,
    [SPC_OUTLOOK_URL]: JSON.stringify(OTLK),
  };
  const t0 = Date.parse("2026-12-16T09:00:00Z");
  await refreshReports(fake(routes, calls) as any, t0);
  assert.equal(calls.length, 3);
  let p = buildPayload()!;
  assert.equal(p.ok, true);
  assert.deepEqual(p.days.map((d) => [d.label, d.day]), [["today", "2026-12-15"], ["yesterday", "2026-12-14"]]);
  assert.equal(p.reports.find((r) => r.day === "today")!.t, "2026-12-15T20:58:00.000Z");
  await refreshReports(fake(routes, calls) as any, t0 + 10 * 60_000);
  assert.equal(calls.length, 4, "only today re-polled within the hour");
  routes[SPC_TODAY_URL] = new Error("timeout");
  await refreshReports(fake(routes, calls) as any, t0 + 20 * 60_000);
  p = buildPayload()!;
  assert.equal(p.ok, false);
  assert.match(p.error || "", /today: timeout/);
  assert.equal(p.days[0].fetched_at, new Date(t0 + 10 * 60_000).toISOString(), "the age shown is the age of the data we hold");
  // across the 1200 UTC rollover a failed fetch drops the old day instead of calling it today
  await refreshReports(fake(routes, calls) as any, Date.parse("2026-12-16T12:05:00Z"));
  p = buildPayload()!;
  assert.equal(p.days.find((d) => d.label === "today"), undefined);
  assert.equal(p.days.find((d) => d.label === "yesterday")!.day, "2026-12-15");
  _resetReports();
});
