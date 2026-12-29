// FAA airport-status map layer helpers (datamap.tsx "faa_airports" layer,
// server/faaStatus.ts's own docstring naming this the deliberate follow-up
// once a coordinate table existed). Run:
// npx tsx --test client/src/lib/faaAirports.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { AIRPORT_COORDS, FAA_EVENT_COLOR, FAA_EVENT_LABEL, faaEventColor, faaEventLabel, compactDelay, faaCardStats } from "./faaAirports.ts";

const ALASKA_PACIFIC: Record<string, string> = { ANC: "PANC", FAI: "PAFA", JNU: "PAJN", KTN: "PAKT", BET: "PABE", OME: "PAOM", BRW: "PABR", HNL: "PHNL", OGG: "PHOG", KOA: "PHKO", LIH: "PHLI", ITO: "PHTO", GUM: "PGUM" };

test("every airport entry carries a plausible US-region lat/lon (no fabricated/zero coordinates)", () => {
  const codes = Object.keys(AIRPORT_COORDS);
  assert.ok(codes.length >= 100, `expected a substantial curated table, found ${codes.length}`);
  for (const code of codes) {
    const c = AIRPORT_COORDS[code];
    assert.ok(/^[A-Z0-9]{3,4}$/.test(code), `${code}: key must look like an FAA ARPT code`);
    assert.ok(Number.isFinite(c.lat) && c.lat > 5 && c.lat < 72, `${code}: lat out of US/territories range`);
    assert.ok(Number.isFinite(c.lon) && c.lon > -180 && c.lon < 145, `${code}: lon out of US/territories range`);
    assert.ok(c.name && c.name.length > 2, `${code}: missing name`);
    assert.ok(c.city && c.state, `${code}: missing city/state`);
  }
});

test("every row is where the repo's own airport list puts that code (MTN had stood at Dobbins, Georgia)", () => {
  const list = JSON.parse(readFileSync(new URL("../../../datacore/aircraft/airports_min.json", import.meta.url), "utf-8")) as { airports: { id: string; la: number; lo: number }[] };
  const byId = new Map(list.airports.map((a) => [a.id, a]));
  // the list has these two under their other code
  const other: Record<string, string> = { FCA: "KGPI", YUM: "KNYL" };
  const wrong: string[] = [];
  for (const [code, a] of Object.entries(AIRPORT_COORDS)) {
    const at = [other[code], `K${code}`, `P${code}`, ...["PA", "PH", "PG"].map((p) => p + code.slice(1)), ALASKA_PACIFIC[code]].map((id) => (id ? byId.get(id) : undefined)).filter((x) => !!x);
    const km = Math.min(...at.map((x) => Math.hypot((x!.la - a.lat) * 111, (x!.lo - a.lon) * 111 * Math.cos((a.lat * Math.PI) / 180))));
    if (!(km < 3)) wrong.push(`${code} ${a.name}: ${at.length ? `${Math.round(km)} km off` : "no such code"}`);
  }
  assert.deepEqual(wrong, []);
  assert.equal(AIRPORT_COORDS.MTN.city, "Baltimore");
});

test("no duplicate airport codes (a duplicate key would silently shadow an earlier entry)", () => {
  const codes = Object.keys(AIRPORT_COORDS);
  assert.equal(new Set(codes).size, codes.length);
});

test("the server test-fixture airports (server/faaStatus.test.ts) all resolve — the exact live-shape sample this layer must render", () => {
  for (const code of ["DCA", "JFK", "LGA", "ASE"]) {
    assert.ok(AIRPORT_COORDS[code], `${code} missing from the coordinate table`);
  }
});

test("faaEventColor/faaEventLabel: every FaaEvent type from server/faaStatus.ts is covered", () => {
  for (const type of ["ground_stop", "closure", "ground_delay", "delay"] as const) {
    assert.ok(FAA_EVENT_COLOR[type], `${type} missing a color`);
    assert.ok(FAA_EVENT_LABEL[type], `${type} missing a label`);
    assert.equal(faaEventColor(type), FAA_EVENT_COLOR[type]);
    assert.equal(faaEventLabel(type), FAA_EVENT_LABEL[type]);
  }
  // all four colors distinct — never let two severities silently collapse to the same tint
  const colors = new Set(Object.values(FAA_EVENT_COLOR));
  assert.equal(colors.size, 4);
});

test("faaEventColor/faaEventLabel: unknown/missing type degrades honestly, never throws or fabricates a known category", () => {
  assert.equal(faaEventColor(null), "#94a3b8");
  assert.equal(faaEventColor(undefined), "#94a3b8");
  assert.equal(faaEventColor("something_new"), "#94a3b8");
  assert.equal(faaEventLabel(null), "unknown");
  assert.equal(faaEventLabel("something_new"), "something_new");
});

test("compactDelay: the feed's duration sentences are shortened, anything else is left as sent", () => {
  assert.equal(compactDelay("1 hour and 37 minutes"), "1 h 37 min");
  assert.equal(compactDelay("1 hour and 1 minute"), "1 h 1 min");
  assert.equal(compactDelay("2 hours and 30 minutes"), "2 h 30 min");
  assert.equal(compactDelay("1 hour 5 minutes"), "1 h 5 min");
  assert.equal(compactDelay("25 minutes"), "25 min");
  assert.equal(compactDelay("1 hour"), "1 h");
  assert.equal(compactDelay("—"), "—");
  assert.equal(compactDelay(""), "");
  assert.equal(compactDelay(null), "");
  assert.equal(compactDelay("15 minutes or less"), "15 minutes or less");
  assert.equal(compactDelay("about an hour"), "about an hour");
});

test("faaCardStats: the Event chip is dropped (the subtitle says it), delays are shortened, the trend is untouched", () => {
  const stats = [{ label: "Event", value: "Ground Delay Program" }, { label: "Avg delay", value: "31 minutes" }, { label: "Max delay", value: "1 hour and 5 minutes" }, { label: "Trend", value: "Increasing" }];
  assert.deepEqual(faaCardStats(stats), [{ label: "Avg delay", value: "31 min" }, { label: "Max delay", value: "1 h 5 min" }, { label: "Trend", value: "Increasing" }]);
  assert.deepEqual(faaCardStats([{ label: "Avg delay", value: "—" }, { label: "Trend", value: "—" }]), [{ label: "Avg delay", value: "—" }, { label: "Trend", value: "—" }]);
  assert.deepEqual(faaCardStats(null), []);
  // the input is not modified
  assert.equal(stats[2].value, "1 hour and 5 minutes");
});
