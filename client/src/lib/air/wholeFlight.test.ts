// Run: npx tsx --test client/src/lib/air/wholeFlight.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { breakSilences, currentFlight, DAY_HELD_MS, DAY_READS_MAX, dayPoints, dayTraceDue, fillFixes, leadInPoints, loadDayTrace } from "./wholeFlight.ts";
import { startLeadIn, LEAD_IN_LAYER_ID } from "./leadInRoute.ts";
import { buildTrackSamples, distMeters, type RawTrackPoint } from "./trackModel.ts";
import { createPlanRouteStore } from "./planRouteController.ts";
import type { FlightPlan, PlanPoint } from "./flightPlan.ts";

const T0 = 1_798_390_000;
/** a jet going east along 38 N at 240 m/s, a fix a minute from minute a to b */
const jet = (a: number, b: number, alt: (min: number) => number | null = () => 10668): RawTrackPoint[] => {
  const out: RawTrackPoint[] = [];
  for (let m = a; m <= b; m++) { const al = alt(m); out.push({ t: T0 + m * 60, la: 38, lo: -122 + (m * 60 * 240) / 87_800, ...(al == null ? {} : { al }) }); }
  return out;
};
const climb = (m: number): number | null => (m < 1 ? null : Math.min(10668, m * 500));
const SFO = { icao: "KSFO", iata: "SFO", name: null, lat: 37.62, lon: -122.38, elevM: 4 };
const DCA = { icao: "KDCA", iata: "DCA", name: null, lat: 38.85, lon: -77.04, elevM: 4 };
const pp = (lat: number, lon: number, altM: number | null): PlanPoint => ({ lat, lon, altM, altEstimated: true, name: null });
const plan = (points: PlanPoint[], originalPoints: PlanPoint[] | null = null): FlightPlan => ({
  hex: "a11fa1", callsign: "UAL1678", source: "FILED_FAA", label: "", origin: SFO, destination: DCA, cruiseAltFt: 35000, cruiseAltEstimated: false,
  points, originalPoints, deviation: { state: "ON_PLAN" } as FlightPlan["deviation"], events: [], fetchedAt: null, ageSec: null, honesty: "", pathEstimated: false, terminalVectoring: false,
} as FlightPlan);
const FILED = [pp(37.62, -122.38, 4), pp(38, -119, 10668), pp(38.2, -105, 10668), pp(38.3, -95, 10668), pp(38.6, -80, 10668), pp(38.85, -77.04, 4)];

test("the production case: 8 fixes of our own over West Virginia, the day trace holds the rest", () => {
  const own = jet(215, 223);
  assert.ok(distMeters(own[0].la, own[0].lo, SFO.lat, SFO.lon) > 3_000_000, "the trail began mid-country");
  const day = jet(0, 223, climb);
  const all = currentFlight(fillFixes(own, day));
  assert.equal(all[0].t, T0, "now it begins at the departure");
  assert.ok(all.length > 200);
  assert.deepEqual(all.filter((p) => (p.t as number) >= own[0].t!), own, "where we recorded it ourselves nothing is mixed in");
  const s = buildTrackSamples(all).samples;
  assert.ok(leadInPoints(plan(FILED), s.filter((x) => !x.gap)) === null || s[0].gap, "the departure is on the recording: no dashed part");
});

test("day rows: bad ones dropped, thinned, ground without a height, a failure is thrown, never an empty success", async () => {
  const rows = [[T0, 1, 2, null, 1], [T0 + 5, 1, 2, 30, 0], [T0 + 20, 1.1, 2, 300, 0], [T0 + 60, null, 2, 1, 0], "x"];
  assert.deepEqual(dayPoints({ rows }), [{ t: T0, la: 1, lo: 2 }, { t: T0 + 20, la: 1.1, lo: 2, al: 300 }]);
  assert.deepEqual(dayPoints({ rows: null }), []);
  const asked: string[] = [];
  const ok = (async (u: string) => { asked.push(u); return { ok: true, json: async () => ({ rows, at: 7 }) }; }) as unknown as typeof fetch;
  const day = await loadDayTrace("A11FA1", ok);
  assert.deepEqual([day.pts.length, day.at], [2, 7]);
  assert.deepEqual(asked, ["/api/data/aircraft/daytrace/a11fa1"]);
  await assert.rejects(loadDayTrace("a11fa1", (async () => ({ ok: false, status: 404 })) as unknown as typeof fetch), /404/);
});

test("a day read before the plane was picked is read again once, when it leaves a hole before our own fixes", () => {
  const at = (T0 + 60 * 60) * 1000, day = { pts: jet(0, 60, climb), at }, later = at + DAY_HELD_MS;
  const own = jet(68, 75); // picked 8 minutes after the server read the day
  assert.equal(dayTraceDue(own, day, 1, later), true);
  assert.equal(dayTraceDue(own, day, 1, later - 1), false, "the server would answer the same");
  assert.equal(dayTraceDue(own, day, DAY_READS_MAX, later), false, "a hole nobody heard is not asked for all day");
  assert.equal(dayTraceDue(jet(61, 75), day, 1, later), false, "no hole");
  assert.equal(dayTraceDue(jet(40, 75), day, 1, later), false, "our own fixes run past its end");
  assert.equal(dayTraceDue([], day, 1, later), false);
  const fresh = { pts: jet(0, 74, climb), at: later };
  assert.equal(dayTraceDue(own, fresh, 2, later + DAY_HELD_MS), false);
  assert.ok(fillFixes(own, fresh.pts).every((p, i, a) => !i || (p.t as number) - (a[i - 1].t as number) < 180), "the hole is closed");
});

test("an ocean without receivers stays one flight, a landing in between does not", () => {
  const over = jet(0, 60, climb).concat(jet(300, 360));
  assert.equal(currentFlight(over)[0].t, T0);
  const late = jet(300, 360).map((p) => ({ ...p, lo: p.lo - 25 }));
  assert.equal(currentFlight(jet(0, 60, climb).concat(late))[0].t, T0 + 300 * 60);
  const s = buildTrackSamples(breakSilences(currentFlight(over))).samples;
  assert.ok(s.every((x) => x.gap || x.t <= T0 + 60 * 60 || x.t >= T0 + 300 * 60), "nothing is drawn across the silence");
  const plain = jet(0, 60);
  assert.equal(breakSilences(plain), plain, "no silence: the same array");
});

test("not recorded at all: from the airport along the filed route to the first fix, every point estimated", () => {
  const s = buildTrackSamples(jet(215, 223)).samples;
  const pts = leadInPoints(plan(FILED), s)!;
  assert.deepEqual([pts[0].lat, pts[0].lon, pts[0].altM], [SFO.lat, SFO.lon, 4]);
  assert.deepEqual([pts.at(-1)!.lat, pts.at(-1)!.lon], [s[0].lat, s[0].lon]);
  assert.ok(pts.every((p) => p.altEstimated));
  assert.ok(pts.every((p, i) => i === 0 || p.lon > pts[i - 1].lon), "never doubles back or runs past the plane");
  assert.ok(pts.some((p) => p.lon === -105), "through the filed points");
  // a re-planned route starts at the plane: the filed one is used
  assert.ok(leadInPoints(plan([FILED[4], FILED[5]], FILED), s)!.some((p) => p.lon === -105));
  // nothing filed in between: a climb and then level, not one ramp across the country
  const bare = leadInPoints(plan([]), s)!;
  assert.equal(bare.length, 3);
  assert.ok(distMeters(bare[0].lat, bare[0].lon, bare[1].lat, bare[1].lon) < 210_000 && bare[1].altM === s[0].altM);
});

test("no dashed part when the recording shows the departure, or another airport's", () => {
  assert.equal(leadInPoints(plan(FILED), []), null);
  assert.equal(leadInPoints(null, buildTrackSamples(jet(215, 223)).samples), null);
  const near = [{ t: T0, la: SFO.lat, lo: SFO.lon, al: 50 }, ...jet(1, 5, climb)];
  assert.equal(leadInPoints(plan(FILED), buildTrackSamples(near).samples), null);
  const elsewhere = buildTrackSamples(jet(100, 110, (m) => 300 + (m - 100) * 400)).samples;
  assert.equal(leadInPoints(plan(FILED), elsewhere), null, "it took off somewhere else");
});

test("the layer: drawn from the airport, redrawn only when something changed, gone with the track", () => {
  const layers = new Map<string, unknown>();
  let added = 0;
  const map = {
    getLayer: (id: string) => layers.get(id),
    addLayer: (l: { id: string }) => { added++; layers.set(l.id, l); },
    removeLayer: (id: string) => { layers.delete(id); },
    getTerrain: () => null,
  };
  const store = createPlanRouteStore();
  let track: ReturnType<typeof buildTrackSamples>["samples"] | null = buildTrackSamples(jet(215, 223)).samples;
  const registry = new Map<string, unknown>();
  const loop = { register: () => () => {}, setGesture: () => {}, isRunning: () => true } as never;
  const h = startLeadIn({ map: map as never, store, registry, loop, getTrack: () => track });
  assert.equal(added, 0, "no plan yet");
  store.set({ status: "ok", plan: plan(FILED) });
  assert.equal(added, 1);
  h.layer.frame(16);
  assert.ok(h.layer.getVertexCount() > 0);
  const loc = h.layer.getLocation()!;
  assert.ok(loc.ahead <= 1 && (loc.join ?? loc.ahead) <= 1, "from its first point on");
  const n = h.layer.getVertexCount();
  h.update();
  assert.equal(h.layer.getVertexCount(), n);
  store.set({ plan: { ...plan(FILED), filed: {} as never } });
  assert.equal(h.layer.getVertexCount(), 0, "signal lost: the filed route is drawn whole, so not twice over the same ground");
  store.set({ plan: plan(FILED) });
  assert.equal(h.layer.getVertexCount(), n, "heard again");
  track = null;
  h.update();
  assert.equal(h.layer.getVertexCount(), 0);
  h.stop();
  assert.equal(layers.has(LEAD_IN_LAYER_ID) || registry.has(LEAD_IN_LAYER_ID), false);
});

test("wiring: the selected plane asks for its day, a replayed trip never does", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const whole = kind === "aircraft" && !range;/);
  assert.match(page, /if \(whole\) askDayTrace\(id, own\);/);
  assert.match(page, /activeTrailRangeRef\.current \? standOnGround\(raw, groundElevationSync\) : standOnGround\(groundMarks\(breakSilences\(currentFlight\(raw\)\)\), groundElevationSync\)/);
  assert.match(page, /detail\?\.kind === "aircraft" && tripReplay == null \? String\(detail\.trailId/);
});
