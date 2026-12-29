import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { LANDED_RELEASE_MS, LANDED_START, nextLanded, type LandedState } from "./planLanded.js";
import { createPlanRouteStore, startPlanRoute, PLAN_LANDED_CHECK_MS, type PlanLive } from "./planRouteController.js";

const apt = (icao: string, lat: number, lon: number) => ({ icao, iata: icao.slice(1), name: null, lat, lon, elevM: 200 });
const OMA = apt("KOMA", 41.303, -95.894), CLT = apt("KCLT", 35.214, -80.943), BOS = apt("KBOS", 42.363, -71.006);
const plan = { origin: OMA, destination: CLT };
const at = (a: { lat: number; lon: number }, onGround: boolean, dLat = 0) => ({ lat: a.lat + dLat, lon: a.lon, onGround });

test("on the ground at the destination ends the route, wherever the runway is on the field", () => {
  assert.equal(nextLanded(LANDED_START, plan, at(CLT, true, 0.02), 0).landed, true);
  assert.equal(nextLanded(LANDED_START, plan, at(CLT, false, 0.02), 0).landed, false, "on short final it still has a route");
  assert.equal(nextLanded(LANDED_START, plan, at(OMA, true), 0).landed, false, "taxiing out");
  assert.equal(nextLanded(LANDED_START, plan, at(BOS, true), 0).landed, false, "landed somewhere else: the plan is not flown");
  assert.equal(nextLanded(LANDED_START, { origin: OMA, destination: null }, at(OMA, true), 0).landed, false);
  assert.equal(nextLanded(LANDED_START, null, at(CLT, true), 0).landed, false);
});

test("one row in the air is no takeoff; a go-around brings the route back, the next leg does at once", () => {
  let s = nextLanded(LANDED_START, plan, at(CLT, true), 1_000);
  s = nextLanded(s, plan, at(CLT, false), 3_000);
  assert.equal(s.landed, true, "a bounce");
  s = nextLanded(s, plan, null, 60_000);
  assert.equal(s.landed, true, "transponder off at the gate: still landed");
  assert.equal(nextLanded(s, { origin: CLT, destination: BOS }, at(CLT, true), 61_000).landed, false, "its next flight");
  assert.equal(nextLanded(s, { origin: CLT, destination: BOS }, null, 61_000).landed, false);
  assert.equal(nextLanded(s, plan, at(CLT, false), 1_000 + LANDED_RELEASE_MS).landed, false, "flying again");
});

test("out and back to one field: the ground is the start until it was seen in the air", () => {
  const local = { origin: CLT, destination: CLT };
  let s: LandedState = nextLanded(LANDED_START, local, at(CLT, true), 0);
  assert.equal(s.landed, false, "not gone yet");
  s = nextLanded(s, local, at(CLT, false, 0.3), 60_000);
  assert.equal(nextLanded(s, local, at(CLT, true), 120_000).landed, true);
});

const wire = (origin: typeof OMA, destination: typeof OMA) => ({
  hex: "a1b2c3", callsign: "AAL1", source: "FILED_FAA", label: "FILED", origin, destination,
  cruiseAltFt: 35000, cruiseAltEstimated: false,
  points: [
    { lon: origin.lon, lat: origin.lat, altM: 200, altEstimated: true, name: origin.iata },
    { lon: (origin.lon + destination.lon) / 2, lat: (origin.lat + destination.lat) / 2, altM: 10668, altEstimated: false, name: "MIDDL" },
    { lon: destination.lon, lat: destination.lat, altM: 200, altEstimated: true, name: destination.iata },
  ],
  originalPoints: null, deviation: { state: "ON_PLAN", crossTrackNm: 0, since: null }, events: [], fetchedAt: 1, ageSec: 1, honesty: "",
});

test("the map: line and label go at touchdown, stay away on a refresh, and return for the next flight", async () => {
  const layers = new Map<string, unknown>(), store = createPlanRouteStore();
  let tick = (_: number) => {}, poll = () => {}, clock = 0, body = wire(OMA, CLT);
  let live: PlanLive = { lon: CLT.lon, lat: CLT.lat - 0.1, altM: 900, trkDeg: 0, callsign: "AAL1", onGround: false };
  const loop = { register: (e: { fn?: (dt: number) => void } | ((dt: number) => void), ...rest: unknown[]) => {
    const fn = [e, ...rest].find((x) => typeof x === "function") ?? Object.values(e as object).find((x) => typeof x === "function");
    tick = fn as typeof tick; return () => {};
  } };
  const h = startPlanRoute({
    map: { getLayer: (id) => layers.get(id), addLayer: (l) => layers.set((l as { id: string }).id, l), removeLayer: (id) => layers.delete(id) },
    hex: "a1b2c3", store, loop: loop as never, now: () => clock, getLive: () => live, getSeam: () => null,
    fetchImpl: (async () => ({ ok: true, status: 200, json: async () => body })) as unknown as typeof fetch,
    setInterval: (fn) => { poll = fn; return 1; }, clearInterval: () => {},
  });
  const wait = () => new Promise((r) => setTimeout(r, 5));
  const step = () => { clock += PLAN_LANDED_CHECK_MS; tick(16); };
  await wait();
  assert.equal(h.layer.hasPlan(), true, "on approach the route is drawn");
  step(); assert.equal(store.get().landed, false);
  live = { ...live, lat: CLT.lat, altM: 0, onGround: true };
  step();
  assert.equal(store.get().landed, true);
  assert.equal(h.layer.hasPlan(), false, "touchdown: nothing ahead is drawn");
  assert.equal(h.layer.getVertexCount(), 0);
  body = { ...wire(OMA, CLT), ageSec: 60, points: wire(OMA, CLT).points.map((p, i) => (i === 1 ? { ...p, lat: p.lat + 0.2 } : p)) };
  poll(); await wait();
  assert.equal(h.layer.hasPlan(), false, "a changed plan for the flight that is over stays away");
  assert.equal(store.get().status, "ok", "the card still knows the flight");
  body = wire(CLT, BOS);
  poll(); await wait();
  assert.equal(h.layer.hasPlan(), true, "the next leg is drawn from the gate");
  assert.equal(store.get().landed, false);
  h.stop();
});

test("the page says when the plane is on the ground, and the card says the flight is over", () => {
  const read = (p: string) => readFileSync(new URL(p, import.meta.url), "utf8");
  assert.match(read("../../pages/datamap.tsx"), /onGround: readout\(\{ altM: lv\.fix\.al \?\? NaN[^}]+\}\)\.ground/);
  assert.match(read("../../components/PlannedRoute.tsx"), /st\.landed \? "Landed, nothing left ahead"/);
});
