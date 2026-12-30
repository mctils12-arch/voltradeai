// The fleet tool's words, places and marks. Every tail number here is made up.
// Run: npx tsx --test client/src/lib/fleet/fleet.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import React, { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { fleetBounds, fleetPlanes, headWords, onlyFleet, readFleet, rowWords } from "./fleetView";
import { COAST_MS, coast, layTags, paceMs, type FleetMark } from "./fleetMarks";
import { FLEET_OVERLAYS, FleetPanel, type FleetPanelProps } from "../../components/FleetPanel";
import { DATA_PANELS } from "../panelArbiter";

Object.assign(globalThis, { React }); // tsx compiles JSX to React.createElement here; Vite brings it itself
const NOW = new Date(2027, 0, 5, 15, 0).getTime(), S = NOW / 1000;
const answer = readFleet({
  cap: 20, tracked_all_day: false, planes: [
    { reg: "N903FLT", hex: "a00003", type: null, live: null, last_seen: null, last_pos: null },
    { reg: "N902FLT", hex: "a00002", type: "C68A", live: { seen_t: S - 4, lat: 36, lon: -79, alt_m: 11000, on_ground: false, gs_ms: 220, track_deg: 45, callsign: "N902FLT" } },
    { reg: "N901FLT", hex: "a00001", type: "B350", live: { seen_t: S - 9, lat: 35.2, lon: -80.9, alt_m: null, on_ground: true, gs_ms: 0, track_deg: 10, callsign: "" } },
    { reg: "N904FLT", hex: null, type: null, live: null },
  ],
});
const history = { aircraft: [{ tail: "N903FLT", hex: "a00003", type: "C172", flights: [{ start_t: S - 90_000, end_t: S - 86_400, duration_s: 3600, quality: "complete", from_airport: { id: "KRDU", n: "Raleigh Durham International Airport" }, to_airport: { id: "KAVL", n: "Asheville Regional Airport" } }] }] };

test("the list: flying first, then on the ground, then the ones nobody hears", () => {
  const f = fleetPlanes(answer, null);
  assert.deepEqual(f.map((p) => p.reg), ["N902FLT", "N901FLT", "N903FLT", "N904FLT"]);
  assert.equal(headWords(f), "1 flying, 1 on the ground, 2 not heard now");
  assert.equal(headWords([]), "");
});
test("each row says only what is known", () => {
  const f = new Map(fleetPlanes(answer, history).map((p) => [p.reg, p])), at = (r: string) => f.get(r)!;
  assert.deepEqual(rowWords(at("N902FLT"), null, null, NOW), { model: "Citation Latitude", where: "Route not known yet", status: "In flight" });
  const leg = { from: "Charlotte Douglas", to: "Teterboro", toCode: "TEB", landsMs: NOW + 3_600_000, sure: true };
  assert.deepEqual(rowWords(at("N902FLT"), leg, null, NOW), { model: "Citation Latitude", where: "Charlotte Douglas to Teterboro", status: "In flight, lands 4:00 PM" });
  assert.equal(rowWords(at("N901FLT"), null, null, NOW).status, "On the ground");
  const quiet = rowWords(at("N903FLT"), null, null, NOW);
  assert.match(quiet.where, /^At Asheville/); assert.equal(quiet.status, "Last heard 24 h ago"); assert.ok(quiet.model);
  assert.equal(rowWords(at("N903FLT"), null, { reg: "N903FLT", hex: "a00003", from: "Asheville", to: "Raleigh", leavesMs: NOW + 86_400_000, landsMs: null }, NOW).status, "Leaves Jan 6, 3:00 PM");
  assert.equal(rowWords(at("N904FLT"), null, null, NOW).status, "Check the tail number");
});
test("Show all: the smallest box, also across the date line; none when no plane has a place", () => {
  assert.deepEqual(fleetBounds([{ lat: 10, lon: 20 }, { lat: -5, lon: 40 }, { lat: null, lon: null }]), [[20, -5], [40, 10]]);
  assert.deepEqual(fleetBounds([{ lat: 0, lon: 170 }, { lat: 1, lon: -170 }]), [[170, 0], [190, 1]]);
  assert.deepEqual(fleetBounds([{ lat: 3, lon: 4 }]), [[4, 3], [4, 3]]);
  assert.equal(fleetBounds([{ lat: null, lon: null }]), null);
});
test("Only my fleet keeps its own planes and nothing else of the answer changes", () => {
  const d = { time: 5, aircraft: [{ icao24: "A00002" }, { icao24: "bbbbbb" }] };
  assert.equal(onlyFleet(d, null), d);
  assert.deepEqual(onlyFleet(d, new Set(["a00002"])), { time: 5, aircraft: [{ icao24: "A00002" }] });
  assert.equal(onlyFleet(null, new Set(["x"])), null);
});

const mark = (o: Partial<FleetMark> = {}): FleetMark => ({ hex: "a00002", reg: "N902FLT", state: "air", lon: 0, lat: 0, altM: 9000, trackDeg: 90, gsMs: 200, seenMs: NOW, ...o });
test("between two fixes a flying plane goes on along its track, for a minute at most", () => {
  assert.ok(Math.abs(coast(mark(), NOW + 10_000).lon - 2000 / 111_195) < 1e-6);
  assert.deepEqual(coast(mark(), NOW + 10 * COAST_MS), coast(mark(), NOW + COAST_MS));
  for (const m of [mark({ state: "ground" }), mark({ gsMs: null }), mark({ trackDeg: null })]) assert.deepEqual(coast(m, NOW + 9000), { lon: 0, lat: 0 });
});
test("the marks' own clock stands still for parked planes and slows down when zoomed out", () => {
  assert.equal(paceMs([mark({ state: "ground" })], 5, 35), 0); assert.equal(paceMs([], 5, 35), 0);
  assert.equal(paceMs([mark()], 3, 35), 5000);
  assert.ok(paceMs([mark()], 9, 35) < 1000); assert.equal(paceMs([mark()], 18, 35), 100);
});
test("planes on one apron share a mark, and no tag lies on another", () => {
  const at = (x: number, y: number) => ({ x, y, w: 60 });
  const l = layTags([at(100, 100), at(105, 103), at(98, 110), null, at(260, 104), at(400, 100)]);
  assert.deepEqual(l[0], { lead: 0, side: "r", more: 2 }); assert.equal(l[1]!.lead, 0); assert.equal(l[3], null);
  assert.equal(l[5]!.side, "r");
  // a ring or a tag beside it sends a tag to its next free side, and so does the screen's edge
  assert.deepEqual(layTags([at(100, 100), at(150, 105)]).map((x) => x!.side), ["l", "r"]);
  assert.deepEqual(layTags([at(40, 100), at(90, 105)], 200).map((x) => x!.side), ["b", "r"]);
  assert.equal(layTags([at(390, 100)], 412)[0]!.side, "l");
  const many = Array.from({ length: 20 }, (_, i) => at(60 + (i % 5) * 75, 60 + Math.floor(i / 5) * 70)), laid = layTags(many, 412);
  assert.equal(laid.filter((x, i) => x!.lead === i).length, 20);
});

const panel = (o: Partial<FleetPanelProps>) => renderToStaticMarkup(createElement(FleetPanel, { planes: [], routes: new Map(), loaded: true, failed: false, cap: 20, phone: false, only: false, enabled: { aircraft: true }, now: NOW, onClose() {}, onOpen() {}, onShowAll() {}, onOnly() {}, onRetry() {}, onLayer() {}, onLayers() {}, change: async () => {}, ...o }));
test("the list's states: loading, not loaded, empty, full, offline with the last places", () => {
  assert.match(panel({ loaded: false }), /Loading your fleet/);
  assert.match(panel({ loaded: false, failed: true }), /didn&#x27;t load.*Try again/);
  assert.match(panel({}), /No planes yet/);
  const planes = fleetPlanes(answer, history);
  assert.match(panel({ planes, cap: 4 }), /Your fleet is full \(4\)/);
  assert.match(panel({ planes, failed: true }), /last known places/);
  assert.doesNotMatch(panel({ planes, enabled: {} }), /Only my fleet/, "with the aircraft layer off there is nothing to hide");
  assert.doesNotMatch(panel({ planes }), /aria-label="Remove/); assert.match(panel({ planes, start: { edit: true } }), /aria-label="Remove N902FLT"/);
});
test("the overlays it offers are the site's own layers, and the page keeps the list apart from the card", () => {
  const ids = new Set((JSON.parse(readFileSync("datacore/layers.json", "utf8")) as { layers: { id: string }[] }).layers.map((l) => l.id));
  for (const o of FLEET_OVERLAYS) assert.ok(ids.has(o.id), o.id);
  const rank = (s: string) => DATA_PANELS.findIndex((x) => x.selector.startsWith(s));
  assert.ok(rank(".vt-fleet-panel") >= 0 && rank(".vt-fleet-panel") < rank(".vt-site-card"));
});
