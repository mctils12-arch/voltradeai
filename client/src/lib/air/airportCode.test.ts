import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { AIRPORT_COORDS } from "../faaAirports.js";
import { decide, type Candidate } from "../tapPick.js";
import { FIELD_MIN_ZOOM, airportCode, airportOfCard, airportUnder } from "./airportCode.js";

const T = AIRPORT_COORDS;
const read = (p: string) => readFileSync(new URL(p, import.meta.url), "utf-8");

test("either code finds the airport, in any case; one the table lacks finds nothing", () => {
  for (const [typed, code] of [["KCLT", "CLT"], ["kclt ", "CLT"], ["CLT", "CLT"], ["KJFK", "JFK"], ["PHOG", "OGG"], ["PANC", "ANC"], ["KGPI", "FCA"]]) assert.equal(airportCode(typed, T), code, typed);
  for (const typed of ["KZZZ", "ZZZ", "", "K", "KFCA", "KHNL", "constructor"]) assert.equal(airportCode(typed, T), null, typed);
});

test("both of an airport's cards are about the same airport", () => {
  assert.equal(airportOfCard("faaairport:CLT:1798504588764", T), "CLT");
  assert.equal(airportOfCard("airportwx:KCLT:1798504588764", T), "CLT");
  assert.equal(airportOfCard("faaairport:XYZ:1", T), "XYZ", "the FAA's feed named it");
  assert.equal(airportOfCard("airportwx:EGLL:1", T), null, "no FAA feed there");
  for (const k of [null, undefined, "", "aircraft:abc123", "xfaaairport:CLT:1"]) assert.equal(airportOfCard(k, T), null);
});

// a camera: metres to pixels, turned and tilted
const camera = (zoom: number, turn = 0, tilt = 0, c = { lng: T.CLT.lon, lat: T.CLT.lat }) => {
  const mpp = (40_075_016 * Math.cos((c.lat * Math.PI) / 180)) / (512 * 2 ** zoom);
  return {
    getZoom: () => zoom, getCenter: () => c,
    project: ([lon, lat]: [number, number]) => {
      const e = ((lon - c.lng) * 111_320 * Math.cos((c.lat * Math.PI) / 180)) / mpp, n = ((lat - c.lat) * 111_320) / mpp;
      return { x: 640 + e * Math.cos(turn) + n * Math.sin(turn), y: 275 - (n * Math.cos(turn) - e * Math.sin(turn)) * Math.cos(tilt) };
    },
  };
};
const none = () => {};

test("a tap on Charlotte's far runway, by I-485, is a tap on the airport, however the map is turned and tilted", () => {
  for (const [turn, tilt] of [[0, 0], [1.1, 0.9], [3, 1.3]]) {
    const map = camera(12.6, turn, tilt), hit = (lon: number, lat: number) => airportUnder(map, map.project([lon, lat]), T, none)?.label ?? null;
    assert.equal(hit(-80.9669, 35.2213), "Charlotte Douglas Intl", "runway 01L");
    assert.equal(hit(-80.9431, 35.2140), "Charlotte Douglas Intl");
    assert.equal(hit(-80.8431, 35.2271), null, "Uptown");
  }
});

test("from far out a tap there means the city, and nothing is projected", () => {
  const map = { ...camera(FIELD_MIN_ZOOM - 0.1), project: () => assert.fail("not from here") };
  assert.equal(airportUnder(map, { x: 640, y: 275 }, T, none), null);
});

test("only airports near the view are looked at", () => {
  let n = 0;
  const cam = camera(11), map = { ...cam, project: (ll: [number, number]) => { n++; return cam.project(ll); } };
  airportUnder(map, { x: 0, y: 0 }, T, none);
  assert.ok(n <= 24, `${n} projections`);
});

test("what is drawn on the field goes first: a plane there is picked, bare ground opens the airport", () => {
  const map = camera(13);
  let opened = "";
  const field = airportUnder(map, { x: 640, y: 275 }, T, (c) => { opened = c; })!;
  const plane = { kind: "own", layerId: "aircraft-3d", dist: 4, moving: true, key: "p", label: "SWA544", layer: "Live aircraft", index: 1 } as Candidate;
  assert.equal((decide([plane, field], true) as Candidate).label, "SWA544");
  const pick = decide([field], true) as Candidate;
  pick.handler!({});
  assert.equal(opened, "CLT");
  const space = { ...plane, kind: "area", key: "b", label: "Class B" } as Candidate;
  const both = decide([space, field], true);
  assert.ok(both && both.kind === "list" && both.items.length === 2, "an airspace over it: the reader chooses");
});

test("WIRING: the runway view is on both airport cards, search passes ICAO codes, and a tap reaches the card", () => {
  const page = read("../../pages/datamap.tsx"), pick = read("../../hooks/useTapPick.tsx"), search = read("../search/mapSearch.ts");
  assert.match(page, /code: detail\?\.kind === "faaairport" \|\| detail\?\.kind === "airportwx" \? airportOfCard\(detail\.dossierKey, AIRPORT_COORDS\) : null/);
  assert.match(page, /\(detail\.kind === "faaairport" \|\| detail\.kind === "airportwx"\) && airportTraffic\.row/);
  assert.match(page, /openAirportRef\.current = openAirportCb;/);
  assert.match(pick, /airportUnder\(map as never, p, args\.current\.airports, args\.current\.openAirport\)/);
  assert.match(search, /airportCode\(q, table\)/);
});

test("WIRING: the landing stands above the flight log", () => {
  const page = read("../../pages/datamap.tsx");
  const landing = page.indexOf("runwayStatus.landingRow"), log = page.indexOf("aria-label=\"Flight log\""), state = page.indexOf("runwayStatus.row}");
  assert.ok(landing > 0 && landing < log && log < state);
});

test("WIRING: a card that opens before the plane's first live fix asks again at once, a limited number of times", () => {
  const hook = read("../../components/RunwayStatus.tsx");
  assert.match(hook, /if \(!f\) \{ if \(!stop && tries\+\+ < FIRST_TRIES\) first = window\.setTimeout\(load, RUNWAY_FIRST_MS\); return; \}/);
  assert.match(hook, /return \(\) => \{ stop = true; window\.clearTimeout\(first\); iv\(\); \};/);
});
