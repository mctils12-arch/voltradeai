// The map's one search field (2026-12-10, first slice): each kind, ranking,
// ambiguity, empty, and "in view" labelling.
import { test } from "node:test";
import assert from "node:assert/strict";
import { flatResults, isSearchHotkey, matchScore, moveActive, searchMap, type SearchSources } from "./mapSearch.js";
import { AIRPORT_COORDS } from "../faaAirports.js";
import type { GpRecord } from "../orbital/tle.js";

const gp = (noradId: number, name: string) => ({ noradId, name } as unknown as GpRecord);
const SRC: SearchSources = {
  planesInView: [
    { icao24: "a1b2c3", callsign: "AAL123", registration: "N123AA", type: "B738" },
    { icao24: "abcdef", callsign: "UAL9", registration: "N843S", type: "C172" },
    { icao24: "a99999", callsign: "DAL400", registration: "N400DL", type: "A321" },
  ],
  satCatalog: [gp(25544, "ISS (ZARYA)"), gp(44713, "STARLINK-1007"), gp(44714, "STARLINK-1008"), gp(20580, "HST")],
  airports: AIRPORT_COORDS,
};

test("airline: by name or ICAO code, with the take-me-there action", () => {
  const a = searchMap("american", SRC);
  assert.equal(a.groups[0].kind, "airline");
  assert.deepEqual(a.groups[0].results[0].action, { type: "airline", prefix: "AAL", label: "American" });
  assert.equal(searchMap("UAE", SRC).groups[0].results[0].title, "Emirates");
  assert.equal(a.groups[0].icon, "vt-jet");
});

test("plane: in-view rows are labelled 'in view'; a tail not in view offers the finder's anywhere lookup", () => {
  const a = searchMap("N123AA", SRC);
  const planes = a.groups.find((g) => g.kind === "plane");
  assert.ok(planes);
  assert.equal(planes.results[0].scope, "in view");
  assert.deepEqual(planes.results[0].action, { type: "plane", q: "N123AA" });
  assert.match(planes.results[0].subtitle, /in view$/);
  assert.match(planes.note ?? "", /in view \(the planes the map has loaded here, not the world\)/);
  assert.ok(!planes.results.some((r) => r.scope === "anywhere"), "an exact in-view hit needs no anywhere lookup");

  const far = searchMap("N777XY", SRC).groups.find((g) => g.kind === "plane");
  assert.ok(far);
  assert.equal(far.results.length, 1);
  assert.equal(far.results[0].scope, "anywhere");
  assert.deepEqual(far.results[0].action, { type: "plane", q: "N777XY" });
  // a plain word is not sent to the plane finder; a tail, callsign or 6-character hex is
  assert.equal(searchMap("AMERICAN", SRC).groups.find((g) => g.kind === "plane"), undefined);
  assert.equal(searchMap("CHICAGO", SRC).groups.find((g) => g.kind === "plane"), undefined);
  assert.equal(searchMap("ABC123", SRC).groups.find((g) => g.kind === "plane")?.results[0].scope, "anywhere");
  assert.equal(searchMap("A0B1C2", SRC).groups.find((g) => g.kind === "plane")?.results[0].scope, "anywhere");
  // callsign and hex both work; a hex needs at least its start
  assert.equal(searchMap("UAL9", SRC).groups.find((g) => g.kind === "plane")?.results[0].title, "UAL9");
  assert.equal(searchMap("A1B2", SRC).groups.find((g) => g.kind === "plane")?.results[0].title, "AAL123");
});

test("satellite: the catalogue's own search; absent and said so when the catalogue is not loaded", () => {
  const a = searchMap("ISS", SRC);
  const sats = a.groups.find((g) => g.kind === "satellite");
  assert.ok(sats);
  assert.equal(sats.results[0].title, "ISS (ZARYA)");
  assert.deepEqual(sats.results[0].action, { type: "satellite", index: 0 });
  assert.equal(sats.icon, null, "no registry symbol for satellites, and none is made up");
  const b = searchMap("starlink", SRC).groups.find((g) => g.kind === "satellite");
  assert.equal(b?.count, 2);
  assert.equal(searchMap("25544", SRC).groups.find((g) => g.kind === "satellite")?.results[0].subtitle, "NORAD 25544");
  const off = searchMap("ISS", { ...SRC, satCatalog: null });
  assert.equal(off.groups.find((g) => g.kind === "satellite"), undefined);
  assert.ok(off.unavailable.some((u) => /^satellites \(turn on the Satellites layer/.test(u)));
});

test("airport: by code, by name and by city, flying to the reference point", () => {
  const a = searchMap("JFK", SRC);
  const ap = a.groups.find((g) => g.kind === "airport");
  assert.ok(ap);
  assert.equal(ap.results[0].title, "JFK · John F. Kennedy Intl");
  assert.deepEqual(ap.results[0].action, { type: "airport", code: "JFK", lat: 40.6413, lon: -73.7781 });
  assert.equal(ap.icon, "vt-airport");
  assert.ok(searchMap("o'hare", SRC).groups.some((g) => g.kind === "airport"));
  assert.ok((searchMap("chicago", SRC).groups.find((g) => g.kind === "airport")?.count ?? 0) >= 2);
});

test("ambiguity: 'DAL' is Delta, Dallas Love Field and DAL400 in view — all three, exact matches first, kind order on ties", () => {
  const a = searchMap("DAL", SRC);
  const kinds = a.groups.map((g) => g.kind);
  assert.deepEqual(kinds.slice(0, 2), ["airline", "airport"]);
  assert.ok(kinds.includes("plane"));
  assert.equal(a.groups[0].results[0].title, "Delta");
  assert.equal(a.groups[1].results[0].title, "DAL · Dallas Love Field");
  // the keyboard walks the groups in that order
  assert.equal(flatResults(a)[0].title, "Delta");
});

test("ranking inside a kind: exact before starts-with before word before contains", () => {
  assert.deepEqual(["UPS", "UPSX", "A UPS", "XUPSX"].map((t) => matchScore(t, "UPS")), [3, 2, 1, 0.5]);
  assert.equal(matchScore("AB", "ABC"), 0);
  assert.equal(matchScore(null, "A"), 0);
});

test("empty and too short: no groups; the unavailable kinds are still stated", () => {
  assert.deepEqual(searchMap("", SRC).groups, []);
  assert.deepEqual(searchMap(" a ", SRC).groups, []);
  assert.ok(searchMap("", SRC).unavailable.some((u) => u.startsWith("ships")));
  assert.deepEqual(searchMap("zzqqx", SRC).groups.filter((g) => g.kind !== "plane"), []);
});

test("keyboard: '/' and Ctrl/Cmd-K focus the field unless another field has focus; arrows wrap", () => {
  assert.equal(isSearchHotkey({ key: "/" }, "BODY", false), true);
  assert.equal(isSearchHotkey({ key: "k", ctrlKey: true }, "DIV", false), true);
  assert.equal(isSearchHotkey({ key: "K", metaKey: true }, null, false), true);
  assert.equal(isSearchHotkey({ key: "/" }, "INPUT", false), false);
  assert.equal(isSearchHotkey({ key: "/" }, "DIV", true), false);
  assert.equal(isSearchHotkey({ key: "k" }, "BODY", false), false);
  assert.deepEqual([moveActive(-1, 3, 1), moveActive(2, 3, 1), moveActive(0, 3, -1), moveActive(-1, 3, -1), moveActive(0, 0, 1)], [0, 0, 2, 2, -1]);
});

test("ship: the lookup's hits become a Ships group with registry icons by class; old positions say so; one ship carries a Replay target", async () => {
  const { shipHits } = await import("./shipFind.js");
  const { replayTargetOf } = await import("./searchReplay.js");
  const hits = shipHits({
    at: 0, query: "OHIO RIVER", enabled: true, recent_s: 300,
    snapshot: { held: 100, fresh: 90, newest_at: null, age_s: 3, window_s: 1200 },
    rows: [["366999002", "OHIO RIVER", -94.8, 29.6, 80, 600]],
  });
  const a = searchMap("OHIO RIVER", { ...SRC, ships: hits, shipNote: "from 90 ships" });
  const g = a.groups.find((x) => x.kind === "ship");
  assert.ok(g);
  assert.equal(g.count, 1);
  assert.equal(g.note, "from 90 ships");
  assert.equal(g.results[0].icon, "vt-tanker");
  assert.equal(g.results[0].subtitle, "MMSI 366999002 · tanker · position 10 min old");
  assert.ok(!a.unavailable.some((u) => u.startsWith("ships")), "asked: ships are not listed as unavailable");
  assert.deepEqual(replayTargetOf(flatResults(a)), { kind: "ship", mmsi: "366999002", label: "OHIO RIVER" });
  // one plane in view: its Replay target is the plane's hex
  const p = searchMap("N123AA", SRC);
  assert.deepEqual(replayTargetOf(flatResults(p)), { kind: "plane", hex: "a1b2c3", label: "AAL123" });
  // a plane in view AND a ship: no single target, no Replay entry
  assert.equal(replayTargetOf(flatResults(searchMap("N123AA", { ...SRC, ships: hits }))), null);
});

test("Replay: a plane without a real icao24 hex gets no Replay entry (the Time Machine would refuse it)", async () => {
  const { replayTargetOf } = await import("./searchReplay.js");
  const a = searchMap("TST0", { ...SRC, planesInView: [{ icao24: "fx0", callsign: "TST0" }] });
  assert.equal(a.groups.find((g) => g.kind === "plane")?.results[0].replay, null);
  assert.equal(replayTargetOf(flatResults(a)), null);
});
