import { test } from "node:test";
import assert from "node:assert/strict";
import { darkShipCounts, zoneRows, type DarkShipStats } from "./darkShips.ts";

const D: DarkShipStats = {
  window_hours: 72, vessels_seen: 1204, gap_events: 18, identity_candidates: 3, loiter_events: 5,
  zones: [{ id: "b", name: "Beta" }, { id: "a", name: "Alpha" }, { id: "c", name: "Gamma" }],
  loiter_by_zone: { b: 0, a: 0, c: 5 },
};

test("the four figures are the server's own, in the order the page reads them", () => {
  assert.deepEqual(darkShipCounts(D).map((c) => c.value), [1204, 18, 3, 5]);
  assert.ok(darkShipCounts(D).every((c) => c.label && c.note));
});

test("every watched area is listed, busiest first, then by name", () => {
  assert.deepEqual(zoneRows(D).map((z) => [z.name, z.ships]), [["Gamma", 5], ["Alpha", 0], ["Beta", 0]]);
});

test("an answer without the area counts, or with an area nobody named, still reads", () => {
  assert.deepEqual(zoneRows({ ...D, loiter_by_zone: undefined }).map((z) => z.ships), [0, 0, 0]);
  assert.deepEqual(zoneRows({ ...D, zones: undefined }).map((z) => z.name), ["c", "a", "b"]);
  assert.deepEqual(darkShipCounts({} as DarkShipStats).map((c) => c.value), [0, 0, 0, 0]);
});
