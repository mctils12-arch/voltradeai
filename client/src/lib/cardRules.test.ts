// Run: npx tsx --test client/src/lib/cardRules.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { backView, hasLandFacts, layerOfCard, plainTitle, trailIsFor } from "./cardRules.js";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf-8");

test("titles are plain text, and a name that starts with a letter or a number is left alone", () => {
  assert.equal(plainTitle("⚓ EVER GIVEN"), "EVER GIVEN");
  assert.equal(plainTitle("✈ N843S"), "N843S");
  assert.equal(plainTitle("⚠ Flood Warning"), "Flood Warning");
  assert.equal(plainTitle("☢️ Site"), "Site");
  for (const t of ["ISS (ZARYA)", "9 DE JULIO", "#1 HIGHWAY", "MS \"ANNA\"", "København"]) assert.equal(plainTitle(t), t);
});

test("a card closes with its layer: its buttons would do nothing", () => {
  assert.equal(layerOfCard({ kind: "satellite" }), "orbital_sats");
  assert.equal(layerOfCard({ kind: "space_junk" }), "space_junk");
  assert.equal(layerOfCard({ kind: "vessel", trailId: "366999001" }), "vessels");
  assert.equal(layerOfCard({ kind: "vessel" }), "cable_ships");
  assert.equal(layerOfCard({ kind: "aircraft", trailId: "abc" }), null, "planes keep their own rules");
  assert.match(page, /const id = d && layerOfCard\(d\);/);
});

test("empty ground folds an open card; the Starlink report opens only when no other card is open", () => {
  const at = page.indexOf('if (detailRef.current && detailRef.current.kind !== "coverage") return;');
  assert.ok(at > 0 && at < page.indexOf('title: "Starlink coverage"'), "asked before the report is worked out");
  assert.ok(at > page.indexOf("if (own != null) { focusSat(own, e); return; }"), "a tap on a satellite still opens it");
});

test("land facts are for things on land", () => {
  for (const k of ["vessel", "satellite", "space_junk"]) assert.equal(hasLandFacts(k), false, k);
  for (const k of ["site", "powerplant", "port", "aircraft"]) assert.equal(hasLandFacts(k), true, k);
  assert.match(page, /const land = hasLandFacts\(detail\.kind\);/);
  for (const v of ["hazardsReady", "showFloodZone", "showCancerCounty"]) assert.match(page, new RegExp(`const ${v} = land && `), v);
});

test("a ship's trail is drawn only while that ship's card is the one open", () => {
  const ship = { kind: "vessel", trailKind: "vessels", trailId: 366999001 };
  assert.equal(trailIsFor(ship, "vessels", "366999001"), true, "the feed may give the number as a number");
  assert.equal(trailIsFor(ship, "vessels", "1"), false);
  assert.equal(trailIsFor({ kind: "port" }, "vessels", "366999001"), false);
  assert.equal(trailIsFor(null, "vessels", "366999001"), false);
  assert.match(page, /if \(kind !== "aircraft" && !trailIsFor\(detailRef\.current, kind, String\(id\)\)\) return \{ note: "" \};/, "a read that lands late paints nothing");
});

test("the way back: near by for a ship, from well above for junk", () => {
  assert.deepEqual(backView({}, 3, 9000), { zoom: 7.5 });
  assert.deepEqual(backView({}, 10, 40), { zoom: 10 }, "never further out than the reader is");
  assert.deepEqual(backView({ altM: 800_000 }, 3, 8000), { zoom: 3, pitch: 0 }, "already well above it");
  const close = backView({ altM: 800_000 }, 6, 1000);
  assert.equal(close.zoom, 5, "camera at 1,000 km and the piece at 800: one step out puts it at 2,000");
  assert.equal(backView({ altM: 36_000_000 }, 2, 16_000).zoom, 0, "as far out as the map goes");
  assert.match(page, /"aircraft", "satellite", "vessel", "space_junk"/, "ships and junk have the edge arrow too");
});
