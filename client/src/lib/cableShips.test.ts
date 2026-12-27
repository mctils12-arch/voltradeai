// Cable ships RAW overlay (client/src/lib/cableShips.ts). Run: npx tsx --test client/src/lib/cableShips.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  cableShipFeatures, cableShipDetail, CABLE_SHIP_ICON, CABLE_SHIP_ICON_LAYOUT, CABLE_SHIP_ICON_PAINT, CABLE_SHIP_LAYER,
} from "./cableShips.ts";
import { iconNames } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const ROW = { mmsi: "228041600", name: "Pierre de Fermat", ais_name: "PIERRE DE FERMAT", lat: 48.38, lon: -4.47, sog: 0.14, cog: 92,
              received_at: Date.UTC(2026, 11, 8, 21, 0), qid: "Q101922094", imo: "9694505", identity: "MMSI 228041600 from Wikidata Q101922094" };

test("features: one registry symbol per well-formed row, heading = course, identity carried", () => {
  const fs = cableShipFeatures({ vessels: [ROW, { ...ROW, mmsi: "12" }, { ...ROW, mmsi: "265098000", lat: Number.NaN }] }) as any[];
  assert.equal(fs.length, 1);
  assert.deepEqual(fs[0].geometry.coordinates, [-4.47, 48.38]);
  assert.equal(fs[0].properties.icon, CABLE_SHIP_ICON);
  assert.equal(fs[0].properties.heading, 92);
  assert.equal(fs[0].properties.kts, 0.1);
  assert.equal(fs[0].properties.qid, "Q101922094");
  assert.deepEqual(cableShipFeatures(null), []);
  assert.ok(iconNames().includes(CABLE_SHIP_ICON));
});

test("the symbol layer the generic live-points layer builds from these options is valid", () => {
  const layer = { id: `${CABLE_SHIP_LAYER}-sym`, type: "symbol", source: CABLE_SHIP_LAYER, layout: CABLE_SHIP_ICON_LAYOUT, paint: CABLE_SHIP_ICON_PAINT };
  assert.deepEqual(validateStyleMin({ version: 8, sources: { [CABLE_SHIP_LAYER]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [layer] } as never), []);
});

test("the card names the ship by its numbers and the source of that identity, gives the time received, and never says repair", () => {
  const props = (cableShipFeatures({ vessels: [ROW] }) as any[])[0].properties;
  const c = cableShipDetail(props);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f.Identity, "MMSI 228041600 from Wikidata Q101922094");
  assert.equal(f.Position, "as received at 2026-12-08 21:00 UTC (AIS)");
  assert.equal(f["Speed over ground"], "0.1 kn");
  assert.equal(c.title, "Cable ship Pierre de Fermat");
  assert.ok(!/repair/i.test(c.title + c.subtitle + JSON.stringify(c.facts)), "no repair wording in the title, subtitle or facts");
  assert.match(c.body, /no repair or fault is inferred/);
  assert.equal(c.sourceUrl, "https://www.wikidata.org/wiki/Q101922094");
});

test("the generic live-points layer keys its delta cursor and back-off by layer id, so cable ships never share the vessels' cursor", () => {
  const src = readFileSync(path.resolve(here, "../pages/datamap.tsx"), "utf8");
  const start = src.indexOf("const wireLivePoints = useCallback(");
  const body = src.slice(start, src.indexOf("\n  }, [", start));
  assert.match(body, /id: "aircraft" \| "vessels" \| "cable_ships";/);
  // every cursor read / write goes through [id]; the back-off is created per call
  assert.ok(/sinceRef\.current\[id\]/.test(body) && !/sinceRef\.current\["vessels"\]/.test(body));
  assert.match(body, /const backoff = createPollBackoff\(\);/);
  assert.match(body, /fetch\(`\/api\/data\/\$\{id\}\?\$\{q\}`/);
  // the cable-ships call site
  assert.match(src, /wireLivePoints\(\{\s*id: "cable_ships",/);
});
