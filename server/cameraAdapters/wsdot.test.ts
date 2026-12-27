import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseWsdot, wsdotAdapter, wsdotRouteRef } from "./wsdot";
import { arcgisQueryAll, hostOf } from "./arcgis";
import { CAMERA_ADAPTERS } from "./index";

const here = path.dirname(new URL(import.meta.url).pathname);
const fixture = JSON.parse(fs.readFileSync(path.join(here, "wsdot.fixture.json"), "utf8"));

test("wsdot: real fixture — WSDOT-hosted stills only, verbatim coordinates, stable ids", () => {
  const cams = parseWsdot(fixture);
  // 9 fixture rows: TripCheck (ODOT) and NPS stills are other owners' -> dropped
  assert.equal(cams.length, 7);
  assert.ok(!cams.some((c) => /tripcheck|nps\.gov/.test((c as { still_url: string }).still_url)));
  const c = cams.find((x) => x.source_id === "1003")!;
  assert.equal(c.id, "wsdot:1003");
  assert.equal(c.src_lat, 45.65942800000005);
  assert.equal(c.src_lon, -122.66589799999997);
  assert.equal(c.name, "I-5 at MP 3.2: Main St");
  assert.equal(c.road?.ref, "I-5");
  assert.equal(c.still_url, "https://images.wsdot.wa.gov/sw/005vc00320.jpg");
  assert.equal(c.still_update_s, 300);
});

test("wsdot: undocumented CompassDirection is never turned into a heading or a travel direction", () => {
  for (const c of parseWsdot(fixture)) {
    assert.equal(c.heading_deg, null);
    assert.equal(c.heading_field, null);
    assert.equal(c.road?.travel_direction, null);
    assert.deepEqual(c.sensors, []);
  }
  // the fixture's "(View West)" camera is coded W, the evidence row for the decision
  assert.ok(parseWsdot(fixture).some((c) => /View West/.test(c.name)));
});

test("wsdot: route refs from the title; junk dropped", () => {
  assert.equal(wsdotRouteRef("SR 433 at MP 0.9: Lewis and Clark Bridge"), "SR 433");
  assert.equal(wsdotRouteRef("US 12 at MP 97.2: West Morton"), "US 12");
  assert.equal(wsdotRouteRef("I-90 at MP 11: 142nd Pl SE"), "I-90");
  assert.equal(wsdotRouteRef("Hyak Looking East"), null);
  assert.deepEqual(parseWsdot(null), []);
  assert.deepEqual(parseWsdot({ features: [{ attributes: { OBJECTID: 1, ImageURL: "https://images.wsdot.wa.gov/a.jpg" }, geometry: { x: 0, y: 0 } }] }), []);
  assert.deepEqual(parseWsdot({ features: [{ attributes: { OBJECTID: 1, ImageURL: "http://images.wsdot.wa.gov/a.jpg" }, geometry: { x: -122, y: 47 } }] }), [], "plain http refused");
});

test("arcgis helper: pages until exceededTransferLimit clears; ArcGIS error bodies throw", async () => {
  const urls: string[] = [];
  const pages = [
    { features: [{ attributes: { a: 1 } }, { attributes: { a: 2 } }], exceededTransferLimit: true },
    { features: [{ attributes: { a: 3 } }] },
  ];
  const f = (async (u: string) => { urls.push(u); return new Response(JSON.stringify(pages[urls.length - 1])); }) as unknown as typeof fetch;
  const all = await arcgisQueryAll(f, "https://x.test/FeatureServer/0", { pageSize: 2 });
  assert.equal(all.length, 3);
  assert.equal(urls.length, 2);
  assert.match(urls[1], /resultOffset=2/);
  assert.match(urls[0], /outSR=4326/);
  const bad = (async () => new Response(JSON.stringify({ error: { message: "Invalid token" } }))) as unknown as typeof fetch;
  await assert.rejects(arcgisQueryAll(bad, "https://x.test/FeatureServer/0"), /Invalid token/);
  assert.equal(hostOf("https://Images.WSDOT.wa.gov/x.jpg"), "images.wsdot.wa.gov");
  assert.equal(hostOf("http://images.wsdot.wa.gov/x.jpg"), null);
});

test("wsdot: registered, low-volume budget", () => {
  assert.ok(CAMERA_ADAPTERS.includes(wsdotAdapter));
  assert.ok(wsdotAdapter.catalogTtlMs >= 60 * 60_000);
  assert.ok(wsdotAdapter.stillRatePerSec <= 1);
});
