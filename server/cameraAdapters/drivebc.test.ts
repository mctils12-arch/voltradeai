import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseDriveBc, parseCsv, driveBcHeading, drivebcAdapter } from "./drivebc";
import { CAMERA_ADAPTERS } from "./index";

const csv = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "drivebc.fixture.csv"), "utf8");

test("drivebc: real catalogue rows, coordinates verbatim, heading from orientation (the caption's 'looking …')", () => {
  const cams = parseDriveBc(csv);
  assert.equal(cams.length, 4);
  const c = cams[0];
  assert.equal(c.id, "drivebc:999");
  assert.equal(c.name, "Haney Bypass - SE");
  assert.equal(c.src_lat, 49.211874);
  assert.equal(c.src_lon, -122.602518);
  assert.equal(c.heading_deg, 135);
  assert.equal(c.heading_field, "orientation");
  assert.deepEqual(c.road, { ref: "BC 7", travel_direction: null, locality: "Lower Mainland" });
  assert.equal(c.still_url, "https://www.drivebc.ca/images/999.jpg");
  assert.equal(cams[1].heading_deg, 90);
  assert.deepEqual(c.sensors, []);
});

test("drivebc: orientation contradicted by the caption by more than 45 degrees -> heading not published", () => {
  assert.equal(driveBcHeading("NE", "Highway 16 at the ferry terminal on Haida Gwaii, looking south at ferry ramp."), null);
  assert.equal(driveBcHeading("NW", "Highway 3B ... looking north."), 315, "one compass point apart: kept");
  assert.equal(driveBcHeading("N", "no phrase here"), 0);
  assert.equal(driveBcHeading("", "looking north"), null);
  assert.equal(driveBcHeading("SW", "Highway 99 at Bayshore Drive, looking southbound."), 225);
});

test("drivebc: CSV quoting, junk rows, foreign image host", () => {
  assert.deepEqual(parseCsv('"a","b,c"\r\n"1","say ""hi"""\n'), [["a", "b,c"], ["1", 'say "hi"']]);
  const head = '"id","camName","links_imageURL","highway_number","caption","region_name","orientation","latitude","longitude"\n';
  const cams = parseDriveBc(head + '"5","X","https://evil.test/5.jpg","1","","R","N","49","-123"\n"x","Y","","","","","N","49","-123"\n"6","Z","","","","","N","0","0"\n');
  assert.equal(cams.length, 1);
  assert.equal(cams[0].still_url, "https://www.drivebc.ca/images/5.jpg");
  assert.deepEqual(parseDriveBc(""), []);
});

test("drivebc: registered, OGL-BC credit", () => {
  assert.ok(CAMERA_ADAPTERS.includes(drivebcAdapter));
  assert.match(drivebcAdapter.credit, /Open Government Licence – British Columbia/);
});
