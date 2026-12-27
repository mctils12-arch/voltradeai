import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseNcdot, ncdotAdapter, ncdotInService } from "./ncdot";
import { CAMERA_ADAPTERS } from "./index";

const here = path.dirname(new URL(import.meta.url).pathname);
const fixture = JSON.parse(fs.readFileSync(path.join(here, "ncdot.fixture.json"), "utf8"));

test("ncdot: real fixture — ids = NCDOT CameraId, verbatim coordinates and device names", () => {
  const cams = parseNcdot(fixture);
  assert.equal(cams.length, fixture.features.length);
  const c = cams.find((x) => x.id === "ncdot:5135")!;
  assert.equal(c.name, "CCTV10-I485-30.1O_I85");
  assert.equal(c.src_lat, 35.35311);
  assert.equal(c.src_lon, -80.73711);
  assert.equal(c.road?.ref, "I-485");
  assert.equal(c.road?.locality, null, "NCDOT County field failed spot checks; not shown");
  assert.equal(c.in_service, true);
  assert.equal(c.still_url, "https://cfms.services.ncdot.gov/snapshots/chan-5135_h.jpg");
});

test("ncdot: NCDOT's own statuses decide in-service; out-of-service cameras are kept", () => {
  const cams = parseNcdot(fixture);
  assert.equal(cams.find((x) => x.source_id === "5137")!.in_service, false, "image Unavailable");
  assert.equal(cams.find((x) => x.source_id === "5295")!.in_service, false, "Active Disconnected");
  assert.equal(cams.find((x) => x.source_id === "5707")!.in_service, false, "Inactive, no image");
  assert.equal(cams.find((x) => x.source_id === "5707")!.still_url, null);
  assert.equal(cams.find((x) => x.source_id === "5764")!.in_service, true, "Active Not Streaming still has a recent image");
  assert.equal(ncdotInService("Active Streaming", "Stale"), true);
  assert.equal(ncdotInService("Unknown", "Recent"), false);
});

test("ncdot: no heading from the device code's bound letter; foreign hosts refused", () => {
  for (const c of parseNcdot(fixture)) {
    assert.equal(c.heading_deg, null);
    assert.equal(c.road?.travel_direction, null);
    assert.deepEqual(c.sensors, []);
  }
  const bad = JSON.parse(JSON.stringify(fixture));
  bad.features[0].attributes.ImageUrl = "https://evil.test/chan-5135_h.jpg";
  bad.features.push(bad.features[1]);
  const cams = parseNcdot(bad);
  assert.equal(cams.length, fixture.features.length, "duplicate CameraId dropped");
  assert.equal(cams[0].still_url, null);
  assert.equal(cams[0].in_service, false);
  assert.deepEqual(parseNcdot(undefined), []);
});

test("ncdot: registered", () => {
  assert.ok(CAMERA_ADAPTERS.includes(ncdotAdapter));
});
