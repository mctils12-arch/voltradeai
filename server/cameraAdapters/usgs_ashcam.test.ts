import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseAshcam, ashcamOwnerAllowed, ashcamHeading, usgsAshcamAdapter } from "./usgs_ashcam";
import { CAMERA_ADAPTERS } from "./index";

const fixture = JSON.parse(fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "usgs_ashcam.fixture.json"), "utf8"));
const NOW = 1797410400 * 1000; // 2026-12-16 ~08:40Z, when the fixture was saved

test("ashcam: real fixture keeps only government cameras with a current image, coordinates verbatim", () => {
  const cams = parseAshcam(fixture, NOW);
  assert.deepEqual(cams.map((c) => c.source_id).sort(), ["aniakchak_ansl", "kilauea-f1-cam", "kingSalmon-W", "msh-dome"]);
  const msh = cams.find((c) => c.source_id === "msh-dome")!;
  assert.equal(msh.id, "usgs_ashcam:msh-dome");
  assert.equal(msh.src_lat, 46.27527);
  assert.equal(msh.src_lon, -122.21826);
  assert.equal(msh.road, null);
  assert.deepEqual(msh.sensors, []);
  for (const c of cams) assert.match(c.still_url!, /^https:\/\/volcview\.wr\.usgs\.gov\/ashcam-api\/images\//);
});

test("ashcam: bearingDeg is the facing direction; 0 is a placeholder -> not published", () => {
  const cams = parseAshcam(fixture, NOW);
  const ks = cams.find((c) => c.source_id === "kingSalmon-W")!;
  assert.equal(ks.heading_deg, 277);
  assert.equal(ks.heading_field, "bearingDeg");
  assert.match(ks.name, /FAA camera/);
  const an = cams.find((c) => c.source_id === "aniakchak_ansl")!;
  assert.equal(an.heading_deg, null);
  assert.equal(an.heading_field, null);
  assert.equal(ashcamHeading(0), null);
  assert.equal(ashcamHeading("350"), 350);
  assert.equal(ashcamHeading(null), null);
});

test("ashcam: third-party (non-.gov) cameras, 0,0 rows, imageless and stale cameras are dropped", () => {
  assert.equal(ashcamOwnerAllowed(""), true);
  assert.equal(ashcamOwnerAllowed("https://cvo-valve.wr.usgs.gov/msh/x.jpeg"), true);
  assert.equal(ashcamOwnerAllowed("https://www.timberlinelodge.com/snowcameras/summit.jpg"), false);
  assert.equal(ashcamOwnerAllowed("test"), false);
  const ids = parseAshcam(fixture, NOW).map((c) => c.source_id);
  for (const gone of ["baker-cascadia", "falsePass-NW", "Akun_Island-NW", "akunIsland-N"]) assert.ok(!ids.includes(gone), gone);
});

test("ashcam: registered, never road-snapped, public-domain", () => {
  assert.ok(CAMERA_ADAPTERS.includes(usgsAshcamAdapter));
  assert.equal(usgsAshcamAdapter.roadSnap, false);
  assert.equal(usgsAshcamAdapter.commercial_ok, true);
  assert.deepEqual(parseAshcam(null), []);
});
