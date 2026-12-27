import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import path from "path";
import { parseIowaDot, iowaDotAdapter, iowaRecordAt } from "./iowadot";
import { CAMERA_ADAPTERS } from "./index";

const here = path.dirname(new URL(import.meta.url).pathname);
const fixture = JSON.parse(fs.readFileSync(path.join(here, "iowadot.fixture.json"), "utf8"));

test("iowadot: real fixture — one camera per view, ids = Iowa DOT's still stem, verbatim coordinates", () => {
  const cams = parseIowaDot(fixture);
  assert.equal(cams.length, fixture.features.length);
  const qc = cams.find((c) => c.source_id === "qctv34hd")!;
  assert.equal(qc.id, "iowadot:qctv34hd");
  assert.equal(qc.src_lat, fixture.features[0].geometry.y);
  assert.equal(qc.src_lon, fixture.features[0].geometry.x);
  assert.equal(qc.road?.ref, "I-74");
  assert.equal(qc.stream_url, "https://video.iowadot.gov/hls/quadcities/qctv34lb/playlist.m3u8");
  assert.equal(qc.record_at, "2026-12-15T12:42:58.000Z");
  const rwis = cams.filter((c) => /^RWIS_36-/.test(c.source_id));
  assert.equal(rwis.length, 2, "two lenses at one RWIS site = two cameras");
  assert.equal(rwis[0].src_lat, rwis[1].src_lat);
  assert.match(rwis[1].name, /RWIS - IA 149 MM 0 @ Ottumwa — R36: US 34 East/);
  assert.equal(rwis[0].stream_url, null);
  const ra = cams.find((c) => c.source_id === "RA35SB31-Exit")!;
  assert.equal(ra.name, "Parking Only: I-35 SB MM 31 near Osceola - Exit", "view name already carrying the site name is not doubled");
});

test("iowadot: no heading, no travel direction, no sensor from text or proximity", () => {
  for (const c of parseIowaDot(fixture)) {
    assert.equal(c.heading_deg, null);
    assert.equal(c.road?.travel_direction, null);
    assert.deepEqual(c.sensors, []);
    assert.match(c.still_url!, /^https:\/\/atmsqf\.iowadot\.gov\//);
  }
});

test("iowadot: foreign hosts refused, duplicates and junk dropped", () => {
  const bad = JSON.parse(JSON.stringify(fixture));
  bad.features[0].attributes.ImageURL = "https://evil.test/x.jpg";
  bad.features[1].attributes.VideoURL = "https://evil.test/v.m3u8";
  bad.features.push(JSON.parse(JSON.stringify(bad.features[2])));
  const cams = parseIowaDot(bad);
  assert.equal(cams.length, fixture.features.length - 1);
  assert.equal(cams.find((c) => c.source_id === "crtv43hd")!.stream_url, null);
  assert.deepEqual(parseIowaDot(null), []);
  assert.equal(iowaRecordAt(20261215, 5, -600), "2026-12-15T06:00:05.000Z");
  assert.equal(iowaRecordAt("x", 1, -600), null);
});

test("iowadot: registered with a CC BY credit", () => {
  assert.ok(CAMERA_ADAPTERS.includes(iowaDotAdapter));
  assert.equal(iowaDotAdapter.commercial_ok, true);
  assert.match(iowaDotAdapter.credit, /CC BY 4\.0/);
});
