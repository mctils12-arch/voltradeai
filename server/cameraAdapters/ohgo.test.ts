import { test } from "node:test";
import assert from "node:assert/strict";
import { parseOhgo, makeOhgoAdapter, ohgoAdapter, ohgoHeading, ohgoBound } from "./ohgo";
import { CAMERA_ADAPTERS } from "./index";

// Schema-shaped rows built from OHGO's published swagger (CameraApiResult /
// Camera / CameraView). NOT a live pull: no OHGO key in the session.
const SAMPLE = {
  links: [], lastUpdated: "2026-12-16T09:00:00Z", totalPageCount: 1, totalResultCount: 2, currentResultCount: 2,
  results: [
    { links: [], id: "00000000000001", latitude: 39.96, longitude: -82.99, location: "I-71 at 5th Ave", description: "Fixed and PTZ cameras",
      cameraViews: [
        { direction: "North", smallUrl: "https://itscameras.dot.state.oh.us/images/A/small.jpg", largeUrl: "https://itscameras.dot.state.oh.us/images/A/large.jpg", mainRoute: "I-71" },
        { direction: "PTZ", smallUrl: "https://itscameras.dot.state.oh.us/images/B/small.jpg", largeUrl: "https://itscameras.dot.state.oh.us/images/B/large.jpg", mainRoute: "I-71" },
        { direction: "Southbound", smallUrl: "https://evil.test/c.jpg", largeUrl: "https://evil.test/c.jpg", mainRoute: "I-71" },
      ] },
    { links: [], id: "00000000000002", latitude: 41.5, longitude: -81.69, location: "I-90 at E 9th", description: "", cameraViews: [
      { direction: "Westbound", smallUrl: "https://itscameras.dot.state.oh.us/images/D/small.jpg", largeUrl: "", mainRoute: "I-90" },
    ] },
    { id: "bad", latitude: 0, longitude: 0, cameraViews: [{ direction: "N", largeUrl: "https://itscameras.dot.state.oh.us/x.jpg" }] },
  ],
};

test("ohgo: documented facing direction -> heading for plain compass values only", () => {
  const cams = parseOhgo(SAMPLE);
  assert.deepEqual(cams.map((c) => c.id), ["ohgo:00000000000001-0", "ohgo:00000000000001-1", "ohgo:00000000000002-0"]);
  assert.equal(cams[0].heading_deg, 0);
  assert.equal(cams[0].heading_field, "cameraViews.direction");
  assert.equal(cams[0].still_url, "https://itscameras.dot.state.oh.us/images/A/large.jpg", "large still preferred");
  assert.equal(cams[1].heading_deg, null, "PTZ has no fixed position");
  assert.equal(cams[1].heading_field, null);
  assert.equal(cams[2].heading_deg, null, "a carriageway word is not a bearing");
  assert.equal(cams[2].road?.travel_direction, "Westbound");
  assert.equal(cams[2].still_url, "https://itscameras.dot.state.oh.us/images/D/small.jpg");
  assert.equal(cams[0].record_at, "2026-12-16T09:00:00.000Z");
  for (const c of cams) assert.deepEqual(c.sensors, []);
  assert.equal(ohgoHeading("north east"), 45);
  assert.equal(ohgoHeading("SW"), 225);
  assert.equal(ohgoHeading("Northbound"), null);
  assert.equal(ohgoHeading(""), null);
  assert.equal(ohgoBound("EASTBOUND"), "Eastbound");
  assert.deepEqual(parseOhgo({ nope: 1 }), []);
});

test("ohgo: no key -> no upstream call; key goes in the Authorization header, never the URL", async () => {
  let calls = 0; let auth = ""; let url = "";
  const f = (async (u: string, init?: RequestInit) => { calls++; url = u; auth = new Headers(init?.headers).get("authorization") ?? ""; return new Response(JSON.stringify(SAMPLE)); }) as unknown as typeof fetch;
  assert.deepEqual(await makeOhgoAdapter({}).fetchCatalog(f), []);
  assert.equal(calls, 0);
  const cams = await makeOhgoAdapter({ OHGO_API_KEY: "abc" }).fetchCatalog(f);
  assert.equal(calls, 1);
  assert.equal(auth, "APIKEY abc");
  assert.ok(!url.includes("abc"));
  assert.equal(cams.length, 3);
});

test("ohgo: registered", () => {
  assert.ok(CAMERA_ADAPTERS.includes(ohgoAdapter));
  assert.equal(ohgoAdapter.commercial_ok, true);
});
