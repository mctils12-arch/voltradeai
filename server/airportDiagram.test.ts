// The FAA airport diagram placed on the ground (server/airportDiagram.ts). The chart here is a small
// made-up PDF with real GeoPDF corners round KCLT's real runway ends; no FAA file is in the repo.
// Run: npx tsx --test server/airportDiagram.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { placeDiagram } from "./airportDiagram";
import { specEnds } from "./airportArrivals";
import { KCLT } from "./arrivalLog";

const ends = specEnds(KCLT);
const LAT = [35.193, 35.235], LON = [-80.975, -80.925];
/** page points of a position, on a 400 x 600 page whose map box is 20..380 by `box` */
const BOX = [20, 60, 380, 430];
const at = (lat: number, lon: number) => [BOX[0] + ((lon - LON[0]) / (LON[1] - LON[0])) * 360, BOX[1] + ((lat - LAT[0]) / (LAT[1] - LAT[0])) * 370];
function chart(o: { gpts?: number[]; page?: string; vp?: boolean } = {}): Buffer {
  const g = o.gpts ?? [LAT[0], LON[0], LAT[0], LON[1], LAT[1], LON[1], LAT[1], LON[0]];
  const vp = o.vp === false ? "" : ` /VP [ << /Type /Viewport /BBox [${BOX.join(" ")}] /Measure << /Type /Measure /Subtype /GEO /GPTS [${g.join(" ")}] /LPTS [0 0 1 0 1 1 0 1] >> >> ]`;
  return Buffer.from(`%PDF-1.4\n1 0 obj\n<< /Type /Page /MediaBox [0 0 400 600] /Contents 2 0 R${o.page ?? ""}${vp} >>\nendobj\n2 0 obj\n<< /Length 0 >>\nstream\n\nendstream\nendobj\n%%EOF\n`, "latin1");
}

test("a chart whose corners fit the runways is placed: ends, crop and ground corners agree with each other", () => {
  const d = placeDiagram(chart(), ends);
  assert.equal(d.placed, true, d.reason); assert.equal(d.ends.length, 6); assert.ok(d.crop && d.corners && d.page);
  const r = ends.find((e) => e.id.endsWith("01L")), p = d.ends.find((e) => e.id === r?.id); assert.ok(r && p);
  const want = at(r.lat, r.lon); assert.ok(Math.hypot(p.x - want[0], p.y - want[1]) < 0.05);
  for (const e of d.ends) assert.ok(e.x > d.crop.x0 && e.x < d.crop.x1 && e.y > d.crop.y0 && e.y < d.crop.y1, `${e.id} is inside the crop`);
  const [tl, , br] = d.corners, back = at(tl[1], tl[0]), low = at(br[1], br[0]);
  assert.ok(Math.hypot(back[0] - d.crop.x0, back[1] - d.crop.y1) < 0.1 && Math.hypot(low[0] - d.crop.x1, low[1] - d.crop.y0) < 0.1);
});
test("not placed, with the reason: no corners, turned on its page, corners that don't fit, runways off the page", () => {
  assert.match(placeDiagram(chart({ vp: false }), ends).reason, /no map corners/);
  assert.match(placeDiagram(chart({ page: " /Rotate 90" }), ends).reason, /turned/);
  // stretched east to west: the scale along and across the runways no longer agrees
  assert.match(placeDiagram(chart({ gpts: [LAT[0], LON[0] - 0.03, LAT[0], LON[1] + 0.03, LAT[1], LON[1] + 0.03, LAT[1], LON[0] - 0.03] }), ends).reason, /do not fit/);
  assert.match(placeDiagram(chart({ gpts: [36, -80, 36, -79.95, 36.04, -79.95, 36.04, -80] }), ends).reason, /off the chart/);
  assert.match(placeDiagram(Buffer.from("not a pdf"), ends).reason, /could not be read/);
  for (const f of [placeDiagram(chart({ vp: false }), ends), placeDiagram(chart(), [])]) assert.ok(!f.placed && !f.corners && !f.ends.length);
});
