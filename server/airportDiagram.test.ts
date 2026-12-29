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
test("not placed, with the reason: nothing to place it by, turned on its page, corners that don't fit, runways off the page", () => {
  assert.match(placeDiagram(chart({ vp: false }), ends).reason, /no drawn runway/);
  assert.match(placeDiagram(chart({ page: " /Rotate 90" }), ends).reason, /turned/);
  // stretched east to west: the scale along and across the runways no longer agrees
  assert.match(placeDiagram(chart({ gpts: [LAT[0], LON[0] - 0.03, LAT[0], LON[1] + 0.03, LAT[1], LON[1] + 0.03, LAT[1], LON[0] - 0.03] }), ends).reason, /does not fit/);
  assert.match(placeDiagram(chart({ gpts: [36, -80, 36, -79.95, 36.04, -79.95, 36.04, -80] }), ends).reason, /off the chart/);
  assert.match(placeDiagram(Buffer.from("not a pdf"), ends).reason, /could not be read/);
  for (const f of [placeDiagram(chart({ vp: false }), ends), placeDiagram(chart(), [])]) assert.ok(!f.placed && !f.corners && !f.ends.length);
});

/** the FAA's own way: no corners, black runway strips, a half minute grid whose labels are not text; `d` moves only the grid */
function drawn(o: { grid?: boolean; d?: number; tilt?: number; skip?: string } = {}): Buffer {
  const kx = 134.51, ky = 163.92, X = (lon: number) => 174.34 + (lon + 80.95) * 60 * kx, Y = (lat: number) => 309.5 + (lat - 35 - 13 / 60) * 60 * ky;
  const t = ((o.tilt ?? 0) * Math.PI) / 180, rot = (x: number, y: number) => [200 + (x - 200) * Math.cos(t) - (y - 300) * Math.sin(t), 300 + (x - 200) * Math.sin(t) + (y - 300) * Math.cos(t)];
  const q: string[] = [];
  for (const [a, b] of [["01L", "19R"], ["01R", "19L"], ["36", "18"]]) {
    if (a === o.skip) continue;
    const [p, r] = [a, b].map((id) => { const e = ends.find((z) => z.id.endsWith(id)); assert.ok(e); return [X(e.lon), Y(e.lat)]; });
    const n = Math.hypot(r[0] - p[0], r[1] - p[1]), ux = (2 * (r[1] - p[1])) / n, uy = (-2 * (r[0] - p[0])) / n;
    q.push([[p[0] + ux, p[1] + uy], [r[0] + ux, r[1] + uy], [r[0] - ux, r[1] - uy], [p[0] - ux, p[1] - uy]].map(([x, y], i) => `${rot(x, y).map((v) => v.toFixed(2)).join(" ")} ${i ? "l" : "m"}`).join(" ") + " h f");
  }
  q.push("18 45 351 504 re S 60 200 9 90 re f"); // the chart's frame, and a taxiway that is no runway
  if (o.grid !== false) {
    const d = o.d ?? 0;
    for (const m of [58, 57.5, 57, 56.5, 56]) q.push(`${(X(-80 - m / 60) + d).toFixed(2)} 90 m ${(X(-80 - m / 60) + d).toFixed(2)} 470 l S`);
    for (const m of [12, 13, 14]) q.push(`40 ${(Y(35 + m / 60) + d).toFixed(2)} m 340 ${(Y(35 + m / 60) + d).toFixed(2)} l S`);
  }
  const body = q.join("\n");
  return Buffer.from(`%PDF-1.4\n1 0 obj\n<< /Type /Page /MediaBox [0 0 387.36 594] /Contents 2 0 R >>\nendobj\n2 0 obj\n<< /Length ${body.length} >>\nstream\n${body}\nendstream\nendobj\n%%EOF\n`, "latin1");
}
test("a chart without corners is placed by its drawn runways and printed grid", () => {
  const d = placeDiagram(drawn(), ends);
  assert.equal(d.placed, true, d.reason); assert.match(d.reason, /printed latitude and longitude lines/);
  const e = d.ends.find((q) => q.id.endsWith("19R")); assert.ok(e);
  assert.ok(Math.hypot(e.x - 33.77, e.y - 394.25) < 0.15, `${e.x}, ${e.y}`); // where the real chart has it
  assert.ok(d.crop && d.crop.x0 === 19 && d.crop.x1 > 345, "inside the printed frame, wide enough for the ramps");
  const bare = placeDiagram(drawn({ grid: false }), ends);
  assert.equal(bare.placed, true, bare.reason); assert.match(bare.reason, /by the chart's drawn runways/);
});
test("a drawing that does not agree with the published runways is not placed", () => {
  assert.match(placeDiagram(drawn({ skip: "36" }), ends).reason, /do not match/);
  assert.match(placeDiagram(drawn({ tilt: 5 }), ends).reason, /do not match/);
});
test("no ramp reaches onto a runway or taxiway C or D, where planes stop and wait", () => {
  for (const a of KCLT.areas) {
    if (!a.box) continue;
    const [s, w, n, e] = a.box; assert.ok(s < n && w < e);
    // east runway with its taxiways: about -80.9365 to -80.9334 at its south end, further west to the north
    assert.ok(w >= -80.9335 || e <= -80.9364, `${a.key} is on one side of the east runway`);
  }
});
