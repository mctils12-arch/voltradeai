import { test } from "node:test";
import assert from "node:assert/strict";
import { CameraService, setRoadSnapper, type CameraAdapter, type IngestedCamera } from "./cameras";

// roadSnap:false — a volcano or buoy camera watches no road, so the road
// snap step must never move it, even when a snapper is installed.
function cam(id: string): IngestedCamera {
  return {
    id: `${id}:1`, source: id, source_id: "1", name: "c", src_lat: 46.2, src_lon: -122.2, lat: 46.2, lon: -122.2,
    snapped: false, snap_m: null, snap_ref: null, heading_deg: null, heading_field: null, road: null,
    stream_url: null, in_service: true, still_update_s: null, sensors: [], record_at: null, still_url: null,
  };
}
function adapter(id: string, roadSnap?: boolean): CameraAdapter {
  return {
    id, label: id, credit: id, commercial_ok: true, terms_url: "https://example.test", catalogTtlMs: 60_000,
    minStillIntervalMs: 60_000, stillRatePerSec: 1, stillBurst: 1, roadSnap, async fetchCatalog() { return [cam(id)]; },
  };
}

test("roadSnap:false keeps the published position; default adapters still snap", async () => {
  setRoadSnapper({ nearest: (lat, lon) => ({ lat: lat + 0.0001, lon, distance_m: 11, ref: "way/9" }) });
  try {
    const svc = new CameraService([adapter("road"), adapter("volc", false)], { log: () => {} });
    const { cameras } = await svc.catalog();
    const road = cameras.find((c) => c.source === "road")!;
    const volc = cameras.find((c) => c.source === "volc")!;
    assert.equal(road.snapped, true);
    assert.equal(volc.snapped, false);
    assert.equal(volc.lat, 46.2);
    assert.equal(volc.snap_m, null);
  } finally {
    setRoadSnapper(null);
  }
});
