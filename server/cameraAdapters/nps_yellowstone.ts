/**
 * Yellowstone National Park webcams: the nine still cameras the National Park
 * Service publishes on nps.gov/yell/learn/photosmultimedia/webcams.htm, each a
 * fixed image address on nps.gov that NPS replaces "every 30-60 seconds" (its
 * own words). US government work, public domain.
 *
 * A FIXED LIST, because the page has no data feed and the NPS API returns stock
 * photos, not the camera's own frame. NOT INCLUDED: the Old Faithful live
 * stream, which NPS offers only inside its page.
 *
 * POSITIONS: NPS API /webcams, read 2026-12-25. It puts the two North Entrance
 * cameras and the north-east Mount Washburn camera in the town of West
 * Yellowstone; those three use the North Entrance (Roosevelt Arch, OpenStreetMap)
 * and the position NPS gives the other Mount Washburn camera.
 * HEADING: names like "Northeastern View" are not degrees, so none is drawn.
 */

import type { CameraAdapter, IngestedCamera } from "../cameras";

const IMAGE_BASE = "https://www.nps.gov/webcams-yell/";
const NORTH: [number, number] = [45.0295, -110.70867];
const WEST: [number, number] = [44.658671, -111.097227];
const EAST: [number, number] = [44.489854, -110.001113];
const WASHBURN: [number, number] = [44.797329, -110.433854];

export const YELLOWSTONE_CAMERAS: Array<[file: string, name: string, at: [number, number]]> = [
  ["mammoth_arch", "North Entrance, out of the park", NORTH],
  ["mammoth_electric", "North Entrance, Electric Peak", NORTH],
  ["mammoth_parade", "Mammoth Hot Springs, Travertine Terraces", [44.976473, -110.69973]],
  ["washburn_ne", "Mount Washburn, northeastern view", WASHBURN],
  ["washburn_sw", "Mount Washburn, southern view", WASHBURN],
  ["west_gate", "West Entrance, out of the park", WEST],
  ["west_into", "West Entrance, into the park", WEST],
  ["east_out", "East Entrance, out of the park", EAST],
  ["east_in", "East Entrance, into the park", EAST],
];

/** Two cameras on one mast: the second is drawn a few metres east so both can be tapped. */
const APART_DEG = 0.0004;

export function yellowstoneCameras(): IngestedCamera[] {
  const used = new Map<string, number>();
  return YELLOWSTONE_CAMERAS.map(([file, name, [lat, lon]]) => {
    const key = `${lat},${lon}`, n = used.get(key) ?? 0;
    used.set(key, n + 1);
    const x = lon + n * APART_DEG;
    return {
      id: `nps_yellowstone:${file}`, source: "nps_yellowstone", source_id: file, name: `Yellowstone: ${name}`,
      src_lat: lat, src_lon: x, lat, lon: x,
      snapped: false, snap_m: null, snap_ref: null,
      heading_deg: null, heading_field: null, road: null, stream_url: null,
      in_service: true, still_update_s: 60, sensors: [], record_at: null,
      still_url: `${IMAGE_BASE}${file}.jpg`,
    };
  });
}

export const npsYellowstoneAdapter: CameraAdapter = {
  id: "nps_yellowstone",
  label: "Yellowstone National Park webcams",
  credit: "National Park Service, Yellowstone National Park",
  commercial_ok: true,
  terms_url: "https://www.nps.gov/aboutus/disclaimer.htm",
  catalogTtlMs: 24 * 3600_000,
  minStillIntervalMs: 60_000,
  stillRatePerSec: 1,
  stillBurst: 9,
  roadSnap: false,
  fetchCatalog: async () => yellowstoneCameras(),
};
