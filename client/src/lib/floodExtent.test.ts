import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FLOOD_ATTRIBUTION, FLOOD_LEGEND, GIBS_FLOODS, floodNote } from "./floodExtent";
import { gibsTileUrl } from "./gibs";

const page = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");

test("the flood layer asks for the picture NASA still makes, on the same tile grid", () => {
  assert.equal(gibsTileUrl(GIBS_FLOODS, "2026-12-28"),
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_Combined_Flood_3-Day/default/2026-12-28/GoogleMapsCompatible_Level9/{z}/{y}/{x}.png");
  assert.doesNotMatch(page, /MODIS_Combined_Flood/, "NASA ended it on 2026-12-16");
});

test("the legend names each colour of the picture, and the row says the date and what gray is", () => {
  assert.deepEqual(FLOOD_LEGEND.map((c) => c.color), ["#31d3f4", "#ffff00", "#ff1e1e", "#b0b0b0"]);
  assert.match(floodNote("2026-12-28"), /2026-12-28 \(UTC\).*VIIRS.*Gray was not seen/);
  assert.match(FLOOD_ATTRIBUTION, /VIIRS/);
  for (const use of ["FLOOD_LEGEND.map(", "attribution: FLOOD_ATTRIBUTION", "floodNote(floodsDate)", "useGibsDateClamp(GIBS_FLOODS,"]) assert.ok(page.includes(use), use);
});
