# Dams layer: imagery alignment check (2026-12-16)

Layer `dams` (USACE National Inventory of Dams public national file, 92,521 points; scripts/dams_build.py).

Method: 26 dams from the built tiles' source (`dams.geojsonseq`), seed 20261216: 21 chosen across the
dataset (large arch, large concrete/gravity, large embankment, zoom-gate-4, small High and Significant
hazard, small Low hazard, Undetermined hazard, a hydroelectric-purpose dam, one with no type) and 5 at
random. For each, the Esri World Imagery z18 tile containing the point plus its 8 neighbours
(`server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{y}/{x}`, web-mercator tile
maths from the published lon/lat) was fetched, a crosshair drawn at the point's pixel, and the image read.
"Visible" = the crosshair sits on the dam structure (crest, face, spillway or abutment) within ~25 m.

| # | NID ID | Dam | Type | Hazard | Sample | Result |
|---|---|---|---|---|---|---|
| 1 | NM00251 | Santa Cruz Dam | Arch | H | large arch | visible at point (on the crest) |
| 2 | CA00102 | Milliken | Arch | H | large arch | visible, ~10 m (left abutment of the arch) |
| 3 | TN08903 | Cherokee Dam | Concrete | H | large concrete | visible at point (on the crest) |
| 4 | OR00616 | McNary Lock and Dam | Concrete | H | large concrete | visible at point (on the crest) |
| 5 | PA00111 | Shenango Dam | Gravity | H | large concrete | visible at point (spillway section) |
| 6 | CA00772 | Lake Wohlford | Earth | H | large embankment | visible at point (crest, at the abutment) |
| 7 | CA10108 | Martis Creek Dam | Earth | H | large embankment | visible, ~15 m (on the downstream face) |
| 8 | IA01338 | Maffitt Reservoir Dam | Earth | H | gate 4 | NOT visible: point is in open water of the reservoir, no dam within ~170 m |
| 9 | WY00645 | Windy Draw | Earth | H | gate 4 | visible, ~10 m (embankment beside the pond) |
| 10 | TX06688 | McClellan Creek WS SCS Site 4 | Earth | L | gate 4 | visible at point (on the crest) |
| 11 | CA01361 | Agua Chinon | Earth | H | small High | visible, ~10 m (debris-basin embankment) |
| 12 | MO30022 | Hough Park Dam | Earth | H | small High | visible at point (on the crest) |
| 13 | TX01872 | Fin-Feather Lake Dam | Earth | H | small High | visible at point (embankment along the lake) |
| 14 | UT53228 | Wolf Creek Water Conservancy District | Earth | S | small Significant | NOT visible: point on a subdivision road; no dam or pond in view (possibly a buried or covered reservoir) |
| 15 | OR00724 | Olson Reservoir (Mark) | Earth | S | small Significant | visible, ~5-10 m (pond embankment) |
| 16 | OK30030 | Victor Oswald GSS #1 | (none) | L | small Low | ambiguous: near an eroded gully with a small dark feature; structure not identifiable |
| 17 | TN01905 | Miller Lake Dam | Earth | L | small Low | visible, ~10 m (pond's lower edge, tree-covered) |
| 18 | MN00846 | Halverson Farm Pond | Earth | L | small Low | ambiguous: point on the pond's edge; embankment not identifiable |
| 19 | VA107075 | Shanondale Road Dam | Earth | U | Undetermined | visible, ~10 m (pond corner by the outlet) |
| 20 | CA10204 | Whiskeytown Dam | Earth | H | hydroelectric purpose | visible, ~25 m (downstream face below the crest road) |
| 21 | SCD03537 | Ramsey Pond Dam | (none) | H | no type | visible at point (pond embankment under the road) |
| 22 | ND00853 | Vanberkom Dam | Earth | L | random | offset ~50 m: point in the water, embankment to the south-east |
| 23 | VT00214 | Hurricane Lower Reservoir | Earth | S | random | visible, ~5-10 m (at the basin's outlet) |
| 24 | MS02640 | Simmons Pond Dam | Earth | L | random | visible, ~5 m (outlet end of the pond) |
| 25 | IA02673 | English Bench Watershed Site 8 | Earth | L | random | NOT visible: forest track; the NID publishes this point to 2 decimals (43.43, -91.45, ~1 km) |
| 26 | TX03489 | Rush Creek WS SCS Site 10 Dam | Earth | H | random | visible, ~15 m (downstream slope) |

## Result

- On the dam within ~25 m: 20 of 26 (77%). Within ~50 m: 21 of 26 (81%).
- Of the 5 random picks: 3 visible, 1 offset ~50 m, 1 not visible (the 2-decimal point).
- Large dams (gates 0 and 4, 10 sampled): 9 of 10 on the structure; the miss marks the reservoir.
- Ambiguous (2) are small farm-pond / grade-stabilisation structures where the embankment cannot be
  told apart at z18; they are not counted as hits.

## What the layer does about it

- No class of features was dropped: misses are spread across classes, and the NID publishes a single
  point per dam that is sometimes the reservoir or an abutment, not the crest.
- Position confidence is carried per feature (`pq`, decimals the NID published): 3,243 points published
  to 2 decimals or fewer (~1 km or worse) are drawn faded and their card reads "Position approximate";
  the card of every other dam states the 20-of-26 result and that a point may mark the reservoir.
- Coordinates are NAD83 as published (sub-metre from WGS84 in CONUS; not shifted).

Imagery: Esri World Imagery (viewed for this check only; no tiles stored in the repo).
