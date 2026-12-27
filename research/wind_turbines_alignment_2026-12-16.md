# Wind turbines layer: position check against Esri World Imagery (2026-12-16)

Layer `wind_turbines` (U.S. Wind Turbine Database V9.1, 2026-09-28, read from
the USGS API 2026-12-16; 77,839 turbines). Method: 31 turbines picked with a
fixed seed (20261216): one random turbine in each of 20 states spread across
the country, one offshore turbine, one pre-1990 turbine, the three
low-location-confidence classes (two `t_conf_loc` 1, one `t_conf_loc` 2), and
6 random turbines from the whole table. For each, the 3x3 block of Esri World
Imagery tiles at z18 around the point
(`.../World_Imagery/MapServer/tile/18/{y}/{x}`, standard web-mercator tile
math) was stitched and the turbine's point marked with a 10 m ring, then read
by eye. "Base" = where the tower meets the ground (the start of the tower's
shadow), not the nacelle, which leans in the image with the view angle.

USWTDB states its own tolerance: points are "manually moved to the base of the
turbine with an estimated locational tolerance of 10 meters".

| # | why picked | case_id | state | project | conf_loc | result |
|---|---|---|---|---|---|---|
| 0 | spread TX | 3091528 | TX | Canadian Breaks | 3 | visible at point (tower base inside the ring) |
| 1 | spread IA | 3061003 | IA | O'Brien | 3 | visible at point |
| 2 | spread OK | 3032827 | OK | Elk City | 3 | visible at point |
| 3 | spread CA | 3007587 | CA | Tehachapi WRA (1982 turbine) | 3 | visible at point (small old turbine) |
| 4 | spread KS | 3139082 | KS | Wild Plains Wind | 3 | visible at point |
| 5 | spread IL | 3038803 | IL | Pioneer Trail | 3 | visible at point |
| 6 | spread MN | 3049054 | MN | Pleasant Valley | 3 | visible at point (image shows construction: blades on the ground) |
| 7 | spread CO | 3113855 | CO | Niyol Wind | 3 | visible at point |
| 8 | spread WY | 3111030 | WY | Cedar Springs II | 3 | visible at point |
| 9 | spread OR | 3103647 | OR | Leaning Juniper | 3 | visible at point |
| 10 | spread WA | 3019143 | WA | Big Horn | 3 | visible at point (~5 m) |
| 11 | spread NY | 3129712 | NY | Number Three Wind Farm | 3 | visible at point |
| 12 | spread PA | 3154407 | PA | Twin Ridges | 3 | visible at point |
| 13 | spread ME | 3052539 | ME | Bingham Wind | 3 | visible at point |
| 14 | spread HI | 3070115 | HI | Pakini Nui | 3 | offset ~8 m (base just NW of the point) |
| 15 | spread AK | 3123151 | AK | unknown, Bethel Census Area | 3 | NOT visible (tundra; small turbine, rotor not published; the Esri image may predate it or be too coarse) |
| 16 | spread NM | 3101702 | NM | Sagamore Wind | 3 | visible at point |
| 17 | spread ND | 3106089 | ND | Northern Divide (Burke) | 3 | offset ~15 m (base NW of the point; shadow/lean makes the base hard to place) |
| 18 | spread MI | 3097429 | MI | Polaris | 3 | NOT visible (bare field; USWTDB imaged it 2020-02-22, the Esri image appears older than the build) |
| 19 | spread IN | 3017988 | IN | Goodland I | 3 | visible at point |
| 20 | offshore | 3041854 | RI | Block Island | 3 | cannot check: Esri World Imagery has no imagery at sea at z18 (flat water colour) |
| 21 | pre-1990 | 3004129 | CA | Tehachapi WRA (1982) | 3 | visible at point |
| 22 | conf_loc 1 | 3143108 | TX | unknown, Throckmorton County | 1 | nothing standing (scrub) — consistent with "location not confirmed" |
| 23 | conf_loc 1 | 3133524 | NM | unknown, Torrance County | 1 | a cleared construction pad, no turbine — consistent with the label |
| 24 | conf_loc 2 | 3142102 | WV | unknown, Grant County | 2 | a cleared pad between two standing turbines, none at the point — consistent with "pad, not confirmed standing" |
| 25 | random | 3134890 | TX | Diversion Wind (2024) | 3 | NOT visible (scrub; the Esri image appears to predate the 2024 build) |
| 26 | random | 3017380 | NY | Noble Ellenburg | 3 | offset ~7 m (inside tolerance) |
| 27 | random | 3121763 | SD | Day County Wind Project | 3 | visible at point |
| 28 | random | 3104464 | TX | Elbow Creek Wind Farm | 3 | visible at point |
| 29 | random | 3083761 | CO | Rush Creek I | 3 | visible at point |
| 30 | random | 3087520 | TX | Stella | 3 | visible at point |

## Hit rate

- Confirmed-location turbines (`t_conf_loc` 3), 28 checked: **24 of 28 (86%)
  show the turbine at the point**, 23 within ~10 m and 1 at ~15 m. Of the
  24 where a turbine is visible in the Esri image, **24 of 24 (100%)** sit
  within ~15 m of the point. The 4 misses are 3 places where no turbine is in
  the Esri image (Alaska tundra, a 2020 Michigan build, a 2024 Texas build:
  the basemap image looks older than the turbine) and 1 offshore turbine with
  no imagery at sea. None of the misses showed a turbine somewhere else
  nearby: no position error was found.
- Random subset (6, #25-#30): 5 of 6 visible, all 5 within ~10 m (4 at the
  point, 1 at ~7 m); #25 is not in the basemap image.
- Low-confidence classes (`t_conf_loc` 1 and 2), 3 checked: 0 standing
  turbines, which is what the source's confidence says.

## What the layer does with this

- `t_conf_loc` 1 or 2 (715 turbines) are drawn with their own HOLLOW turbine
  glyph and the legend row "location not confirmed in imagery"; the card says
  plainly that the turbine may not stand at the point (USWTDB's own
  definition). Nothing is dropped.
- Offshore turbines (112 confirmed) keep their own glyph; the card notes that
  the satellite basemap has no imagery at sea, so the point cannot be checked
  against the map's own picture.
- The card states USWTDB's 10 m tolerance and the image date the source used.
- A missing turbine on the basemap is usually the basemap's age, not the
  point: the card shows USWTDB's image date beside the year online.
