# Data centers layer: imagery alignment check (2026-12-16)

Layer `data_centers` (scripts/data_centers_build.py; OpenStreetMap via Overpass,
OSM base 2026-12-16T06:03Z). Each feature's drawn point (an outline: the point
inside the mapped outline the builder computes; a point element: OSM's own
position) was placed on Esri World Imagery at z18
(`World_Imagery/MapServer/tile/18/{y}/{x}`, 3 x 3 tiles stitched, 512 px crop
centred on the point, red crosshair at the point, 50 m scale bar), and each
crop was looked at. Imagery date and OSM edit date differ per site; a
building under construction in one and finished in the other is noted.

Sample: 31 features. 20 spread across the dataset (12 outlines and 8 points,
evenly spaced in longitude), 5 random (seed 20261216), and 6 more random point
elements (seed 7) because points are the weaker class.

| # | OSM | how mapped | place | name / operator | result |
|---|-----|-----------|-------|-----------------|--------|
| 0 | w1501805557 | outline | Hillsboro OR, US | Crane DC - Portland / Crane Data Centers | visible at point (large flat roof; site under construction around it) |
| 1 | w1121948176 | outline | north of Calgary AB, CA | unnamed | visible at point (long flat-roofed hall) |
| 2 | w1426525216 | outline | Red Oak TX, US | Compass Data Center | visible at point (hall between generator rows) |
| 3 | w1561981236 | outline | Lithia Springs GA, US | The Keep / Switch | visible at point (roof with cooling units) |
| 4 | w909455922 | outline | Ashburn VA, US | 42310 Thunderball Dr / True North Data Solutions | visible at point (on the hall, at the roof's spine) |
| 5 | w756382880 | outline | Branchburg NJ, US | Verizon Branchburg NEC / Verizon | visible at point (junction of the building's wings) |
| 6 | w1108073465 | outline | Dublin, IE | Amazon Web Services | visible at point (flat roof, generator yard south) |
| 7 | w74704589 | outline | Toulouse, FR | Oscar / Air France | visible at point (where the two halls join) |
| 8 | w162870888 | outline | Bettembourg, LU | ICT Campus DC 1.2 / LuxConnect | visible at point (roof plant area) |
| 9 | w1355695031 | outline | Høje-Taastrup, DK | CPH07 / Microsoft | visible at point (centre of a long hall) |
| 10 | w182749973 | outline | Toamasina, MG | unnamed (417 m2) | no z18 imagery ("Map data not yet available"); at z17 visible at point (small building) |
| 11 | w1188039057 | outline | Huizhou, CN | unnamed | visible at point (one hall of a campus) |
| 12 | n13604170383 | point | Vancouver, CA | VAN2 / Cologix | offset ~10-15 m: at the edge of a tower block, downtown (building lean in the imagery) |
| 13 | n7264976228 | point | West Lafayette IN, US | "Learning GIS!" | on a building (university hall); the name looks like a test edit, entry dubious |
| 14 | n13929489407 | point | Canelones, UY | DataCenter de Google Uruguay / Google | visible at point (corner of the large hall) |
| 15 | n8297362166 | point | Saint-Denis, FR | Datacenter RTE / RTE | visible at point (round building) |
| 16 | n11909918210 | point | Luzern, CH | Rechenzentrum Stollen Luzern / EWL AG | not visible: wooded slope; "Stollen" = tunnel, an underground facility |
| 17 | n1530992851 | point | Budapest, HU | operator ATW | on a building in a city block (cannot tell which part is the data center) |
| 18 | n12238485737 | point | Karachi, PK | "Sajjad Serves" | not visible: on a street in a dense residential area; entry dubious |
| 19 | n13508706521 | point | Guangzhou, CN | South China Normal University network centre | visible at point (campus building) |
| 20 | n13357674614 | point | Poitiers area, FR | Okantis | visible at point (green-roofed building) |
| 21 | w1180419924 | outline | Saint-Denis area, FR | unnamed | visible at point (large round data-center campus) |
| 22 | w256554229 | outline | Pécs, HU | Yettel Pécs MSc (79 m2) | visible at point (small telecom shelter by a tower) |
| 23 | w1495920404 | outline | Hayes, UK | Colt London 4 / Colt DCS | visible at point (roof plant) |
| 24 | w1443187163 | outline | Ashburn VA, US | CloudHQ LC3 / CloudHQ | visible at point (hall under construction) |
| x1 | n9806898938 | point | Edmonton, CA | The Internet Centre Inc | visible at point (flat-roofed building) |
| x2 | n7034747705 | point | Formosa, AR | Nodo FO - Red Capricornio | visible at point (small hut by a road: a fibre node) |
| x3 | n11224729504 | point | Bursa, TR | Medyabim Datacenter | on a building in a residential block |
| x4 | n13704677307 | point | Abu Dhabi, AE | Stargate AI DataCenter | not visible: open sand beside active construction (planned/under construction) |
| x5 | n4231017085 | point | Karlsruhe, DE | TelemaxX IPC2 | on a tall building (lean) |
| x6 | n5812546640 | point | Münster, DE | Rechenzentrum Citeq | visible at point (flat-roofed building) |

## Hit rate

- Outlines: 16 of 16 on the building or site at the drawn point (one at z17
  because Esri has no z18 tile there).
- Points: 12 of 15 on a building at or within ~15 m of the point; 3 not on
  any building (an underground tunnel facility, a street, a construction site).
  Two of the 15 carry names that look like test or junk edits.
- Overall: 28 of 31 (90%).

## What the layer does about it

- Outline features: the card says the position is "a point inside the
  building or site outline mapped in OSM". The builder places the point
  inside the outline even for L- and U-shaped halls (tested).
- Point features (811 of 5,041): the card labels the position "position
  approximate", says the point was placed by the mapper, and cites this check
  (3 of 15 on no building). They are kept, not dropped: most sit on the right
  building, and an underground or under-construction facility has no roof to
  sit on.
- Junk names are not filtered (no rule can tell them from real small sites
  without inventing one); the card always links the OSM element so a reader
  can see the edit history.
