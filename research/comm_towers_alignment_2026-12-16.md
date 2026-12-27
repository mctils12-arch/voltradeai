# Communication towers (FCC ASR): position check against imagery, 2026-12-16

Layer `comm_towers`, built by `scripts/comm_towers_build.py` from the FCC's ASR weekly complete file
of 2026-12-13 (160,607 constructed or granted registrations).

## Method

27 structures from the built file: 19 picked to spread over the seven structure classes and two
height bands (one per class x band, then more at random from the built set), the tallest, 2 granted
ones, and 6 drawn at random from everything (seed 20261216; one of them granted). For each, the Esri World Imagery tiles at z18 around the point (3 x 3 tiles, standard
web-mercator tile math, `.../World_Imagery/MapServer/tile/18/{y}/{x}`) were cropped to 400 x 400 px
(about 170-200 m across, 0.41-0.52 m per pixel) centred on the registered point, a ring drawn around
the point (not over it), and each crop looked at by eye. "Visible at point" = the structure (its base,
compound, or the foot of its shadow) is inside the ring. Offsets are estimated from the pixel distance
to the nearest structure that matches the registration's type.

Imagery dates are unknown (Esri composite); a structure built after the imagery, or taken down before
the registration was updated, reads "not visible" without the record being wrong.

## Results

| # | why | reg | type | height (m) | state | status | result |
|---|-----|-----|------|-----------:|-------|--------|--------|
| 0 | spread | 1017371 | TOWER | 44.1 | NY | C | not visible at point; an antenna field with masts 30-90 m away |
| 1 | spread | 1229703 | LTOWER | 78.6 | PA | C | visible at point (lattice tower and compound) |
| 2 | spread | 1200355 | GTOWER | 57.3 | TX | C | visible at point (guyed mast, shadow, compound) |
| 3 | spread | 1330298 | GTOWER | 91.4 | MO | C | not visible (open field) |
| 4 | spread | 1325482 | MTOWER | 42.7 | GA | C | visible at point (compound in a forest clearing) |
| 5 | spread | 1302239 | MTOWER | 96.0 | MO | C | visible at point (monopole pad and shadow) |
| 6 | spread | 1062206 | BTWR | 40.8 | NY | C | visible at point (on the building) |
| 7 | spread | 1049067 | BTWR | 76.8 | TX | C | not visible (houses and trees) |
| 8 | spread | 1008089 | 6TA6 | 46.6 | NY | C | offset ~70 m (AM array: element bases 70-80 m north and south of the point) |
| 9 | spread | 1062366 | 3TA1 | 62.7 | CT | C | offset ~30 m (AM array mast and shadow) |
| 10 | spread | 1020748 | TANK | 29.0 | NY | C | on a building roof; the tank cannot be confirmed from above |
| 11 | spread | 1279356 | TANK | 63.7 | MN | C | offset ~30 m (water tower centre east of the point) |
| 12 | spread | 1263067 | (blank) | 60.6 | KS | C | visible at point (guyed tower compound) |
| 13 | spread | 1058759 | (blank) | 91.0 | NE | C | not visible (campus lawn) |
| 14 | spread | 1038731 | TOWER | 627.8 | ND | C | offset ~20 m (the KVLY mast base by its building) |
| 15 | granted | 1321507 | POLE | 16.7 | AZ | G | an object at the point; cannot be confirmed (granted) |
| 16 | granted | 1300056 | MTOWER | 45.7 | TX | G | not visible (scrap yard; granted, may not be built) |
| 17 | spread | 1004434 | TOWER | 67.0 | MI | C | offset ~35 m (tower and guy-anchor paths north-east) |
| 18 | spread | 1293067 | MTOWER | 60.6 | MS | C | visible at point (monopole and shadow) |
| 19 | spread | 1295082 | LTOWER | 43.0 | AR | C | not confirmable (parking lot by a building) |
| 20 | spread | 1050433 | GTOWER | 92.6 | TX | C | visible at point (compound) |
| 21 | random | 1334258 | POLE | 22.9 | CA | G | not confirmable (industrial lot; granted) |
| 22 | random | 1254673 | TOWER | 109.7 | MS | C | not visible (tree cover) |
| 23 | random | 1046070 | LTOWER | 97.5 | NJ | C | visible at point (lattice tower and shadow) |
| 24 | random | 1052672 | GTOWER | 98.8 | TX | C | visible at point (compound) |
| 25 | random | 1284049 | GTOWER | 95.1 | MS | C | visible at point (compound and mast shadow) |
| 26 | random | 1298627 | MTOWER | 60.7 | MI | C | visible at point (monopole pad and shadow) |

## Hit rate

- Constructed structures (24): **12 visible at the point (50%)**; 4 more within ~35 m (67% within
  35 m); 1 AM array element ~70 m off (71% within 70 m); 7 not visible or not confirmable (2 rooftops or
  lots where a small structure cannot be told from above, 5 with nothing visible).
- Of the 6 random draws: 4 visible at the point, 1 not confirmable (granted), 1 not visible (trees).
- Granted structures (3): none confirmable, as expected for "approved, not reported built".

## What the layer does with this

- The card's Position row says the point is the registered one (NAD83, 0.1 arc-second), states this
  check's numbers and that a structure can be tens of metres away.
- AM array elements (class `array`): labelled **position approximate** on the card; both sampled
  elements were 30-70 m from a visible mast, consistent with registrations that carry the array's
  reference point.
- Granted structures draw faded (opacity 0.5) and the card says they may not exist.
- No class was dropped: the misses are spread over classes, not concentrated in one.
