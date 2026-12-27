# Ready-made Gaussian splat harvest: Charlotte, New York, London (2026-12-15)

Map Master Prompt Part 11 / Part 18 ("Ready-made splats first"), run of 2026-12-15.
Licence rule for this run (Mike, verbatim by voice: "it's not commercial yet, so just
build it"): keep CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA, MIT, public domain; reject
all-rights-reserved, "not stated" and ND. Every kept item must be registered in
`datacore/attributions.json` with `commercial_ok` before it appears on the map.

Method: SuperSplat search pages were rendered with a headless scrape; each scene page's
HTML was then read for its licence chip, `rel="license"` link, Download button, format,
size and splat count. Licences below come from those pages, not memory. Coordinates
are APPROXIMATE (landmark centroids), not a georeference: none of these scenes ships a
geo transform, so each needs a hand alignment (position, heading, scale, ground height)
before it can sit on the map. Not checked scene by scene: Polycam, Luma, teleportour,
Sketchfab (searches found no CC-licensed 3DGS there for these cities). FUNES's open
scenes (CC BY-NC) are Pompeii, Xiaoxitian, Ani and Van: none in these cities.

## Counts

| City | Found | Kept | Notes |
|---|---|---|---|
| London | 48 | 30 | all kept SuperSplat scenes are CC BY 4.0, downloadable (SOG) |
| New York | 25 | 1 (+4 on hold) | the one kept is a subway-car interior (cannot be placed on a map) |
| Charlotte | 0 | 0 | nothing in Charlotte; nearest NC scene (Battleship North Carolina, Wilmington) is CC BY-ND → rejected |

## London — kept (CC BY 4.0, superspl.at/scene/<id>)

| Scene | id | ≈ lat, lon | Creator | Splats / size | Kind |
|---|---|---|---|---|---|
| Artillery Passage | f4897475 | 51.517, -0.077 | artfletch | 5.0M / 181MB | street |
| Leake Street Graffiti Tunnel | de67a02f | 51.502, -0.114 | artfletch | 4.0M / 58MB | tunnel |
| Leake St Graffiti Grill | bb1b2f6e | 51.502, -0.114 | oh_scar | 0.8M / 13MB | small |
| Liverpool St Station South Entrance | 28d42d6a | 51.518, -0.082 | artfletch | 5.0M / 185MB | facade |
| Smithfield Grand Avenue | b10123ff | 51.520, -0.101 | artfletch | 6.0M / 221MB | street |
| Smithfield West Poultry Ave | e5a858e3 | 51.519, -0.103 | artfletch | 5.0M / 148MB | street |
| Aldgate Pump | 9af37453 | 51.513, -0.077 | meshyard | 2.9M / 68MB | monument |
| Aldgate Dragon | 4d9867a5 | 51.514, -0.075 | meshyard | 0.56M / 11MB | object |
| Museum of London Entrance | a8159bdb | 51.518, -0.097 | artfletch | 5.0M / 204MB | rotunda |
| St Olave Hart Street / Crypt | 77614a1b, e88b9f90 | 51.511, -0.079 | artfletch | 6.0M / 5.0M | interiors |
| Westminster Abbey Henry VII Chapel | c7cd3545 | 51.499, -0.127 | artfletch | 5.0M / 179MB | interior |
| Weston Cast Court, V&A | 066b582a | 51.497, -0.172 | artfletch | 10M / 478MB | interior |
| Kynance Mews | bad4d69b | 51.497, -0.187 | artfletch | 10M / 379MB | street |
| HMS Belfast Engine / Boiler rooms | 3560d96b, 8b87703b | 51.507, -0.081 | artfletch | 10M / 8.0M | ship interiors |
| Glengall Stairs | 600e1166 | 51.495, -0.027 | artfletch | 5.0M / 169MB | foreshore |
| Watchman's Hut | 23a665bf | 51.545, -0.094 | artfletch | 5.0M / 186MB | small structure |
| Peter the Great Mulberry Tree | 47082b5d | 51.484, -0.028 | artfletch | 5.0M / 186MB | tree |
| Marks Gate Anti-Aircraft Site | a0dc877b | 51.585, 0.12 | artfletch | 4.0M / 61MB | field site |
| New Inn Yard street art | be77a978 | 51.525, -0.079 | meshyard | 4.8M / 126MB | street |
| Natural History Museum / Entrance | b82db830, 82a4316b | 51.497, -0.176 | eggman | 3.0M / 1.0M | interior |
| "London Bridge" | c1706d30 | unverified which bridge | anz1956 | 2.2M / 68MB | verify before use |
| Harry Potter Studio (2) | d74ce6e8, ef9ea0dd | Leavesden | eggman | — | film set: kept by licence, but NOT a real London place → do not map |
| HF `stpete2/splat` (MIT tag): st_pauls, british_museum_photo, british_photo, buckingham_photo | — | St Paul's, British Museum, Buckingham Palace | stpete2 | 8–16MB .splat | CAVEAT: MIT is only the dataset-card tag; filenames match photo-tourism sets (crowd photos, mixed licences); low quality; not georeferenced → hold until provenance is checked |

London rejected (18): no licence stated and no download — ExCeL 6db9393e; Tower Bridge
56738a6e; MI6 ca437f31; Guildhall e11835b4; Borough b502dafb; Graffiti Tunnel 6713317b,
a7db0d2b; Cinema Museum 957d15e1, f6bb9abf; Coombe Conduit f4504ce9; Morning Above London
7691c305; London Street 2435790b (made from someone else's video); Dog and Shelter 487b1391;
NHM f2159bb0, 722cf495; Harry Potter 8dd6816c, 47d17b47. Also the 1930s Tower Bridge
single-photo AI reconstruction (no licence).

## New York

- KEEP (1): NYC Subway Car f77f366a (eggman, CC BY 4.0, 1.0M / 16MB) — a vehicle interior,
  not placeable on the map.
- HOLD (4, needs Mike): Skyfall-GS fused PLYs at huggingface.co/jayinnn/Skyfall-GS-ply —
  NYC_004 (World Financial Center ≈40.715,-74.016), NYC_010 (Union Square ≈40.735,-73.990),
  NYC_219, NYC_336 (Albany St ≈40.710,-74.018). Licence Apache-2.0 (permissive, but not on
  the run's list). HONESTY: generated from satellite imagery with diffusion-filled views —
  facades are partly invented, not a real capture; if ever shown it must be labelled a
  model estimate, never "photoreal capture".
- REJECT (20): no licence — Cloisters 38eadb32, South Ferry 4d256d82, Silver Towers
  f730e3c6, Soho ff092943, The Wooly 72b8c5ce, NYC 24cbb4f3, Brooklyn Broadway f6784b4b,
  4 New York Botanical Garden scenes, 7 Skyfall uploads on SuperSplat (no licence there);
  R-143 subway d5d2a27f is a Blender model (synthetic); "Ivin & Presley" 07aa3dd9 is a
  studio portrait, not a place.

## Charlotte — free multi-angle imagery for training our own

- Mapillary street photos (CC BY-SA 4.0; share-alike may carry to derived splats) are the
  only clearly free multi-angle source. Coverage density in uptown (≈35.220–35.235,
  -80.855…-80.835) is not measured yet: the API needs a token.
- Mecklenburg County GIS: downloads allowed with modification, but "does not support
  secondary distribution" and names no licence; no obliques offered.
- County obliques are EagleView/Pictometry under a vendor licence — not free. NC OneMap
  orthos are nadir only (not enough angles for splats).
- So: photoreal Charlotte splats are NOT reachable from free data today. The honest free
  path is 3D from USGS 3DEP lidar + OSM/Overture footprints textured with NAIP (Part 18).

## Choice per place (this run)

| Place | Ready-made splat | Build our own | Chosen |
|---|---|---|---|
| Charlotte | none | lidar/footprint 3D (free, not photoreal); splat training would need Mapillary density + GPU | lidar/footprint 3D — not built this run |
| New York | 1 interior (unplaceable) + 4 Apache-2.0 synthetic-ish | lidar/footprint 3D (NYC open lidar) | lidar/footprint 3D — not built this run; Skyfall held for Mike |
| London | 28 real CC BY 4.0 captures (street/landmark scale, commercial-OK) | EA lidar + footprints | the CC BY 4.0 SuperSplat scenes as landmark inserts once a georeferenced splat renderer exists |

NEXT SLICE (unblocked, multi-session): a splat custom layer in the shared render core
(client/src/render/, Law I–IV: one frame loop, GPU sort budget, abortable streamed SOG
from our CDN, teardown, VRAM cap), one London scene hand-georeferenced against EA lidar as
the pilot, `npm run bench:layers` before/after.
