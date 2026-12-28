# Following a plane over 3D terrain (2026-12-28)

Owner, 9:24 AM ET, with a photo of the live map tilted, following PDT5982 at 11,325 ft with its altitude
curtain, filed route and terrain on: "And everything is very laggy".

Earlier timings (map_opening, tilted_map) moved the camera by script, with no plane followed and no mouse
over the map. Both gaps hid a cost.

## A. The height of the ground
`map.queryTerrainElevation` calls MapLibre's `getElevationForLngLat`, which finds every ground tile in view
(`coveringTiles`, from the top of the tile tree) only to learn the deepest zoom, then reads one number.
Who asks while a plane is followed with terrain on:

| asks | how many | how often |
|---|---|---|
| the track and its curtain (`paintTrack`) | up to 6,000. Points off screen have no ground tile, and a 0 is never remembered, so they are all asked again each time | each new position, 5 s apart at least |
| the planned route (`computePlanDatum`) | up to 1,536 | every 2 s, up to 30 times, while ground tiles are missing along it (they always are off screen) |
| the moving ends, tag, marker, seam | about 3 to 20 | each frame |

Measured with MapLibre's own code in Node on a server, ground heights made up (so the cost of finding a
tile's height is left out; the real one is higher), tilt 66, the camera's center up at the plane:

| window, zoom | track, 5,857 points | route, 1,536 points | 16 points in a frame |
|---|---|---|---|
| 1538x743, 11 | 1,100 to 2.8 ms | 282 to 0.6 ms | 2.8 to 0.0 ms |
| 1538x743, 13 | 1,065 to 2.6 ms | 285 to 0.6 ms | 2.8 to 0.0 ms |
| 2560x1305, 13 | 1,386 to 2.3 ms | 360 to 0.7 ms | 3.6 to 0.0 ms |
| 412x780, 13 | 901 to 2.4 ms | 237 to 0.6 ms | 2.4 to 0.0 ms |

The page stands still for that long. FIX: the deepest zoom is kept until the camera, the terrain or a tile
changes. The answers are the same numbers.

## B. What is under the mouse
Every clickable layer has a "mouse came in" and a "mouse went out" listener, and MapLibre asks the picture once for
each on every mouse move: 94 questions with 47 such layers. With terrain on each question reads the graphics
chip back at least twice, and the first of them waits for the chip to finish drawing. FIX: one question
for all layers per mouse move, one read per spot. Same layers entered and left at the same moves.

## Checked on the live map (Dec 28, 10:20 to 10:50 AM ET, owner's laptop, Chrome)
The same page with the fix switched on and off, back to back; every pair was run twice.

Following an airliner: tilt 66, zoom 9.9, terrain, curtain and filed route on, tracks of 813 to 1,038 points:

| window, live version | frames a second | stops over 0.2 s | longest stops |
|---|---|---|---|
| 2560x1305, v1.0.1867, without | 5.0 and 7.6 | 8 and 9 in 20 s | 1,529 and 827 ms |
| the same, with | 10.9 and 13.2 | 1 and 0 | 289 and 137 ms |
| 1081x2047 (phone size), v1.0.1870, without | 8.3 and 8.1 | 6 and 6 in 15 s | 433 and 471 ms |
| the same, with | 10.3 and 9.8 | 0 and 0 | 101 and 115 ms |

300 heights asked both ways at one moment: none differ. A private jet with NO filed route shows no stops either way,
so the route's questions every 2 s are the larger part.

Mouse moves over uptown, tilt 64, zoom 10.2, 24 layers on (48 questions a move), 2560x1249:

| | median | 9 in 10 under | longest |
|---|---|---|---|
| without | 617 and 570 ms | 825 and 873 ms | 1,504 ms |
| with | 28 and 25 ms | 45 and 35 ms | 86 ms |

The hand cursor was the same at all 32 spots.

## Left
About 20 ms of page work a frame outside the map's own drawing while a plane is followed (phone size): the
follow camera's `jumpTo` 6, height questions 4, the route curtain's frame work 3, one read of `clientWidth` that forces a
page layout 4. The rest of a track rebuild (samples, time zones, geometry) is about 20 ms and stays.
