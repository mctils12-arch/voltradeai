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

## Not yet checked
Neither has been tried on the live map in a real browser. The rest of a track rebuild (samples, time zones,
geometry) is about 20 ms on the same server and stays.
