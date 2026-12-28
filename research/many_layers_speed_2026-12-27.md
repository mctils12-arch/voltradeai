# Every layer on at once: what slows the map, and what was done (2026-12-27)

Ask (owner, 2026-12-27): turn every map layer on and find which ones slow it down; then: "I should be able to have all the layer on as well and have speed like no slow down".

## How it was measured

- **Machine**: Chrome on a Windows laptop, Intel Iris Xe, 4 threads, 8 GB: a real GPU (the 11-19 and scale-program numbers were software GL).
- **Site**: production v1.0.1792, all 279 layers the registry calls `live`, 3D terrain included. View 1280x529 at pixel ratio 1.5; "phone size" is the map alone at 412x780, pixel ratio 2.625, on the same laptop. **No phone was used.**
- **Frame time**: from the start of the animation frame to after a `gl.readPixels`, so the graphics chip's work is included.
- **"After"**: the code of `client/src/lib/manyLayers.ts`, bundled as built, installed into the production page at the same points `datamap.tsx` installs it. The branch itself was not deployed.
- **Sharpness**: full in every run. The page's own governor, which lowers the drawing resolution when frames are slow, was switched off (`vt-gov-off`), so no number here comes from a softer picture.
- **Limits**: the laptop was shared with other work; the same view moved by up to 3x between runs. Pairs were run one after the other. Counts and script time are steadier than frame time.
- **Not measured**: a real phone, other computers, the Moon and space views, camera video playback, six camera layers that wait for keys (ohgo, ga511, az511, nv511, id511, udot511), tank_fill (planned), single layers with terrain on. The table's "after" runs have fixes 1-5; fix 6 acts only on a still map and was measured on its own.

## Result: opening the map with all 279 layers on while moving it

Median ms per frame by time since opening (two runs each):

| | 20-30 s | 30-40 s | 40-50 s | frames in the first 50 s | longest freeze |
|---|---|---|---|---|---|
| computer, before | 506 / 356 | 462 / 468 | 410 / 485 | 76 / 103 | 9.1 / 3.4 s |
| computer, after | 76 / 126 | 71 / 151 | 88 / 114 | 325 / 156 | 1.3 / 2.3 s |
| phone size, before | 282 / 326 | 205 / 485 | 53* / 472 | 290* / 89 | 3.6 / 5.3 s |
| phone size, after | 107 / 155 | 99 / 108 | 80 / 97 | 247 / 212 | 2.3 / 2.6 s |

\* quieter laptop: this run reached its first idle at 38 s, which ends cause 1 by itself.

Two earlier openings "before" froze for 14.1 and 16.6 s in one piece.

Once everything has loaded and the map has been still, before and after are about the same (US view 59-141 ms, tilted Gulf coast 99-324 ms, run-to-run noise larger than the difference); only the source work is clearly lower (Gulf 25-55 -> 5-9 ms). **All layers on is not yet "no slowdown": it is about 7-15 frames a second on this laptop, against 50-70 with imagery only.** What is left is drawing (see "Left").

## Causes shared by all layers, largest first

1. **Every label placed again on every frame** until the map's first idle. 130-740 ms per frame. A visitor who moves the map while many saved layers load may not reach an idle: 36 s and 60+ s without one were seen. Same page, flag set: US 347 -> 76, Gulf 192-249 -> 114-119 ms per frame. Fix: `endFirstPaintPlacement`.
2. **The whole style copied to check every added layer.** 1,560 checks = 4.5-14.6 s, most of it in one freeze. Fix: `installFastValidation`, the same checks in 0.13-0.4 s (one run 1.85 s).
3. **One changed label tile rewrote every layer's labels.** 74-88% of those calls had nothing new. Placement while loading 45-70 -> 5-7 ms. Fix: `installLabelUpdateFilter`.
4. **Every source works out its visible tiles on every frame.** 12-55 ms with 264 sources. Fix: `installSourceUpdateBudget` (4 ms a frame while the camera moves) and `installFastTileZoom`.
5. **One background worker.** Jump to all sharp 3.1 -> 2.1 s with three (2 runs each; 75 layers). First load unchanged. Fix: `mapWorkerCount`.
6. **Labels placed in 2 ms slices, one per frame**, however long the frame. On a busy laptop at 200-300 ms per frame, 0 rounds finished in 8 s (twice), so labels stayed behind after a move and the map did not come to rest. Fix: `installPlacementPace` uses half a frame once the camera is still: 11 and 16 rounds in 12 s, idle 4 and 7 times.

## Slowest layers

Label placement per frame while cause 1 lasts, all layers on (US / Gulf, ms):
powerplants 100 / 22, powergrid_hifld_plants 76 / 20, comm_towers 38 / 81, waterviolators - / 61, dams 23 / 39, pfas 33 / 9, data_centers 26, aircraft 19, plate_readers 7 / 13, superfund 11, methane_plumes 10, offshore_platforms 10, ocean_sensors 8, fires 6, military 6.

Longest single freeze when switched on (data parsed on the page's own thread):
submarine_cables 1.0 s (3.9 MB), border_waits + flight_restrictions 0.8 + 0.3 s, military_installations 0.7 s (2.2 MB), waterviolators 0.7 s (5.0 MB), timezones 0.5 s, powerplants 0.4 s, cameras 0.3 s, quakehistory 0.3 s, cancerrates 0.15 s (3.7 MB). weather_wind blocks for about 3 s in all.

Groups, ms per frame while moving, US / Gulf (imagery only: 14-19): 11 camera layers 18 / 17; 41 point layers 30 / 55; 15 line layers 34 / 47; 8 live layers 70 / 32 (class_airspace alone 3.5M vertices); 16 picture layers 69 / 40 (1,130 draws); the 168 power-grid region files 25-31, but 8.9 s of stalls to switch on (1,014 style layers).

## Tried and rejected

- Picture-layer mesh 32 -> 8 -> 4: vertices 6.8M -> 0.6M, frame time unchanged. Vertices are not the limit on this GPU, unlike in software GL.
- Coarser sort steps for comm_towers: parts 3,034 -> 153, placement 80 -> 258 ms.
- Longer label slices while the camera moves (a quarter, then a tenth of the frame): placement took 40-110 ms of each frame instead of 5-13. Kept for a still map only.
- The source budget at rest as well (first version): live layers asked again before the walk was over, so the map kept drawing and did not go idle. It now holds only while the camera moves.

## Left, in order of expected gain

1. Drawing 1,317 style layers: 30-80 ms of script a frame. The 168 region files give 1,014 of them; fewer, merged sources would cut style work, tile work and drawing together (power-line task's area).
2. Large GeoJSON files parsed on the page's thread: vector tiles or a worker (tile and data delivery task's area; submarine_cables is the cable task's).
3. The terrain pass draws all layers into its own textures first, about 28 ms a frame (one reading, busy laptop) (terrain task's area).
4. The 16 full-globe picture layers: 1,130 draws a frame.
