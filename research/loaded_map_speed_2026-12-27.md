# Every layer on, once everything has loaded (2026-12-27, second part)

Follows `research/many_layers_speed_2026-12-27.md` (opening the map with every layer on). The owner's goal: all layers on, no slowdown. That first part left the loaded map as slow as before; this part is about that state.

## How it was measured

Same laptop (Intel Iris Xe, 4 threads, 8 GB), Chrome, production page v1.0.1808 with all 291 layers that `/api/data/layers` calls `live` (277 sources, 1,340 style layers, terrain on), full sharpness (the page's own governor off), camera panning and zooming all the time. View 1280x529 at pixel ratio 1.5; "phone size" is the map at 412x780, ratio 2.625, on the same laptop. **No phone was used.** Frame time runs to after a `gl.readPixels`, so graphics work is included.

- **"Before"** is the first part (`lib/manyLayers.ts`) alone. **"After"** adds this change: `lib/loadedMap.ts` bundled as built, the four sort keys and the slower lightning fade, all put into the production page. The branch itself was not deployed.
- Each state got 5 s to settle, then 6 s of measuring. The two states were run in both orders on the same page.
- **Limit**: the laptop was shared with other work, and right after layers are laid out again one run in four had multi-second freezes in either state. The settled pairs below agree with each other.

## Result

Median ms a frame while moving, all 291 layers on:

| | before | after | after, frames a second |
|---|---|---|---|
| computer, US | 107 / 97 | 50 / 50 | 20 |
| computer, tilted Gulf coast | 130 / 132 | 57 / 55 | 18 |
| phone size, US (final build) | 133 / 78 | 52 / 60 | 17-19 |
| phone size, tilted Gulf coast (final build) | 101 / 78 | 73 / 47 | 14-21 |

The slowest tenth of frames: US 176 / 135 -> 76 / 75, Gulf 205 / 227 -> 94 / 92 ms.

US view with a stormy day's lightning (12,000 flashes loaded): **765 and 988 ms before, 54 ms after.**

**30 frames a second with everything on is not reached on this laptop: it is about 20 at computer size.** Imagery alone runs at 50-70. What is left is listed at the end.

The computer rows were taken with a build two small corrections older than the branch (`layersToDraw`, and fades out of view). The phone rows are the branch's own code, both orders, one page load; the two whole-country weather pictures (`weather_temp`, `weather_wind`) were left off there to stay under the site's request limit. The first of each pair ran while layers were still arriving.

## 47 layers at phone size, on the live site as it was that evening

The owner wrote that the map renders slowly on a phone with 47 layers on. Same laptop, live site v1.0.1824 (none of this work in it), 412x780 at ratio 2, 47 common layers with terrain, camera moving from the start. One page load.

| | median ms a frame |
|---|---|
| live site, 0-10, 10-20, 20-30, 30-40, 50-60 s after opening | 89, 248, 306, 399, 694 |
| live site, about 2 minutes in | 968 |
| both parts installed on the same page, US | 65 and 82 |
| the same, tilted Gulf coast | 86 |

The live map never reached its first idle, so it placed every label on every frame (part one, cause 1), and got slower with each layer that arrived. The "after" rows were taken later on the same page, not on a page opened with the fixes. No phone was used. Still there: single frames of 0.2-0.5 s when a zoom step brings new tiles of the big point layers (power plants, grid plants, water violators), whose symbols are matched with the old ones in one go.

**The Layers panel opening blank.** Its content is ready 70-90 ms after the tap. It was on screen after 0.2-2.5 s, once 13 s, because the next map frames came first (measured with part of the release off again). With the release: 0.3-6.2 s, median 1.0. `letPagePaintFirst` holds the map for one screen refresh when the panel opens: 0.2-1.1 s, median 0.5 (6 openings each way, alternating, on a busy laptop with the camera moving). Separately, a panel opened before the layer list had arrived showed no groups and did not say why; it now says the list is loading.

## What it was

1. **Lightning** (`lib/lightning.ts`). Two faults together. The age fade rewrote two paint rules 4 times a second; both read each flash's time, so MapLibre built every lightning tile again for each rewrite (52 rebuilds in 20 s, counted) and matched every flash with its former self. And the drawing order was the flash's exact time, so each flash was a draw of its own. Now the fade steps every 10 s (0.016 of opacity a step) and the order goes by the minute.
2. **River gauges, air monitors, refineries, snow stations**: the same second fault. MapLibre draws each distinct `symbol-sort-key` of a tile separately. River gauges 1,107 draws a frame -> about 90; drawing them 30 -> 3 ms. The order between symbols is kept, in steps.
3. **Terrain.** Every map tile of every source was compared with every terrain tile, and a matrix built before looking whether they touch: 69-75 ms a frame on a busy laptop, now 5-7 (`terrainTileMatches`, `drapeDrapedOnly`).
4. **Layers with nothing to draw.** Under 200 of 1,340 layers have a tile in view. The others were still evaluated on each zoom step and visited several times by the painter (`styleActiveLayersOnly`, `drawActiveLayersOnly`).
5. **The same small questions, per layer instead of per tile**: tile order (5 times a frame per source), the terrain under a tile (3,300 look-ups for 80 tiles), tile masks (165 draws), label bookkeeping, one full upload of the seafloor heights per draw (19 ms). `rememberTileOrder`, `terrainDataOnce`, `reuseTileMasks`, `rememberLabelTiles`, `writeChangedLabels`, `uploadHeightsOnce`.

## Is the picture the same?

Three still views (US; the Gulf coast tilted; New York at zoom 10, tilted and turned) were read back pixel by pixel with `loadedMap.ts` on, off and on again on one page. Pixels that differ by more than 2 of 255: Gulf 0.002%, New York 0.003%. The US view has moving planes: 1.2-1.4% differ between any two readings, on or off alike. The lightning fade and the sort keys were the same in both states of this check.

Repeated with the branch's own code at phone size, last on/off pair once tiles had stopped arriving: New York 0.012%, Gulf 0.18% (0.18% between two readings with it on as well), US 0.22% (0.23%). Earlier readings in that run differed far more in either state because tiles were still landing.

Untouched, the map draws 6-9 times a second with every layer on, with or without this code (20 s windows, alternating), because planes move. No fade stays unfinished.

With terrain on, ground pictures are kept by number from frame to frame, so the painter is always given the same number of them (`layersToDraw`); paint fades of layers out of view are evaluated to their end so the map still comes to rest.

In the tests MapLibre's own classes run beside the patched ones: the tile order through 3,000 random steps, and the written label tiles through 40 rounds of fades, come out identical.

## Tried and not kept

- Sort keys for comm_towers in coarser steps: fewer draws, but placement went 80 -> 258 ms (first part). Left alone.
- The 16 picture layers drawn as one, the 5 MB water file, the cable file and the 168 power-grid files: looked at for this state and left out. Picture layers are 1-4 ms a frame here, grid lines 1-2 ms, because terrain keeps the ground as a picture and only redraws what changed. The big files cost time while loading, not while moving.

## Left

About 35 ms of script and 15 ms of graphics work a frame at computer size:

1. About 60 label and icon layers drawn one by one, 450-650 draws, 10-15 ms. Fewer only by merging layers into shared sources, which changes how they are switched, filtered and clicked.
2. Sources working out their tiles, about 5 ms (already held to a budget).
3. Label placement and fades, 4-10 ms, with peaks of 20-50 ms when a round ends.
4. Refineries, air monitors and river gauges put the larger or worse ones UNDER the others where symbols overlap (lower keys are drawn first), though the comment in refineries says the opposite. Not changed here.
