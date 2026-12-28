# The map while its layers arrive (2026-12-27, third part)

Part one (`many_layers_speed_2026-12-27.md`) and part two (`loaded_map_speed_2026-12-27.md`) are the base of this. The question was what is still slow with both in, on a phone-size map with many layers on.

## How it was measured

Live site v1.0.1828 (space junk included) in Chrome on the owner's laptop (Iris Xe, 4 threads, 8 GB), map at 412x780, ratio 2.625, 47 layers with terrain. Parts one and two were installed into the page before the map was made, so "before" is the site with that release. Every frame is waited for (`readPixels`). **No phone was used.**

The laptop's own load changed the numbers up to five times. Reading the layers' files (`JSON.parse`) is the same work in every run and is used as the control: about 0.2-0.5 s on a quiet laptop, 0.7-0.8 s on a busy one. Only runs with a like control are compared.

## What was left, by cost

| in the first 35-40 s after opening | busy laptop | quiet laptop |
|---|---|---|
| copying layer data by hand before it goes to a map worker (1,100 messages) | 7.2 s | 1.3-2.6 s |
| building graphics programs, waited for (33-38) | 3.8 s | 0.3-0.5 s |
| label placement in every frame until the first paint is over | 1.0-1.4 s | 1.1-1.4 s |
| reading the files | 0.7-0.8 s | 0.2-0.5 s |
| space junk, drawing | under 1 ms a frame | under 1 ms a frame |

Once loaded, quiet laptop: 30-35 ms a frame while dragging, 40-49 while zooming. What is left there is spread over 60 sources and 60 label layers with nothing that stands out, except one freeze:

**Zooming in past the globe.** Between zoom 11 and 12 MapLibre turns the globe into the flat map, and builds all 21 programs in view again in that one frame.

## What changed (`client/src/lib/mapOpening.ts`)

- **A. `sendPlainData`.** MapLibre's `serialize()` walks a layer's GeoJSON property by property to find its own classes, and `postMessage` then copies the result again. GeoJSON has none of those classes; the browser's copy is enough. The worker receives an equal message (tested against MapLibre's own function).
- **B. `buildShadersInBackground`.** Programs are built with `KHR_parallel_shader_compile`. A kind of layer that was never drawn appears when its program is ready, instead of the page standing still. Kinds drawn before are never held back, so nothing blinks. The flat map's programs are begun ahead while the globe is up.

## Before and after

| | before | after |
|---|---|---|
| hand copies, busy laptop (control 0.73 / 0.81 s) | 7.2 s | 1.3 s |
| hand copies, quiet laptop (control 0.19-0.28 / 0.21-0.54 s) | 1.3 and 2.6 s | 0.4 and 0.5 s |
| waiting for programs, quiet laptop | 0.33 and 0.49 s | 0.14 and 0.24 s |
| frames a second 10-20 s after opening, busy laptop | 1.1 | 10 |
| time blocked in the first 10 s, quiet laptop, two runs each | 3.8 and 4.9 s | 4.3 and 3.0 s |
| longest freeze in those 10 s | 0.32 and 0.87 s | 0.28 and 0.28 s |
| zoom 9.5 to 13.5 over New York, worst frame, two runs each | 1,377 and 438 ms | 106 and 149 ms |

On a quiet laptop the opening gains little on average; the long freezes are what goes. The gain grows with how slow the processor is at that moment.

The Layers panel (with part two's `letPagePaintFirst`): on screen 0.03-0.5 s after the tap, 25 openings from 6 s after the map appeared.

## Same picture?

The same still view was read back pixel by pixel with MapLibre's own programs and with these, rebuilt from nothing each time. Share of pixels that differ by more than 2 of 255:

- New York, zoom 13, tilted: 0 in every pair.
- New York, zoom 8, tilted and turned (an earlier build of the same change): 0 in every pair.
- US: 0.12%, against 0.05% between two readings of the same code (planes move). The first pair read 6.4%.
- Gulf coast, tilted: 2.6% and 29.9%, against 0 between two readings of the same code. The second was read 0.8 s after the rebuild on a laptop that had become busy. That was the ground's imagery still landing: a map just rebuilt was compared before it had settled.
- Gulf coast again, 2026-12-28, 8:30 AM ET, v1.0.1855, 47 layers with 3D terrain (live and moving layers hidden), each picture read only once two in a row were the same: 0 pixels of 2.2 million (1081 x 2047) and of 2.0 million (1538 x 1305), largest difference 0, in all of: today's code against itself rebuilt, new against today's, new against itself rebuilt, and today's again after undoing it. Every rebuild made 24 graphics programs.

## Tried and not kept

Cutting label placement into parts of 100 labels, so that MapLibre looks at the clock more often. Four runs each way, alternating: no fewer slow frames (2, 3, 4, 7 with it, 1, 1, 2, 4 without) and more work a frame.

## Left

- About 1.4 s of the first 10 s is the page's own work on each layer's file after it is read, in pieces of up to 0.3 s. It could move to a worker, layer by layer.
- Label placement in full until the first paint is over, about 4 s after the map appears.
- A real phone.
