# Clouds and rain in 3D: what is measured, what is estimated, how good it is

Layer `clouds_3d`, code in `client/src/lib/clouds3d/`. Everything is read by the browser from NOAA's public buckets on
AWS (public domain, `Access-Control-Allow-Origin: *`); the server only lists the airports' cloud bases it already polls.

| Part | Source | How often | Measured? |
|---|---|---|---|
| Where cloud is, how cold, worldwide | GMGSI mosaic of five satellites, infrared and water vapour, 8 km | hourly | measured; cloud or not is a fit |
| Top height, thickness, Americas | GOES-18/19 ACHA2KM (2 km) and COD (4 km) | 10 min | measured by satellite |
| Top height elsewhere | how cold it is, with GFS temperatures | hourly | estimated |
| Base at an airport | METAR, server/airportWx.ts | about hourly | measured; most US lasers stop at 12,000 ft |
| Base elsewhere | thickness from optical depth, or the level where ground air condenses | as above | estimated |
| Low cloud under high cloud, past 72 degrees | GFS 1 degree | 3-hourly | forecast |
| Rain | MRMS, 8 heights from 1 to 13 km (6 on a phone), US only | 2 min, read every 10 | measured |

## How good the estimates are

One day, so one kind of weather: treat these as a first check, not a climatology.

**Cloud or not, tops (world mosaic against NOAA's own GOES products, 2026-12-29 20 UTC, GOES-19's whole disk, dots held
out of the fit):** cloud or clear right on 81 of 100 dots; top height off by 2.2 km on average (correlation 0.74), storms
taller than 12 km read about 1.4 km low; optical depth within a factor of about 3.7.

**Bases against NOAA-20/21 VIIRS cloud base (itself about 1.7 km RMS from the spaceborne lidar CALIPSO):** mean distance

| Pass | Dots | Mean error | Correlation | Guessing the mean |
|---|---|---|---|---|
| US west, 20:21 UTC (thickness fitted here) | 15,854 | 1.17 km | 0.83 | 2.29 km |
| Tropical east Pacific, 20:11 UTC (fitted here) | 4,927 | 1.90 km | 0.63 | 2.50 km |
| Central US, 19:38 UTC, another satellite, NOT fitted | 12,767 | 1.01 km | 0.87 | 2.86 km |
| Same three, world mosaic only (no GOES) | | 2.1, 5.3, 2.1 km | 0.20, 0.19, 0.70 | |

The first thickness rule (280 m + 95 m per unit of depth) put bases 2.2 km too high; the fit halved the error. Over
storms in the tropics without GOES (Africa, Asia) the base is a rough guess: drawn soft, and the tap says "estimated".

**A storm's spread-out top (anvil).** From above it looks as thick as the storm. Where the US radar has echoes within a
degree and hears nothing at 3 km under a cloud taller than 8.5 to 11 km, its base is put 4.2 km under its top, and low
cloud below becomes a layer of its own. This is an estimate and is NOT checked against VIIRS, whose base over storms is
itself a guess. Outside US radar nothing changes.

**Files change shape.** Trying 4 July 2026 (storm line over Kansas) turned up three things the winter files don't show:
GOES files whose list of names stands at the very end, a world mosaic one column wider, a radar height left out of a
scan. All three are read now and have a test.

Decoration: the billows inside one data dot are noise, made so that they thin one place as much as they thicken the next.
Never for flying: the row, the legend and the card say so.

## What it costs

Measured 2026-12-29 over the storm off California with a software-drawn browser (no graphics card), so the walk and
frame times say only what got cheaper, never how fast a real machine is. Memory and download are real. The processor was
slowed 4 times for the computer and 6 times for the phone.

| | Computer 1440 x 900, before | after | Phone 390 x 844, before | after |
|---|---|---|---|---|
| Memory, page and worker | 110 MB | 50 MB | 80 MB | 28 MB |
| Graphics memory (made by the layer) | 61 MB | 36 MB | 19 MB | 13 MB |
| Browser tab, once settled | +165 MB | +94 MB | +133 MB | +71 MB |
| First download | 23 MB | 19 MB | 23 MB | 18 MB |
| One walk while moving | 272 ms | 208 ms | 66 ms | 57 ms |
| Walks for one resting picture | 24 | 16, 12 when slow | 24 | 16, 12 when slow |
| Walks at rest | 0 | 0 | 0 | 0 |
| Page and graphics memory after switching off | given back | given back | given back | given back |

- **Nothing is loaded while the row is off**, and nothing is asked for while its tab is hidden.
- **The same hour's world picture and the same forecast are not downloaded again** (they were, every five minutes: about
  11 MB each time).
- **It gives way first** (`pace.ts`): when frames take over 25 ms while the clouds are being worked out, they are walked
  with fewer dots, fewer steps and less often, in up to three steps; one step is taken back after about two seconds of
  good frames, and not within a minute of a slow spell. Everybody starts one step down.
- A phone keeps one dot in four of the world's picture (about 16 km); its close-up of the Americas stays 2 to 4 km.

## The first seconds

On a real laptop the first cloud showed 17.7 s after the row was switched on, all of it after 24.7 s. A test page with the
line held to 10 Mbit a second and 60 ms gives the same 17 s, and says why: nothing was drawn before the whole Earth was
in, 10 MB of it, while the radar and the map's own tiles shared the line. Working the shapes out was 2 to 3 of those
seconds, drawing them half of one. Now, same line (software-drawn, seconds after switching on, 2026-12-29):

| | first cloud, before | now | sharpest here, before | now |
|---|---|---|---|---|
| Computer, United States, tilted | 17.4 | 2.0 | 21.4 | 6.2 |
| Computer, the whole globe | 15.7 | 1.7 | 15.7 | 12.1 |
| Phone, Europe, tilted | 14.0 | 1.9 | 14.0 | 5.5 |

1. **The forecast model's own cloud** first: eight small grids, half a megabyte. It is a forecast, and the row and a tap
   say so while it is on screen. Should the satellites' pictures fail, it stays, and says that too.
2. **The GOES close-up** where one looks: it no longer waits for the rest of the world.
3. **The part of the world in sight**, then the far side (`touches` in `satellites.ts`).
4. **All of it in full size.** The rough pictures are the full one's own halves on the graphics chip, so nothing is blown up.

`line.ts` decides who goes first; a request nobody waits for any more is never sent. Memory and download are what they
were. Phones lost every other row of the world's picture (its width is an odd number, so half the
rows were written between two dots, which is nowhere); that is fixed too.

`pace.ts` now also checks that giving way helped. On that laptop a turn in 3D ran at 30 frames a second with the clouds at
their least and at 60 with them at their most: the map was busy with its own tiles, and the clouds had given up detail
for nothing. A step that makes no frame a tenth quicker is taken back, and not tried again for 15 seconds. With 14 layers
on (9,000 made-up planes, terrain, airspace, satellites) the clouds take about 0.5 ms of the page's 13 ms a frame.
**Not measured yet:** the faster start on real graphics hardware or a real phone, and the graphics chip's own time with
many layers on.

## Dragging, and seen from low down

The owner, dragging the map through clouds: "it almost looks like it's tiling"; from low down: "sort of low to the earth".

- **Tiles, three causes.** The billows came from one block of noise, repeated every 23 km, with streaks that all ran east
  to west: now it is read from a place that changes slowly, so it never comes back, and the streaks turn. The sharp
  close-up ended in a straight line: now it fades over its outer half along a ragged one, the coarser cloud beyond has
  edges as ragged, and on a long drag the next close-up is asked for before the edge is reached. And while the last
  picture slides under a moving camera, clear sky had no distance, which tore small squares out of the cloud beside it:
  now it has the ground's. A lone satellite dot is a small round cloud, no longer a brick.
- **Heights.** The map draws hills 1.3 times too tall (its own setting) while cloud stood at its true height, so mountains
  swallowed it. Cloud as low as the hills now goes up with them, from the peaks up less and less, and nothing moves 8 km
  above them or over flat land. So peak and cloud keep their relation. Planes stay at their true height: one below that,
  over high mountains, can look up to 1.3 km lower than the cloud beside it.
- **Look.** Within some 15 km cloud stays see-through, so the ground under you can be read; further off a deck is a sea of
  cloud. By day the sky above it is blue instead of black, up to about 40 km. Far cloud melts into the air sooner.

One walk costs what it did (268 against 261 ms moving, 1,422 against 1,482 at rest, software-drawn, one run each): air
over a deck and under its base is no longer worked out.

## The horizon

Low down the map draws its sky from a line that its ground does not reach, which left a dark strip; the layer lays air
there, in the map's own horizon colour (`AIR` in `shader.ts`). From higher up, far cloud was a little see-through, so the
ground's edge behind it showed as a line; past the horizon cloud is now nearly solid.
