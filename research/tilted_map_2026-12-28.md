# The tilted map with many layers (2026-12-28)

The owner's ask, with a photo of the tilted map over uptown Charlotte: what does each layer that can be on cost, and what can be made faster without losing quality.

## How it was measured

Live site v1.0.1855 in the owner's Chrome (Windows laptop, Iris Xe, 8 GB), in a tab of its own, camera moving. Script time per layer and per part by wrapping MapLibre's calls, graphics time by timer queries. The laptop ran 3 to 5 times slower than the evening before, also on a page without the map (a fixed loop took 280 to 580 ms), so **compare numbers only within a table**. The tab was unloaded twice for memory.

## Flat against tilted, layers off and on

Middle frame in ms, two runs each. "Off" is imagery, terrain, roads and the poles; "on" adds 18 layers and the 3D buildings.

| 2560 x 1305 | off | on |
|---|---|---|
| zoom 10.2, flat | 82 / 68 | 110 / 122 |
| zoom 10.2, 50 degrees | 68 / 62 | 99 / 94 |
| zoom 10.2, 64 degrees | 92 / 89 | 154 / 112 |
| zoom 14.8, flat | 87 / 76 | 122 / 198 |
| zoom 14.8, 50 degrees | 91 / 87 | 140 / 138 |
| zoom 14.8, 72 degrees | 241 / 458 | 258 / 288 |

| phone size, 412 x 780 at 2.625 | off | on |
|---|---|---|
| zoom 10.2, flat | 55 / 49 | 63 / 70 |
| zoom 10.2, 64 degrees | 67 / 59 | 79 / 77 |
| zoom 14.8, flat | 49 / 54 | 82 / 74 |
| zoom 14.8, 72 degrees | 88 / 73 | 94 / 106 |

At zoom 14.8 and 72 degrees new ground was still arriving, which is most of that row.

## What costs the most over uptown Charlotte

Milliseconds a frame in the large window, zoom 10.2, 64 degrees (script, labels and graphics together), out of about 250:

- **Which ground is in view, worked out for each source: 38 to 50.** 1,000 to 1,500 look-ups of the ground's height a frame, for about 120 different tiles.
- Road names 27, cell towers 20, river gauges 14, plate readers 14, place names 11, water violations 9, dams 7, railways 7 (27 close up), PFAS 6, airport weather 5, air monitors 4. Each of the other 100 or so: under 3. Planes, satellites and space junk: under 3 each.
- Cell towers were 111 draws a frame there and 672 close up, river gauges 172: one piece per different sort key, each drawn twice.
- Preparing the ground pictures 15 to 23, drawing them again 14 to 44.
- 3D buildings: 4, and 59 with their trees on. The city's own governor takes the trees away when frames are slow, so a slow map also loses its trees. Not changed here (another thread's area).

Not timed: layers that are still drafts, the 165 regional grid files, and the seafloor.

## What this change does

1. `client/src/lib/viewOnce.ts`: which ground is in view is worked out once per frame for all sources. MapLibre's own tile walk with its own transforms: 2,145 height look-ups for 20 sources become 117, and the same tiles in the same order in 80 views (flat and globe, 0 to 80 degrees, phone and large).
2. `client/src/lib/iconsTogether.ts`: icons with a sort key are drawn a tile at a time. Two exceptions to "same picture", both where icons cover each other: across the edge of two tiles the order goes by tile, and icons with the very same key each keep their outline.
3. `client/src/lib/groundPictures.ts`: a new piece of ground takes one picture, not a chain of 3 to 5, and there is room for 60 in the memory 30 took. **Tried in the owner's Chrome**, four pairs: pictures redrawn a frame 2.3 / 1.4 to 1.4 / 0.7 close up and 1.3 / 0.8 to 0.5 / 0.6 at zoom 10.2.
4. The terrain under labels is looked up once per tile during label placement too, as it already was during drawing (`loadedMap.ts`).

## On the live map

Dec 28, 10:26 to 10:36 AM ET, the owner's laptop, uptown Charlotte, each change switched on and off back to back. Middle frame in ms, every number one run:

| view | what | off | on |
|---|---|---|---|
| 2560 x 1249, 24 layers, zoom 14.8, 72 degrees | icons together | 164 / 137 | 130 / 124 |
| the same, zoom 10.2, 64 degrees | icons together | 132 / 128 | 131 / 124 |
| zoom 10.2 | view once | 132 / 140 | 139 / 136 |
| zoom 14.8 | view once | 139 / 141 | 192 / 144 |
| zoom 10.2 | ground pictures | 134 / 136 | 130 / 126 |
| zoom 14.8 | ground pictures | 138 / 140 | 123 / 148 |
| phone size, 13 layers, zoom 10.2 | all three | 69 / 61 / 68 | 61 / 59 / 58 |
| phone size, zoom 14.8 | all three | 89 / 90 | 82 / 81 |

- Icons together: draws a frame 889 to 171 close up, 600 to 400 zoomed out. The gain is real close up only, where the cell towers are.
- View once: this part of the script fell from 8 to 4 and from 15 to 8 ms at phone size. In the large window the gain (about 3 ms) is lost in the noise.
- Ground pictures: no gain here, since 13 to 16 pieces of ground were in view and MapLibre has room for 30. It counts only when more are in view.
- Picture, with moving things hidden: ground pieces and view once 0 pixels different in both views. Icons: the same as the control close up, 23 pixels of 3.2 million at zoom 10.2 (icons that cover each other).

No phone was used.

## Left

- Road names: MapLibre lays every visible name along its road again on each frame.
- Trees on the 3D buildings.
- Terrain off, 45 to 60 degrees: 93 to 209 photo tiles in a large window against about 60 with terrain on or above 60 degrees.
