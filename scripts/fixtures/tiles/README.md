# Tile archives the visual harness serves in place of the bucket

Production answers `GET /api/data/tilesets` from the tiles bucket's pointers and streams each archive at
`/tiles-r2/<file>`. The harness blocks the network, so its own server (scripts/visual_check.mjs) answers both
from this folder:

- `tilesets.json`: the route's answer, `{ "tilesets": { "<id>": { "manifest": {…}, "read_at": <ms>, "held": null } }, "unavailable": {} }`.
  Each manifest's `tileset.file` names a file in this folder. Absent: the route answers `{}`.
- `<file>.pmtiles`: served at `/tiles-r2/<file>` with byte ranges.

A fixture is a small bake made with the layer's own build script and scripts/tileset_bake.py. It is not the
production file: the harness checks layout and behaviour, not coverage. Add one row per fixture:

| file | what it is |
|---|---|
| `wells_20261208t215729z_cb8ff16e.pmtiles` (1.18 MB) | `wells` tileset cut from the 2026-12-08 build (scripts/wells_build.py + the tileset bake): 3,513 wells at full detail in four boxes (US Gulf near the Mississippi delta x2, Ekofisk, UK central North Sea) + all 601 `wells_agg` cells, whose counts are the production counts. Not the production file. |
| `asset_events_20261208t220128z_bd83299c.pmtiles` (0.93 MB) | `asset_events` tileset (`pipeline_incidents` sublayer) cut from the 2026-12-08 build (scripts/asset_events_build.py + the tileset bake): 1,839 PHMSA incident reports in two boxes (Texas/Louisiana Gulf coast, Permian basin). Not the production file. |
