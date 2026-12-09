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
