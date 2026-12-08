# Tile archives the visual harness serves in place of the bucket

Production reads these names at `/tiles-r2/<name>` (the same-origin proxy to the tiles bucket).
The harness blocks the network, so its own server answers `/tiles-r2/<name>` from this folder
when a file of that name is here (scripts/visual_check.mjs).

| file | what it is |
|---|---|
| places.pmtiles | Place names of rank 6 or better (73,047 of 372,765; zooms 2 to 6; deeper zooms overzoom). Built 2026-12-08 from the served places archive's own deepest zoom, through scripts/tileset_bake.py: every place present from the zoom of its rank on, nothing dropped. Place data © GeoNames (CC BY 4.0). Not the production file: the harness checks layout and behaviour, not coverage. |
