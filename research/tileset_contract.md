<!-- The interface every baked /data map layer builds against. Enforced by scripts/tileset_bake.py (test_tileset_bake.py). Change it in a PR, never by forking it. -->
# Tileset sublayer contract, v1.1 (2026-12-08) — the interface every baked map layer builds against

Status: v1.1 in force. scripts/tileset_bake.py enforces sections 3 to 5; the manifest (section 6) and the page reader (section 7) land in their own PRs.

## 1. Why
A whole-world GeoJSON layer costs its full size on every load and its full feature count on every frame
(39 such payloads are 32 MB today). A baked tileset costs only the tiles in view, at a level of detail
chosen per zoom, from a file the browser reads by byte range. Every large or static map dataset becomes a
tileset; live layers use the delta path instead (separate work). Rule of thumb: more than 2,000 features
or more than 300 KB of GeoJSON, and not changing minute to minute -> tileset.

## 2. Terms
- TILESET: one PMTiles archive, one dataset family, built by one script. Id: `[a-z0-9_]+`.
- SUBLAYER: one vector layer inside the archive (tippecanoe layer name). Sublayers that are always shown
  together share an archive (one source, fewer requests); things toggled separately may still share one.
- VERSION: the dataset manifest's format, `<built_at compact>-<first 8 hex of the content hash>`, e.g. `20261208T001206Z-3f2a9c1b`.
  A build never overwrites a published version.
- Archive file name: `<id>_<version, lower case, "-" as "_">.pmtiles`, e.g. `wells_20261208t001206z_3f2a9c1b.pmtiles`.
  It lives in the R2 bucket `voltrade-tiles` under `tiles/` and is read by the browser at `/tiles-r2/<file>` (same-origin
  proxy, byte ranges, already allow-lists `^[a-z0-9_]+\.pmtiles$`). The name holds the content hash, so it is immutable
  and caches forever. `tiles/<file>` IS the version store for an archive; no second copy is kept elsewhere.
- POINTER: `tiles/<id>.current.json` in the bucket = the manifest of the version now served. Publishing is
  "upload archive, then write pointer". Rollback is "write the previous manifest back as the pointer".
- Nothing new goes in client/public/tiles/ (section 8).

## 3. What a build script must produce (the bake-script interface)
Your script (`scripts/<id>_build.py`) fetches and normalizes sources. It does NOT call tippecanoe itself
(a build script written before this contract may, until it is moved over).
It writes into an output directory (scratchpad, never the repo):

    <out>/spec.json                 # section 4
    <out>/<sublayer>.geojsonl       # one GeoJSON Feature per line, per sublayer

Every feature:
- `id`: top-level, a stable non-negative integer < 2^53, the same for the same real-world object across builds
  (hash of the source's own id; never a row number). Clicks and cards key on it.
- `properties.source`: the id of one entry in spec.sources. REQUIRED.
- `properties.confidence`: REQUIRED, one of
    `source`       the source states this geometry and these attributes
    `derived`      computed from sourced facts by a documented rule (say which in spec)
    `approximate`  geometry or attribute is an estimate (e.g. a straight path between two known ends)
  `approximate` features are drawn DASHED (lines), hollow (points) or hatched (areas) and say so on the card.
- Only fields declared in spec.sublayers[].fields. An unknown value is ABSENT, never "", "unknown" or 0,
  unless the source itself says unknown (then use the declared enum value).
- `properties.zg`: REQUIRED integer, the ZOOM GATE = the lowest zoom the feature appears at (section 5). The bake applies
  it with a tippecanoe `-j` filter on `$zoom`. Do NOT write a per-feature `"tippecanoe": {"minzoom": N}` key: measured
  2026-12-07 with tippecanoe 2.49 (scripts/pipelines_build.py), that key switches on drop-by-rate for the feature.

Then: `python3 scripts/tileset_bake.py <out>/spec.json` validates every feature against the spec, runs
tippecanoe, checks the size rules on the built archive, writes `<out>/<file>.pmtiles` and `<out>/<file>.bake.json`
(counts by sublayer, source and confidence; the per-zoom table) and prints the per-zoom table. One feature that
breaks the contract refuses the whole bake. Publishing (upload, then the pointer, after the shrink guard passes)
is a separate step that needs the bucket keys.

## 4. spec.json
    {
      "contract": 1,
      "id": "wells",
      "title": "Oil and gas wells",
      "builder": "scripts/wells_build.py",
      "attribution": "text shown on the layer, every source named",
      "sources": [
        { "id": "boem", "name": "US BOEM boreholes", "url": "https://…", "licence": "US government work (public domain)",
          "licence_url": "https://…", "commercial_use": true, "share_alike": false, "as_of": "2026-12-01",
          "retrieved": "2026-12-08T19:02:00Z", "feature_count": 55123 }
      ],
      "sublayers": [
        { "id": "wells", "geometry": "point",            // point | line | polygon
          "minzoom": 0, "maxzoom": 10,
          "fields": {
            "status":   { "type": "string", "enum": ["operating","shut_in","abandoned","proposed","unknown"], "required": true },
            "operator": { "type": "string" },
            "spud":     { "type": "string", "format": "date" },
            "depth_m":  { "type": "number", "unit": "m" }
          },
          "lod": [                                        // deterministic thinning: what is IN at each zoom, by rule
            { "minzoom": 0, "rule": "aggregate", "note": "counts per cell, drawn as an aggregate symbol" },
            { "minzoom": 7, "rule": "status in (operating, proposed)" },
            { "minzoom": 9, "rule": "all" }
          ],
          "max_age_h": 1080,                              // stale alarm threshold, hours
          "rebuild_every_h": 720,                         // cadence, hours
          "shrink": { "feature_count": 0.05 }             // refuse a rebuild that loses more than this fraction
        }
      ]
    }
`commercial_use: false` or unknown -> the source is not used; file it in research/wishlist.md.
`share_alike: true` (ODbL) -> allowed as a produced work with attribution; the archive itself is never offered for download.

## 5. Size and detail rules (what keeps it fast)
- No tile over 500 KB compressed or 200,000 features at any zoom. The bake fails if one is; fix the lod, do not raise the limit.
- Thinning is by RULE (a class, a status, a size rank, or an honest aggregate), declared in `lod`. Random or
  density dropping (`--drop-densest-as-needed`, `--drop-fraction-as-needed`) is not allowed: a feature must not
  appear and vanish for no stated reason. Aggregates carry `point_count` and are drawn and labeled as aggregates.
- maxzoom: the lowest zoom at which every feature is present at full source precision; the map overzooms past it.
- Line simplification must not move a vertex by more than 1 px at that zoom (tippecanoe default tolerance is fine); no
  simplification at maxzoom.
- Lines and polygons are draped on 3D terrain by MapLibre; they join the single terrain stack (client/src/lib/drapeOrder.ts).
  Add your style layers through the layer module, never between symbol layers by hand.

## 6. The manifest (the pointer's content)
ONE manifest shape for every built dataset, `voltrade.dataset_manifest/1` (dataset_id, version, status,
built_at, builder{script,git_sha,git_dirty}, sources[{name,as_of,licence}], source_date, licence, attribution,
feature_count, coverage{flat numeric metrics}, artifacts[{path,bytes,sha256}], bytes, content_hash, previous_version,
guard{verdict,checks[],override_reason,reason}). Written and verified by `scripts/dataset_manifest.py`.
A TILESET's manifest adds one optional key, filled from the bake's `.bake.json`:

      "tileset": {
        "contract": 1, "file": "wells_20261208t001206z_3f2a9c1b.pmtiles",
        "bounds": [-180,-85,180,85], "minzoom": 0, "maxzoom": 10,
        "sublayers": [ { "id": "wells", "geometry": "point", "feature_count": 55123, "fields": { ...as spec... },
                         "by_confidence": { "source": 55001, "derived": 0, "approximate": 122 },
                         "by_source": { "boem": 55123 },
                         "zoom_table": [ { "z": 0, "tiles": 1, "max_tile_bytes": 41200, "features": 912 }, ... ] } ],
        "validated_features": 55123, "rejected_features": 0
      }

and its `artifacts[].path` is the bucket key (`r2:voltrade-tiles/tiles/<file>`), `coverage` carries
`sublayer.<id>` = that sublayer's feature count (so the shrink guard sees each sublayer), and sources[] also carry the
spec's `id`, `url`, `licence_url`, `commercial_use`, `share_alike`, `retrieved`, `feature_count`.
Where the truth lives:
- a tileset in the bucket: the POINTER `tiles/<id>.current.json` is the served truth (a publish needs no deploy, so no
  bot restart); the server reads it and hands it to the freshness table; the repo keeps the declaration
  (datacore/datasets.json row with storage "r2") and the append-only version log gets the manifest at the next PR.
- a dataset shipped in the repo (client/public/cables, platforms): datacore/dataset_manifests.json.

## 7. Reading it in the page (client/src/lib/tileset.ts and GET /api/data/tilesets; not built yet)
- `GET /api/data/tilesets` -> `{ tilesets: { <id>: <manifest> } }` (server reads the pointers, cached; a failed read
  serves the last good one and says so).
- `tilesetSource(id)` -> `{ type: "vector", url: "pmtiles:///tiles-r2/<file>" }` from that answer, plus the manifest for
  the layer's status line (data age = `sources[].as_of`, build date, feature counts) and Legend.
- Your layer module (`client/src/lib/<layer>.ts`) owns style layers, the Legend entries, the card, teardown, and a
  declared feature cap; it never hard-codes a file name or version.

## 8. Moving an existing layer over
pipelines.pmtiles and places.pmtiles in client/public/tiles/ predate this contract (pipelines was baked with
`--coalesce-densest-as-needed`). Each moves to the bucket through a rebuild to this contract, in its own change.
