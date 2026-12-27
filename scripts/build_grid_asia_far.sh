#!/usr/bin/env bash
# build_grid_asia_far.sh — Asia's big lines whole from far out (zooms 0-6).
#
# power_asia.pmtiles is whole at its deepest zooms (7-8) and thinned below, and its
# region files are only in the bucket. This makes the far-out half from the free OSM
# extracts at github.com/lyralai/global-power-lines (© OpenStreetMap contributors,
# ODbL), commit 4d13792f, fetched 2026-07-05/06:
#   · 11 countries, every line of 100 kV and up: BD ID IN JP KR MY PH PK SG TH VN
#   · the box 73.5-135.1 E, 18-53.6 N (China, Mongolia, Taiwan, the Koreas and the
#     edges of their neighbours), 230 kV and up only: China's full file is in Git LFS
# Russia north of 53.6 N, Iran, Iraq, the Gulf and Central Asia west of 73.5 E are in
# neither. For zooms 0-3 their 310 kV-and-up backbone comes from the simplified world
# picture on MapYourGrid's site (scripts/grid_asia_rough.mjs): open-energy-transition/
# mapyourgrid (CC BY 4.0, drawn from OSM), commit f256298c, docs/data/power_lines_high.geojson.
# At zooms 4-6 the map draws only the thinned file there.
#
#   scripts/build_grid_asia_far.sh <clone of global-power-lines> <clone of mapyourgrid>
# writes client/public/tiles/grid_asia_far.pmtiles and .meta.json
set -euo pipefail
SRC="$1"; MYG="$2"; HERE="$(cd "$(dirname "$0")" && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/grid_asia.XXXXXX")"; trap 'rm -rf "$T"' EXIT
node -e '
const fs=require("fs"),d=JSON.parse(fs.readFileSync(process.argv[1]+"/data/global_hv_simple.geojson"));
fs.writeFileSync(process.argv[2],JSON.stringify({type:"FeatureCollection",features:d.features.filter(f=>f.properties.country==="CN")}));
' "$SRC" "$T/china_box_230kv.geojson"
FILES=()
for c in bd id in jp kr my ph pk sg th vn; do FILES+=("$SRC/geojson/${c^^}/power_lines_$c.geojson"); done
node "$HERE/grid_asia_rough.mjs" "$MYG/docs/data/power_lines_high.geojson" "$T/rough.ndjson"
GRID_EXTRA_TRUNK="$T/rough.ndjson" bash "$HERE/build_grid_overview.sh" asia_far 6 "${FILES[@]}" "$T/china_box_230kv.geojson"
