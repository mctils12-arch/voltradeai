#!/usr/bin/env bash
# build_grid_overview.sh — the continent-wide power-grid files, with every
# mapped line in them (step 1 and the why: scripts/grid_overview_lines.mjs).
#
#   scripts/build_grid_overview.sh <name> <maxzoom> <region.pmtiles>...
#   e.g. scripts/build_grid_overview.sh us 9 $(ls tiles/power_??.pmtiles | grep -v power_us)
#   (power_us is the old thinned national file, not a state: as a region it would
#   draw every line it still has a second time, slightly off)
#   GRID_FILL="<file> [options]; <file> [options]" adds the lines other files have
#   where the regions have none, in that order (scripts/grid_overview_fill.mjs).
#   power_tn.pmtiles was thinned when it was cut, so its lost lines come back from
#   the July 2026 OSM extracts at github.com/lyralai/global-power-lines (ODbL, commit
#   4d13792f, geojson/US/regions): power_lines_ and power_minor_lines_ of southeast,
#   midwest_s and mid_atlantic, each with
#     --min-kv=all --tol=40 --min-km=0.1 --within=scripts/grid_fill_tennessee.json
#   Use the same list for "us" 9 and for "tn" 11 (grid_tn.pmtiles, from power_tn.pmtiles alone). Tennessee has nearly
#   every street's lines mapped (20,000 in one z9 tile over Nashville), so its detail file is cut to z11: smaller tiles
#   up close, positions to 5 m, and the street lines only from the zoom where they are drawn.
# writes client/public/tiles/grid_<name>.pmtiles and .meta.json
#
# Needs: node, tippecanoe (pip install tippecanoe).
#
# What is in the file at each zoom, matching the map's own class gates
# (datamap.tsx addGrid): z0-4 >=230 kV · z5-7 >=100 kV · z8 + voltage untagged
# · maxzoom: all lines, substations and plants (a file deeper than z10 has substations and plants from z9 and the
# other lines under 100 kV from z10, so only the street lines, power=minor_line, wait for the last zoom). -r1 -pf -pk = tippecanoe drops nothing:
# size is held by WHAT is asked for at a zoom, never by losing pieces of it.
# -S 4: below the max zoom a line keeps its shape to about half a screen pixel
# (the points where lines meet are never moved), which halves what the map draws.
set -euo pipefail
NAME="$1"; MAXZ="$2"; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${GRID_OUT:-$ROOT/client/public/tiles}"
W="$(mktemp -d "${TMPDIR:-/tmp}/grid_overview.XXXXXX")"; trap 'rm -rf "$W"' EXIT
export ROOT W
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'node --max-old-space-size=3500 "$ROOT/scripts/grid_overview_lines.mjs" "$1" "$W/$(basename "$1" .pmtiles)"' _ {}
mkdir "$W/fill"
while read -r FILL FILL_OPTS; do
  [ -n "$FILL" ] || continue
  FNAME="$(basename "${FILL%.*}")"
  node --max-old-space-size=3500 "$ROOT/scripts/grid_overview_lines.mjs" "$FILL" "$W/fill/$FNAME"
  # shellcheck disable=SC2086 # the options are separate words on purpose
  node --max-old-space-size=8000 "$ROOT/scripts/grid_overview_fill.mjs" "$W" "$W/fill/$FNAME" $FILL_OPTS
done < <(printf '%s\n' "${GRID_FILL:-}" | tr ';' '\n')
# a line that crosses a border is in both regions' files: identical rows go once
( cat "$W"/*.trunk.ndjson | LC_ALL=C sort -u -T "$W" > "$W/trunk_all.nd" ) & A=$!
( cat "$W"/*.detail.ndjson | LC_ALL=C sort -u -T "$W" > "$W/detail.nd" ) & B=$!
wait $A; wait $B
# far-out lines from somewhere else (scripts/grid_asia_rough.mjs), already cut to where the regions have none
if [ -n "${GRID_EXTRA_TRUNK:-}" ]; then cat "$GRID_EXTRA_TRUNK" >> "$W/trunk_all.nd"; fi
node --max-old-space-size=6000 "$ROOT/scripts/grid_overview_trunk.mjs" "$W/trunk_all.nd" "$W/trunk.nd"
DEEP=""
if [ "$MAXZ" -gt 10 ]; then DEEP=',["all",[">=","$zoom",9],["in","power","substation","plant"]],["all",[">=","$zoom",10],["in","power","line","cable"]]'; fi
# one run over both sets: `t` marks the trunk copy (z0-6), rows without it are the full detail (z7+)
tippecanoe -o "$OUT/grid_$NAME.pmtiles" -l power -r1 -pf -pk -P -q --force \
  -S 4 --simplify-only-low-zooms --no-simplification-of-shared-nodes -Z0 -z"$MAXZ" \
  -j '{"*":["any",["all",["has","t"],["<=","$zoom",6],["any",[">=","v",230000],["all",[">=","$zoom",5],[">=","v",100000]]]],["all",["!has","t"],[">=","$zoom",7],["any",[">=","v",100000],["all",[">=","$zoom",8],["<","v",0]],[">=","$zoom",'"$MAXZ"']'"$DEEP"']]]}' \
  "$W/trunk.nd" "$W/detail.nd" 2> >(grep -v "attribute not found" >&2)
node -e '
const fs=require("fs"),path=require("path"),d=process.argv[1],out=process.argv[2],name=process.argv[3],z=+process.argv[4];
const km={},regions=[];let lines=0;for(const f of fs.readdirSync(d).filter(f=>f.endsWith(".stats.json")).sort()){const s=JSON.parse(fs.readFileSync(path.join(d,f)));regions.push(path.basename(s.file));lines+=s.joined;for(const k in s.km)km[k]=(km[k]||0)+s.km[k];}
fs.writeFileSync(path.join(out,`grid_${name}.meta.json`),JSON.stringify({file:`grid_${name}.pmtiles`,bytes:fs.statSync(path.join(out,`grid_${name}.pmtiles`)).size,maxzoom:z,source:"© OpenStreetMap contributors, ODbL",built_from:regions,built_by:"scripts/build_grid_overview.sh",built:new Date().toISOString().slice(0,10),lines,line_km_by_class:km,note:"Every mapped line in the region files at their max zoom; nothing dropped to fit a size. Lengths count each circuit way as mapped, border ways once per region."},null,1)+"\n");
' "$W" "$OUT" "$NAME" "$MAXZ"
ls -la "$OUT/grid_$NAME".*
