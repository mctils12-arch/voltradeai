# City splats: buildings and trees for the 3D map

Output: `client/public/splats/<city>.json` and two `.spz` files (the middle first). Drawn by `client/src/lib/citySplats/`.

In an empty working folder (needs numpy, scipy, pillow, laspy[lazrs], pyproj):

    python3 fetch.py      # laser scan -> height grids (streamed; about 90 M points), summer photos
    python3 photos.py     # newest state aerial photos
    curl -G --data-urlencode data@buildings.overpassql <an Overpass server>/api/interpreter -o osmall.json
    python3 build.py      # writes pg/

Sources: USGS 3DEP laser scan of Mecklenburg County, 2016 (public domain; the newest free one found on 2026-12-25);
NC OneMap orthoimagery 2020-2023 (roof colour); USDA NAIP (tree colour); OpenStreetMap (ODbL: outline and height of
buildings newer than the scan).

What is not measured: walls. No free source photographs them, so their colour is set by hand for 27 known towers and
estimated for the rest, and the windows are a pattern. Buildings from OpenStreetMap are plain blocks at their mapped
height. Buildings torn down since 2016 may still stand here.
