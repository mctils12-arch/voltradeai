# 3D city tiles

Any place can be added or rebuilt on its own: the world is one grid of web-mercator z15 tiles (about 1 km), and
`client/public/city3d/index.json` lists the ones that exist. Drawn by `client/src/lib/city3d/`.

In an empty working folder with the area's `area.json` (needs numpy, scipy, pillow, shapely, rasterio, pyproj, laspy[lazrs]):

    python3 fetch.py               # laser scan -> grids (Charlotte: 600 M points, about 20 minutes on 2 cores)
    python3 photos.py              # state aerial photo, for roofs
    python3 charlotte/footprints.py    # county building outlines -> foot_raw.json
    # charlotte/osm.q and aero.q through any Overpass server -> osm.json, aero.json
    python3 charlotte/prep.py      # -> foot.json, notrees.json: the common shape every area uses
    python3 build.py               # -> tiles/ and tiles/index.json

## What is measured and what is not

- Outlines: Mecklenburg County building footprints (edited up to April 2026). Heights, setbacks, roof pitch and trees:
  USGS 3DEP laser scan, 2016 (public domain). Roof colour: NC OneMap orthoimagery 2020-2023.
- A building the scan does not have: OpenStreetMap's height if it has one (kept in separate `o` files, ODbL
  share-alike), else a typical height for its size. Of 101,153 buildings about 26,500 have a typical height.
- Wall colour and windows are estimated everywhere (27 towers have their real colour set by hand).
- The county gives no reuse terms for its outlines beyond a no-warranty notice: ask before selling this.
