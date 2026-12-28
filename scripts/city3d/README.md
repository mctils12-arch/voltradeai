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

## A whole country: the Netherlands

`run_country.sh nl` builds every map tile on a rented server and uploads it to the tiles bucket under `city3d/nl/`. Buildings
keep their real roof shapes (`VTM1`, `solid_tile.py`, read by `solidTile.ts`). The site serves the files at
`/tiles-r2/city3d/nl/` (`server/cityTiles.ts`) and reads the list in pieces (`regions.ts`). Until `index_parts.json` is in
the bucket nothing shows, and nothing is broken. A trial writes `test_index_parts.json`, which the site never reads.
Sources: 3DBAG (CC BY 4.0), Beeldmateriaal photos (CC BY 4.0), AHN heights (CC0). Wall colors and windows are estimated.

## The sign-in page's night city

`night/` draws Uptown Charlotte after dark from the same tiles: `render.mjs` draws, `finish.py` adds the glow and writes
`client/src/assets/night-city-*.webp`, and prints the window list kept in `client/src/lib/nightCity.ts`. Only the county and
laser-scan buildings are used, not the OpenStreetMap ones. Which windows are lit is made up.
