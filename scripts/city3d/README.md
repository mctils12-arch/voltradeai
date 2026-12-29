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

## A place from open outlines: New York and London

    python3 open_buildings.py new-york --cache FOLDER     # about 2 minutes; also: london

One command, no laser scan and no rented server: Overture Maps buildings and building parts (mostly OpenStreetMap, ODbL,
so `o` files only), from Overture's own downloader (the script prints the two commands when the files are missing), on the ground of the AWS Terrain Tiles. To add a place, give it a box and
wall colours in `PLACES` there, and its box and note in `PLACES` in `client/src/lib/city3d/regions.ts`.

- New York, 215,188 buildings: 96% have a height in the source. London, 193,149: 14% have a height, 39% a floor count
  (3.3 m a floor), 47% neither: those get the middle height of the eight nearest known buildings of their size.
- A height that a program read off satellite pictures (Overture names it "Microsoft ML Buildings") is far too low for towers: a count of
  6 floors or more wins over it. `HEIGHTS` holds published or measured heights of towers the source has wrong,
  `WINGS` two whose block is lower than the tower on it. A height nobody gave stays under 30 m.
- Setbacks, spires and domes are there where OpenStreetMap has building parts. Pointed and round roofs under 6 m are drawn in steps; taller ones, and tower sides
  that lean over 60 m or more, are smooth faces in the `s` file.
- Wall colour and material are the source's where it gives them (about 13,200 New York shapes have a colour), toned down because
  listed colours are stronger than weathered walls. The rest is estimated. Windows are always estimated.
- Roofs take the map's own aerial picture (Esri World Imagery, fetched by the browser, never stored in the tiles).

- Trees, New York only so far: `python3 scan_trees.py new-york --cache FOLDER` (about 3 minutes, after the buildings) reads the
  USGS laser scan flown 2013 to 2014 and keeps what stands 2.5 to 40 m up outside every outline and off every bridge, where many
  pulses came back more than once. 1.9 m cells, 6.4 million of them with a tree, heights to 2 m, 4.5 MB. All tiles together may take 60 MB on the site and take 59: the next city's go to the tiles bucket, like the Netherlands'. London has no such scan in that bucket.

### Famous buildings and the look of the walls

- `landmarks.py` holds one function a famous building (Empire State, Chrysler, Citigroup Center, 53 West 53rd, One Vanderbilt, 270 Park; in London the Shard, the Gherkin, 122 Leadenhall Street, St Paul's, the Elizabeth Tower and the Palace of Westminster) and a list of about thirty
  more whose wall colour the source leaves out. Heights and shapes come from published descriptions. Openly licensed photos
  were looked at to judge colour and proportion; no photo or model is copied into anything. Shapes upright blocks cannot give
  are written as a small `s` file (`VTM1`) beside the tile's `o` file.
- `facades.py FOLDER` renders the 27 wall types of `client/src/lib/city3d/kits.ts` with Blender's path tracer (`pip install bpy`,
  no graphics card needed): original work, no photo textures. `pack_looks.py FOLDER` packs them into `client/public/city3d/looks/`.

### Real photos on the walls (Midtown, Lower Manhattan, the City of London, Canary Wharf, Uptown Charlotte)

`shared/cityPhotoSets.ts` lists openly licensed photos (paid use allowed with credit, no share-alike), where each was taken
from, and the places that have changed since. The map lays them back onto the buildings (`client/src/lib/city3d/photo.ts`);
the site fetches each photo from Wikimedia Commons once and serves its own copy (`server/cityPhotos.ts`). Computers only.
Each is kept 3,840 x 3,840, packed for the graphics card in the visitor's own browser (`bc7.ts`, `photoWorker.ts`): a byte a dot
in place of four. A card that cannot read those gets 2,048 x 2,048 as before.

- A piece of wall no photo shows repeats what is seen of the same building, else it stays drawn. Midtown's photos are from 2009 to 2023. London's seven are from one airship flight in July 2026, the City's towers all seen from the south: their north sides repeat what is seen of the same building. Lower Manhattan's are from the rivers (2023) and one helicopter (2018); its north sides repeat too. A photo taken from the water is not used under 26 m, where boats, piers and trees stand in front, and there sky counts as sky only where it is plain: glass towers are as blue. `right` leaves out the edge of a photo where a tree stands in front.
- To add a photo: note its position, view and focal length from its details, then line up eight or more roof corners of known
  buildings until they sit within about a building's edge of the picture, and list newer buildings as gaps.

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
