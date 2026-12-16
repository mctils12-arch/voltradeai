# Camera adapters — how to add a source

The Cameras group on /data is one shared pipeline (`server/cameras.ts`,
`client/src/lib/cameras.ts`, `client/src/components/CameraViewer.tsx`).
A new source is ONE adapter file + one registry line + its attribution.
You never touch caching, rate limiting, the still proxy, snapping, the map
symbol, the zoom tiers or the viewer.

## 0. Is the source allowed? (hard limit — check first)
Only cameras an OWNER deliberately publishes for public viewing, under terms
that allow this use: a DOT/511 open feed, an agency webcam page with a
documented feed, NPS/USGS webcams. NEVER: Insecam-style lists, port scans,
unsecured devices, anything behind a login, scraping against terms, keys
lifted from a site's JavaScript. If the feed needs a key, the key goes in a
Railway env var read by the adapter (never in code), and the adapter returns
`[]` with one loud log line when the var is unset. Record the terms URL and
whether commercial use is allowed.

## 1. Write `server/cameraAdapters/<source>.ts`
Export a pure parser (`parseX(json) => IngestedCamera[]`) and a
`CameraAdapter` object:

| field | meaning |
|---|---|
| `id` | short slug, prefix of every camera id (`<id>:<source_id>`) |
| `label`, `credit`, `terms_url`, `commercial_ok` | shown in the viewer + legend; must match `datacore/attributions.json` |
| `catalogTtlMs` | how often the server re-reads the catalog (one call per server) |
| `minStillIntervalMs` | floor between two fetches of one camera's still |
| `stillRatePerSec`, `stillBurst` | per-source still budget — set from the source's published rate limit, else be gentle (≤ 4/s) |
| `fetchCatalog(fetch)` | fetch + parse; throw on total failure (the service keeps last-known and logs loudly) |
| `roadSnap` | `false` for cameras that watch no road (volcano, buoy, park webcams): never snapped, published position kept |

Per camera (`IngestedCamera`, schema in `server/cameras.ts`):
- `src_lat/src_lon` exactly as published (set `lat/lon` to the same; the
  shared snap step moves them and records `snap_m`).
- `heading_deg` ONLY from a field that states where the camera FACES
  (degrees, or a compass word the source documents as the view direction).
  A road's travel direction is NOT a heading → `road.travel_direction`.
  Unknown → `null` (the client draws the icon un-rotated, no arrow, no cone).
  Name the field in `heading_field`.
- `still_url` (server-only) — restrict it to the source's own host.
- `stream_url` only for an embeddable stream the source itself offers.
- `still_update_s` — the source's own stated refresh period, if published.
- `sensors` — only readings the source links by its own station id or a
  co-location it documents (`link` says which). Native units; the client
  converts through `units.ts`.

## 2. Register
Add one line to `CAMERA_ADAPTERS` in `index.ts` (alphabetical). Then, for the
panel row (SHARED commit): a `cameras_<id>` entry in `datacore/layers.json`
with `"group": "cameras"` (copy `cameras_caltrans`), and a
`cameras_<id>: "cameras",` line in datamap.tsx's `LAYER_GROUP` (the
layersWiring ratchet requires it). The client picks the source up by the
`cameras_` prefix — no other client change: icon, tiers, legend, viewer and
the `?sources=` catalog filter are shared.

Sources that serve a still only through an HTML page or a login are not
adapters. A source with a live stream: set `stream_url` only to an HTTPS
stream the source publishes for embedding (HLS plays natively in Safari; the
viewer offers "Live video" only where the browser can play it).

## 3. Attribution + licensing
Additive entries in `datacore/attributions.json` (`commercial_ok`),
`datacore/LICENSING_AUDIT.md`, and the `cameras` layer's sources in
`datacore/layers.json` (SHARED commit).

## 4. Test
`server/cameraAdapters/<source>.test.ts` against a small saved fixture of the
real feed: ids stable, coordinates verbatim, heading null unless the source
publishes one, still host restricted, out-of-service flagged. Verify a sample
of cameras against high-zoom satellite imagery (is the point on the road the
name says?) and record what you checked.
