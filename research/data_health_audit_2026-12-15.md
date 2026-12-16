# Data health audit — every /data layer against production (2026-12-15)

Owner directive (Mike, 2026-12-15, by voice): "It's got to function properly ... it can't get stale over
time. Why are we getting stale data in these other places? How are we checking that the data is still
good? How are we checking that the APIs are still good?"

Method: read production read-only at 2026-12-15 23:52Z (server_version 1.0.1708):
`/api/data/freshness` (the ONE freshness table, 162 rows), `/api/data/layers` (261 layers),
`/api/health`, and the routes of every stale row. Every layer was traced layer -> client fetch -> route
-> the writer of its source (subagent trace, reviewed; result committed as `datacore/layer_sources.json`).
No DIAG_TOKEN and no R2 credentials were present in this session.

## Ranked: what is stale or broken, and why

| # | What the viewer sees | Source row | Age | Root cause | Who can fix |
|---|---|---|---|---|---|
| 1 | FAA Sectional, TAC, IFR Low, IFR High chart basemaps | `faa:chart:*` (4 rows) | edition 2026-09-03, **47 d past expiry** | The FAA's own ArcGIS tile service has not updated since 09-03. Our own bake (`scripts/faa_charts/run.py`), built to get past that lag, has never published an edition: it needs `R2_ACCOUNT_ID` and `R2_TILES_BUCKET` where it runs. | Owner: add the two env vars to the chart-bake routine's environment (wishlist.md 2026-12-05 item 2). |
| 2 | US power plants layer | `dataset:powerplants` | built 2026-09-14, **93 d, past its 90 d limit** | The builder is session-run, never scheduled: `datasets.json` says it is scheduled "once it publishes through publish_repo_build", which it does not yet. No session rebuilt it. | A session: route `build_powerplants.py` + the EIA-860M refreshers through `dataset_manifest.py publish_repo_build`, then schedule it (queued, open_questions.md). |
| 3 | (no map layer; the strategic-site air-quality archive) | `archive:airquality` | newest 2026-10-09, **68 d** | Google Air Quality API answers HTTP 403 SERVICE_DISABLED on the key's project — the API or its billing was switched off around 10-06. The route says so; the freshness row did not (note was null). | Owner: pick an option in wishlist.md 2026-12-05 (re-enable, or retire). |
| 4 | Orbital satellites layer works; the server-side satellite archive is empty | `archive:satellites` | **no record ever** | CelesTrak firewalls Railway (R17). The map layer is unaffected: the browser fetches CelesTrak and falls back to the GitHub mirror relay. Only server-side archiving and server-computed ties are blocked. | Known relay decision (orbital_program.md). |
| 5 | **245 of 261 layers showed no age at all** in the layers panel | — | — | The generator of the "nobody noticed" problem: the freshness table already judged #1–#4 (and /api/health has read `degraded` for weeks), but only 16 layers were joined to it, so a stale layer looked exactly like a live one on the map. | **Fixed this session** (below). |
| 6 | 10 layers served by a server route with no freshness row: weather_temp, weather_wind (OpenWeatherMap proxy), superfund, waterviolators, radiation, meteors, and four derived joins (shadowstats, portdwell, graph, fleet_utilization) | — | unknown | Their pollers write no archive manifest, so the table cannot judge them. Listed as "served live, no record yet" — a gap shown, not hidden. | Next PR: a heartbeat per poller (the `heartbeat` CadenceSpec path already exists) so each gets a row. |
| 7 | 14 layers fetched by the browser straight from the provider (9 NASA GIBS products, NOAA nowCOAST radar, CelesTrak, FEMA flood zones, JRC water, GFW forest) | — | unknown to the server | The server never sees these requests. | Next PR: a scheduled provider contract probe (status + schema + non-empty + a sane date) per host, writing a row each. |
| 8 | Built datasets judged "fresh" while months old (e.g. powergrid sets ~137 d under an 8,760 h limit) | `dataset:powergrid_*` | ~137 d | Not a fault by its declared contract, but a viewer could read "fresh" as "current". | Now shown with its age on the layer row and the Data quality page, not only a status word. |

Nothing in this audit is new to the monitoring: items 1–4 were all on `/api/health` as `degraded` and
in wishlist.md. What was missing is that **the map itself never said so**, and owner-blocked items had
no recurring place in the daily summary.

## What now catches it automatically (this session's PR, v1.0.1710)

- `datacore/layer_sources.json`: one freshness contract per layer (row it is judged by, or an honest
  class: browser-fetched with its provider, server-live with its route, static, base, planned).
  Ratchet test: a layer cannot be added to `layers.json` without declaring where its freshness comes
  from, and every row it names must be one the table produces.
- `/api/data/layers`: every layer carries `contract` {status, alarm, age, reason}. A late/stale/no-data
  layer is labelled on its own row ("stale · 93 d old", red) and its name dims.
- `/api/data/freshness` carries `layers`: the Data quality page gains a **Map layers** section — every
  layer, flagged ones first with their reason; browser-fetched ones listed as "not judged" with the
  provider named, never shown as fresh.
- `scripts/session_health_check.py` `check_map_layers`: the after-close summary gets a "Map layers"
  WARN line naming each flagged layer family, its age and the reason.

## Not done here (queued, each its own PR)

- Heartbeat rows for the 10 server-live layers (item 6).
- A scheduled provider contract probe for the 14 browser-fetched hosts and every server poller's
  upstream (item 7): HTTP status, schema shape, non-empty, sane newest date, key expiry.
- Auto-failover: the aircraft chain already fails over (adsb.lol -> airplanes.live -> adsb.fi) and logs
  a fall-through; no other layer has a second provider today. A failover needs a real second source
  per layer (BUILD-FIRST), so it is filed per layer rather than built generically.
- Freshness row notes for a key-gated poller in an error state (item 3's row said `null` while the
  route knew "SERVICE_DISABLED"): feed the poller's last issue into the row note.
- Power-plant rebuild scheduling (item 2).
