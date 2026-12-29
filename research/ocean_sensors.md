# Underwater sensors and beacons: public-data inventory (2026-12-15)

Owner's ask (Mike, 2026-12-15, by voice): "can we find these underwater sonar beacons ... any public data out there that's been classified, declassified, found out ... look for it and then implement. We do have buoys already on the map."

LIMIT (binding, from the task): only officially published, declassified or openly licensed sources. No leaked classified documents; no compiling or inferring locations of current classified military sensors; historical, officially acknowledged sites are fine; approximate locations labelled; nothing fabricated. No leaked source was used or needed for anything below.

Built from this inventory: the `ocean_sensors` map layer (scripts/ocean_sensors_build.py, client/src/lib/oceanSensors.ts). Research done 2026-12-15 by a research subagent and checked by the session (every endpoint tested from this workspace; licences read at the URLs given).

## Not a duplicate of the buoys layer

The "buoys" layer draws NOAA NDBC `latest_obs.txt` (about 890 surface buoys and C-MAN stations). Checked at build time (`dart_in_buoys_feed` in the file is empty): none of the 76 DART stations in `activestations.xml` (`type="dart"`) appears in that feed, and no Argo float or IOOS glider does either. Four OOI moorings stand at the same site as an NDBC buoy (CE02SHBP / 46097, CE07SHSM / 46099, CP11NOSM / 44079, CP11SOSM / 41083, within 2 km): they are drawn, because their instruments are on the sea floor or below the surface and are not the buoy's surface readings, and their card names the buoy as the same site.

## Inventory

| Source | What it is | Coverage | Live? | Endpoint (tested) | Licence (where read) | commercial_ok | Verdict |
|---|---|---|---|---|---|---|---|
| Argo profiling floats | Autonomous floats drifting at ~1,000 m, profiling to 2,000 m, surfacing ~every 10 days | Global, ~4,400 floats that surfaced in the last 30 days (20,732 ever) | Daily index | `https://data-argo.ifremer.fr/ar_index_global_prof.txt.gz` (59 MB CSV), HTTP 200 | CC BY 4.0, SEANOE DOI 10.17882/42182 (seanoe.org/data/00311/42182); acknowledgement sentence at argo.ucsd.edu/data/acknowledging-argo | true | BUILT (last surfacing position; the card says it has drifted since) |
| DART tsunami stations | Bottom-pressure recorder on the sea floor + surface relay buoy | 76 stations listed (40 with a DART feed flag) | Station list daily; data 15-min | `https://www.ndbc.noaa.gov/activestations.xml`, HTTP 200 | US government work, public domain (ndbc.noaa.gov/disclaimer.shtml) | true | BUILT |
| CTBTO IMS hydroacoustic network | 6 underwater hydrophone stations (cabled to shore) + 5 island T-phase seismometer stations, HA01-HA11 | Global, 11 stations | Static | IMS map PDF May 2026, `https://ctbto.org/sites/default/files/2026-06/IMS-Map_noborder_May2026_web.pdf`, HTTP 200 (the HTML pages answer 403 to scripts) | No open licence; official public-information publication ("The designations of the facilities as provided in this map, including the names and geographical coordinates, reflect their current location ...") | null (not stated) | BUILT at the NOMINAL station location to 0.1 degree. Individual hydrophone positions are released only to registered vDEC users under a no-redistribution contract: NOT used |
| OOI arrays (Regional Cabled Array, Endurance, Pioneer, Global) | Cabled sea-floor nodes, profilers, moorings | Off Oregon/Washington, Mid-Atlantic Bight, Irminger Sea | Live for cabled sites | `https://erddap.dataexplorer.oceanobservatories.org/erddap/tabledap/allDatasets.csv`, HTTP 200 | "All OOI data are freely available ... The only requirement for use of OOI data is to acknowledge OOI as its source" (oceanobservatories.org/how-to-use-acknowledge-and-cite-data); dataset licence text says not for operational use | null | BUILT: 16 cabled sites as observatory nodes; uncabled sites only when a sea-floor or sub-surface package delivered data in the last 365 days (5) |
| MBARI MARS | Cabled observatory node at 891 m | 1 node, Monterey Bay | Static position | mbari.org/mars ("MARS is located at latitude North 36 degrees 42.7481 minutes and longitude West 122 degrees 11.2139 minutes.") | Published fact | true | BUILT |
| IOOS glider DAC | Buoyancy gliders | 14 active (December is low season) | Hourly | `https://gliders.ioos.us/erddap/tabledap/allDatasets.csv` + one query per dataset, HTTP 200 | NCEI archive record CC BY 4.0; per-dataset licence text varies | null | BUILT (last reported position) |
| Historical SOSUS / IUSS Naval Facility shore stations | Cold War shore terminals of the Sound Surveillance System (mission declassified 1991) | ~25 shore stations | Static (closed) | Archived Commander, Undersea Surveillance pages (`public.navy.mil/subfor/cus/Pages/NAVFAC_*.aspx` via the Internet Archive); csp.navy.mil answers 403 to scripts | US government work (history pages); positions as facts from each facility's Wikipedia article (CC BY-SA) | true | BUILT for the 4 with an official Navy page in hand: Centerville Beach, Cape Hatteras, Nantucket, Bermuda (shore facility location, approximate). Point Sur and Barbados were placed but have no official Navy citation yet: left out. The other ~20 were not placed this session (Wikipedia rate-limited the workspace) |
| OceanSITES moorings | Long-term reference moorings | 64 operational | Mostly static (deployment positions) | OceanOPS API `https://www.ocean-ops.org/api/1/data/platform?...`, HTTP 200 | CC BY 4.0 per NCEI, but the OceanSITES manual says "User must contact PI prior to any commercial use" | false/unverified | LATER: positions are deployment positions, often years old; 1 overlaps an NDBC buoy (00N03 / 15009) |
| Ocean Networks Canada (NEPTUNE, VENUS) | Cabled observatory nodes | ~10 nodes, BC coast | Live | Oceans 3.0 API needs a free token | CC BY 4.0 for data ONC owns alone | true (ONC-owned) | LATER: register a free token (no spend) |
| NIED DONET / S-net / N-net (Japan) | ~230 cabled sea-floor seismic/pressure stations | Japan trench | Static list | `https://www.seafloor.bosai.go.jp/st_info` (HTML), HTTP 200 | "re-distribution (secondary distribution), selling or alteration of data files is prohibited" (mowlas.bosai.go.jp/policy/data) | false | RULED OUT under current terms (redistribution prohibited); the list was not copied |
| EMSO nodes | European cabled / standalone observatories | 11 regional facilities | Mixed | No machine-readable list found (node page 404) | not read | unverified | LATER |
| NOAA PMEL hydrophone moorings | Research hydrophones (e.g. autonomous moorings in the sound channel) | Research deployments | Archival | pmel.noaa.gov/acoustics (HTML only) | US gov | true | LATER: no position feed |
| Seafloor GNSS-acoustic geodesy (Japan Coast Guard SGO-A, UW) | Sea-floor geodetic transponders | ~20-50 sites | Static | not searched this session | — | — | LATER |

## Ruled out, and why

- Exact positions of the CTBTO hydrophones (individual sensors): released only to registered vDEC users under a contract that forbids redistribution. We show the nominal station location the CTBTO publishes.
- Offshore SOSUS / IUSS array and cable positions, and any current IUSS or other military sensor: never officially published. Nothing was compiled or inferred; only the acknowledged historical shore stations are shown. Active commands (e.g. NOPF Whidbey Island, NOPF Dam Neck) are not drawn.
- Any leaked document or speculative "sonar beacon" list: none used; none needed. No source in this inventory has leak provenance.
- NIED data files: redistribution prohibited by NIED's terms.

## Cross-system ties (only real ones)

- Hydrophone stations ↔ submarine cables: the CTBTO says its hydrophone stations "are connected by 20 - 200 km long underwater cables to a land facility for real-time data transmission" (IMS map, May 2026). Real; stated on each hydrophone card. The cables themselves are not in our cable sources.
- OOI Regional Cabled Array ↔ submarine cables: "900 kilometers of electro-optical cables" link seven primary nodes to the shore station in Pacific City, Oregon (oceanobservatories.org/regional-cabled-array). Real; stated on the OOI cabled cards. Whether OpenStreetMap charts that cable: to check (open question below).
- MBARI MARS ↔ submarine cables: a "52-km (32-mile) undersea cable that carries data and power" (mbari.org/mars). Real; on the card.
- OOI moorings ↔ NDBC buoys (buoys layer): same physical sites (above). Real; named on the card, nothing duplicated.
- SOSUS history: Point Sur's processing moved to Centerville Beach in 1984 (CUS history, via Wikipedia). Historical fact, not shown as a link on the map.
- Cable ships near observatory nodes: NOT wired. A cable ship near a node is operational context at most (maintenance cruises); we have no source that says a given ship worked a given node, and inferring it would be speculation.
- Hydrophones ↔ earthquakes / nuclear tests layers: the T-phase and hydroacoustic stations exist to detect underwater explosions and earthquakes. A real purpose link, not a data link: we do not have their detections (vDEC only). Not wired.

## Open questions (filed, testable)

1. OOI Regional Cabled Array backbone in our cable layers: does OSM or EMODnet chart the Pacific City cable? Test: query the cable files within 5 km of the RCA nodes; if absent, it is a candidate OSM contribution, not something to draw from OOI's schematic.
2. Live refresh: Argo floats and gliders move daily; a server poller (ar_index_this_week_prof.txt, 1.7 MB) would replace the daily snapshot. Ladder: RAW overlay, no gates; cost one fetch a day.
3. ONC token (free) would add ~10 cabled nodes with CC BY 4.0 data.
4. Salinity (2026-12-28): the map has an estimated field (NASA SMAP + NOAA CFSv2, server/oceanSalinity.ts) and the floats' measured values on their cards. Open: a field made from the floats themselves (about 4,000 dives in 10 days, far too sparse for 0.25 degree) would check the estimate daily; test on the month's dives, report the error by sea.
