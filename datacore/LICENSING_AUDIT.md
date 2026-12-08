# Data Licensing Audit — resell vs display, per source

Monetization readiness item 2 (human-approved 2026-07-04 as pre-revenue
prep; items 1 and 4 of the checklist wait for the charge decision).
This is the standing register the API's LICENSE_MARKS derive from.
RE-VERIFY EVERY ROW AT SWITCH — terms change; each row names its
source-of-truth URL. "Resell" = include in a paid data API response.
"Display" = show on our site with attribution only.

| Source | License | Resell in paid API? | Conditions |
|---|---|---|---|
| SEC EDGAR (Form 4, 8-K) | US public domain | YES | none; courtesy attribution |
| NOAA/NWS (radar) | US public domain | YES (as display tiles we don't — see OWM row for why tiles differ) | none |
| USGS (3DEP, Landsat) | US public domain | YES | none |
| EIA (crude storage) | US public domain | YES | none |
| USDA (CDL) | US public domain | YES | none |
| NASA FIRMS (fires) | Open, attribution | YES | credit NASA FIRMS/LANCE; safety-of-life disclaimer travels with every response |
| Digitraffic FI (trains) | CC BY 4.0 | YES | attribution required |
| Entur NO (trains) | NLOD | YES | attribution required |
| adsb.lol (aircraft) | ODbL 1.0 | YES, share-alike | derived DATABASES must be offered under ODbL + attribution; constrains exclusivity claims; positions + aircraft-derived stats endpoints carry the mark |
| airplanes.live, adsb.fi (fallbacks) | Non-commercial | NO | must leave the chain at switch (checklist item 1; runtime guard already enforces) |
| aisstream.io (vessels) | ToS-conditional | CONDITIONAL | re-read redistribution terms at switch; vessel + AIS-derived endpoints marked conditional until then |
| OpenWeatherMap (temp/wind tiles) | Display product | NO | excluded from the data API entirely; on-map display with attribution only |
| Copernicus S1/S2 (imagery) | CC BY-SA-like open license (free incl. commercial) | YES | attribution "Contains modified Copernicus Sentinel data [year]" |
| WRI GPPD (power plants) | CC BY 4.0 | YES | attribution required |
| Natural Earth (borders; since 2026-12-07 also 10m land + minor islands + 50m countries as a BUILD-TIME input for the submarine cables layer's section-end and landing-country classification, nothing of it shipped) | Public domain — re-read at the source 2026-12-07 (naturalearthdata.com/about/terms-of-use: "All versions of Natural Earth raster + vector map data found on this website are in the public domain … commercial purposes") | YES | none (courtesy credit shown on the cable card) |
| US EIA pipeline layers (crude oil trunk, petroleum products, HGL, natural gas interstate/intrastate) via DOE NETL's federal ArcGIS copy (arcgis.netl.doe.gov Hosted/EIA_pipeline_data) — pipelines layer | Read at the source 2026-12-07 (eia.gov/about/copyrights_reuse.php: "U.S. government publications are in the public domain and are not subject to copyright protection. You may use and/or distribute any of our data, files, databases ... you should use an acknowledgment"). EIA's own atlas service now answers "Token Required"; the Esri-hosted copies carry the Esri Master License Agreement and are NOT used | YES | acknowledgment "Source: U.S. Energy Information Administration" on the card |
| Norwegian Offshore Directorate FactMaps transport pipelines (layer 6100) — pipelines layer | NLOD 2.0 (factpages.sodir.no: "may be used in accordance with Norwegian Licence for Open Government Data (NLOD)"; re-read 2026-12-07) | YES | NLOD attribution sentence on the card |
| OpenStreetMap man_made=pipeline with an oil/gas substance tag — pipelines layer | ODbL 1.0 | YES, share-alike | credit on card and legend; the .pmtiles is a produced work, not offered for download |
| ENTSOG Transparency Platform (EU gas flows) — NOT ingested, filed | Read 2026-12-07 (ENTSOG TP Terms and Conditions of Use, art. 5.1-5.2): "you may download, store and use the contents of the ENTSOG TP in good faith ... provided you keep intact all ... proprietary notices", citation "ENTSOG TP [DD-MM-YYYY] transparency.entsog.eu/"; art. 3 reserves all property rights; no express right to redistribute | CONDITIONAL | display-only at most until ENTSOG confirms redistribution in writing; research/open_questions.md (pl-1) |
| PHMSA National Pipeline Mapping System — NOT used | Public viewer only; GIS export restricted to government and pipeline operators | NO | — |
| BOEM Data Center, Platform Structures (offshore platforms layer, US Gulf) | Read at the source 2026-12-07 (boem.gov/Disclaimer: "Information presented on this website is considered public information and may be distributed or copied. Use of appropriate byline/photo/image credit is requested."); US federal work | YES | credit "BOEM Data Center" on the card |
| Norwegian Offshore Directorate (Sodir) FactPages, fixed facilities (offshore platforms layer) | NLOD 2.0 — read at the source 2026-12-07 (factpages.sodir.no: "The content on the FactPages may be used in accordance with Norwegian Licence for Open Government Data (NLOD)"; data.norge.no/nlod/en/2.0 §2 "use the information for any purpose", §5 attribution) | YES | card carries "Contains data under the Norwegian licence for Open Government data (NLOD) distributed by the Norwegian Offshore Directorate"; positions converted ED50 -> WGS84 (a change, stated) |
| OpenStreetMap offshore platforms (man_made=offshore_platform, seamark:type=platform) | ODbL 1.0 (see the cables row) | YES, share-alike | credit on the card and legend |
| Global Energy Monitor trackers (ALL GEM-derived layers and LICENSE_MARKS, not only extraction) | Read at the source 2026-12-07: the tracker pages say "All Global Energy Monitor tracker data are freely available under a Creative Commons Attribution 4.0 International Public License unless otherwise noted", BUT the download form (globalenergymonitor.org/projects/global-oil-gas-extraction-tracker/download-data) requires ticking "I will not use this data for commercial purposes — I Agree" and points to a "commercial exemption" page (globalenergymonitor.org/commercial-exemption) | CONDITIONAL — HUMAN DECISION | a contractual non-commercial promise at download sits on top of the CC BY notice; whoever downloaded our copy (gem-data.zip) may have agreed to it. Not used by the offshore platforms layer; existing GEM layers unchanged pending the owner's decision (research/wishlist.md 2026-12-07) |
| OpenStreetMap (submarine cables layer, `seamark:type=cable_submarine` + parent relations) | ODbL 1.0 — read at the source 2026-12-07 (openstreetmap.org/copyright: "free to copy, distribute, transmit and adapt our data, as long as you credit OpenStreetMap and its contributors. If you alter or build upon our data, you may distribute the result only under the same license") | YES, share-alike | credit "© OpenStreetMap contributors" + name/link the ODbL (on the map source, legend and card); the derived cable file must be offered under ODbL |
| Wikidata (cable facts: length, in-service year, owners, ends; joined only via an explicit `wikidata`/`wikipedia` tag) | CC0 — read at the source 2026-12-07 (wikidata.org/wiki/Wikidata:Licensing: "All structured data … is released into the public domain under Creative Commons Zero") | YES | none required; courtesy credit "Wikidata (CC0)" shown on the card |
| EMODnet Human Activities cables (NOT ingested; assessed 2026-12-07) | "Telecommunication Cables (schematic routes)": EMODnet's own record says "the underlying data is property of Telegeography" → NO (same gate as TeleGeography CC BY-NC-SA). "Cables, Power / Telecommunication, Actual Routes" (records 41b339f8…, 39ebe289…): record-level use constraint CC BY 4.0, data originator Cogea Srl; the telecom record lists "France - SIGCables - Orange ©" among its resource providers, and EMODnet's Terms of Use tell users to "consult any use restrictions or licences of individual data originators" | schematic: NO; actual routes: CONDITIONAL | actual routes would be a second geometry source over OSM (dedupe + per-originator check needed); filed as a follow-up in research/wishlist.md 2026-12-07, not merged |
| TeleGeography submarine cable map data (NOT used) | Read at the source 2026-12-07 (www2.telegeography.com/submarine-cable-faqs-frequently-asked-questions): "We no longer maintain or update a GitHub repository for our data … The raw, geocoded data underlying TeleGeography's interactive maps is available via an annual license"; the CC BY-SA 4.0 grant there covers map images/screen captures, not the data; the last public data mirror carried CC BY-NC-SA 3.0 (non-commercial) | NO | open licence gate (CLAUDE.md EARTH TWIN); annual licence, price by request — research/wishlist.md 2026-12-07 |
| ESA WorldCover / JRC GFC2020 / JRC GSW (atlas) | CC BY 4.0 / free-with-attribution | YES (as derived stats; tile passthrough NO — serve from origin) | attribution per layer; GFW named as tile service where used |
| OUR DERIVED datasets (port dwell, shadow stats, transit counts, tank-fill readings, entity timelines) | Our work product | YES | ODbL inputs taint aircraft-derived DATABASES share-alike; AIS-derived stats inherit the aisstream condition; imagery-derived readings carry Copernicus attribution |
| Waitlist emails / any PII | First-party PII | NEVER | never exposed via any API (manifested) |

Enforcement today: server/apiProduct.ts LICENSE_MARKS carries the
per-endpoint marks; the providerCompliance.ts tripwire degrades
/api/health if billing signals appear with a non-commercial provider in
the aircraft chain. At switch: re-verify every row from its primary
source, then update LICENSE_MARKS in the same PR as the verification
note here.
