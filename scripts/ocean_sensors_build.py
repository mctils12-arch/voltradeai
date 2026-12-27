#!/usr/bin/env python3
"""
Ocean sensors: underwater and sea-floor instruments from lawfully published
sources (Mike, 2026-12-15, by voice: "can we find these underwater sonar beacons
... any public data out there that's been classified, declassified, found out
... look for it and then implement. We do have buoys already on the map.").

RAW overlay (positions and identities as each operator publishes them; no
interpretation). The full inventory, what was ruled out and why, and the
cross-system ties are in research/ocean_sensors.md.

LIMIT (binding): only officially published, declassified or openly licensed
sources. No leaked documents; no current classified military sensors; nothing
inferred. The historical SOSUS rows are Cold War SHORE STATIONS the US Navy
itself documents (the SOSUS mission was declassified in 1991); no offshore array
or cable position is shown, because none was ever officially published.

KINDS (one symbol each, client/src/lib/oceanSensors.ts):
  float       Argo profiling floats: last surfacing position of every float that
              profiled in the last ARGO_DAYS days (Argo GDAC index, Ifremer;
              CC BY 4.0). A float spends ~10 days drifting at depth between
              surfacings: the dot is where it last surfaced, not where it is now.
  glider      Ocean gliders reporting in the last GLIDER_DAYS days (US IOOS Glider
              DAC ERDDAP; last reported position).
  pressure    DART tsunami stations (NOAA NDBC activestations.xml type="dart"): a
              bottom-pressure recorder on the sea floor with a surface relay
              buoy. None of them is in the NDBC latest_obs feed the map's
              "buoys" layer draws (checked at build: `dart_in_buoys_feed`).
  hydrophone  CTBTO International Monitoring System hydroacoustic stations
              HA01-HA11 (6 underwater hydrophone stations, 5 island T-phase
              seismometer stations), at the NOMINAL station location the CTBTO
              publishes to 0.1 degree. Individual hydrophone positions are
              released only to registered vDEC users and are not used.
  observatory Cabled observatory nodes: OOI Regional Cabled Array and Endurance
              cabled sites (positions from OOI's own dataset metadata) and the
              MBARI MARS node (position MBARI publishes).
  mooring     OOI moorings with sub-surface or sea-floor packages (uncabled)
              that delivered data in the last MOORING_DAYS days.
  sosus       Historical SOSUS / IUSS Naval Facility shore stations, each with an
              official US Navy (Commander, Undersea Surveillance) history page;
              placed at the facility's published location (approximate).

Output: client/public/ocean/ocean_sensors.json (committed snapshot; rebuilt by
hand or by the dataset-age routine, datacore/datasets.json `ocean_sensors`).

    python3 scripts/ocean_sensors_build.py [--cache DIR]
"""
import argparse
import csv
import gzip
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone

# rows a parser could not read, by reason: reported in the build summary so a
# source whose format drifts shows up as a jump here, never as a silent drop
SKIPPED = Counter()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_REL = "client/public/ocean/ocean_sensors.json"
OUT = os.path.join(ROOT, OUT_REL)
DATASET_ID = "ocean_sensors"
BUILDER = "scripts/ocean_sensors_build.py"
USER_AGENT = "voltradeai-reference-geography/1.0 (ocean sensors layer build)"

ARGO_INDEX = "https://data-argo.ifremer.fr/ar_index_global_prof.txt.gz"
NDBC_ACTIVE = "https://www.ndbc.noaa.gov/activestations.xml"
NDBC_LATEST = "https://www.ndbc.noaa.gov/data/latest_obs/latest_obs.txt"
GLIDER_ERDDAP = "https://gliders.ioos.us/erddap"
OOI_ERDDAP = "https://erddap.dataexplorer.oceanobservatories.org/erddap/tabledap/allDatasets.csv"

ARGO_DAYS = 30
GLIDER_DAYS = 3
MOORING_DAYS = 365
MAX_FEATURES = 8000  # Law IV cap; client mirrors it as OCEAN_SENSORS_MAX_FEATURES

KINDS = ("float", "glider", "pressure", "hydrophone", "observatory", "mooring", "sosus")

SOURCES = {
    "argo": {"name": "Argo Program (GDAC index, Ifremer)", "url": "https://argo.ucsd.edu/data/acknowledging-argo/",
             "licence": "CC BY 4.0 (SEANOE DOI 10.17882/42182)", "commercial_ok": True,
             "credit": "These data were collected and made freely available by the International Argo Program and the national programs that contribute to it."},
    "ioos-gliders": {"name": "U.S. IOOS National Glider Data Assembly Center", "url": "https://gliders.ioos.us/",
                     "licence": "Open data; per-dataset licence text (NCEI archive record CC BY 4.0)", "commercial_ok": None,
                     "credit": "U.S. IOOS Glider DAC and each glider's operator"},
    "ndbc-dart": {"name": "NOAA National Data Buoy Center, DART stations", "url": "https://www.ndbc.noaa.gov/dart/dart.shtml",
                  "licence": "US government work, public domain", "commercial_ok": True, "credit": "NOAA NDBC"},
    "ctbto-ims": {"name": "CTBTO Preparatory Commission, IMS hydroacoustic network",
                  "url": "https://www.ctbto.org/our-work/ims-map",
                  "licence": "Official public-information publication (IMS map, May 2026); no open licence stated", "commercial_ok": None,
                  "credit": "CTBTO Preparatory Commission, IMS map (May 2026)"},
    "ooi": {"name": "NSF Ocean Observatories Initiative", "url": "https://oceanobservatories.org/how-to-use-acknowledge-and-cite-data/",
            "licence": "Free with acknowledgement (\"The only requirement for use of OOI data is to acknowledge OOI as its source\")",
            "commercial_ok": None, "credit": "NSF Ocean Observatories Initiative"},
    "mbari": {"name": "MBARI MARS cabled observatory", "url": "https://www.mbari.org/mars",
              "licence": "Position published on MBARI's MARS page (a fact)", "commercial_ok": True, "credit": "MBARI"},
    "us-navy-cus": {"name": "US Navy, Commander Undersea Surveillance: Naval Facility histories",
                    "url": "https://www.csp.navy.mil/cus/About-IUSS/Origins-of-SOSUS/",
                    "licence": "US government work, public domain (history pages); positions from each facility's Wikipedia article (CC BY-SA facts)",
                    "commercial_ok": True, "credit": "US Navy CUS history pages; locations via Wikipedia"},
}

# CTBTO IMS hydroacoustic stations as the CTBTO's May 2026 IMS map lists them
# (https://ctbto.org/sites/default/files/2026-06/IMS-Map_noborder_May2026_web.pdf, read 2026-12-15):
# code, name, lat, lon, type. NOMINAL station locations to 0.1 degree.
IMS_HA = [
    ("HA01", "Cape Leeuwin, Western Australia", -34.3, 115.2, "hydrophone"),
    ("HA02", "Haida Gwaii, British Columbia", 53.3, -132.5, "t-phase"),
    ("HA03", "Juan Fernández Island", -33.6, -78.8, "hydrophone"),
    ("HA04", "Crozet Islands", -46.4, 51.9, "hydrophone"),
    ("HA05", "Guadeloupe", 16.3, -61.1, "t-phase"),
    ("HA06", "Socorro Island", 18.7, -110.9, "t-phase"),
    ("HA07", "Flores, Azores", 39.4, -31.2, "t-phase"),
    ("HA08", "BIOT / Chagos Archipelago", -7.3, 72.4, "hydrophone"),
    ("HA09", "Tristan da Cunha", -37.1, -12.3, "t-phase"),
    ("HA10", "Ascension", -8.0, -14.4, "hydrophone"),
    ("HA11", "Wake Island", 19.3, 166.6, "hydrophone"),
]

# MBARI MARS: "MARS is located at latitude North 36 degrees 42.7481 minutes and
# longitude West 122 degrees 11.2139 minutes." (mbari.org/mars, read 2026-12-15)
MARS = ("MBARI MARS science node", 36 + 42.7481 / 60, -(122 + 11.2139 / 60), 891,
        "52 km power and data cable to shore at Moss Landing")

# Historical SOSUS / IUSS Naval Facility shore stations. Only facilities with an
# official US Navy (Commander, Undersea Surveillance) history page are listed;
# the position is the facility's location on its Wikipedia article (approximate).
# Point Sur and Barbados were found without an official page this session and
# are left out until one is cited (research/ocean_sensors.md).
SOSUS = [
    ("NAVFAC Centerville Beach", 40.564315, -124.350642, "1958-1993",
     "https://web.archive.org/web/20151017044933/http://www.public.navy.mil/subfor/cus/Pages/NAVFAC_Centerville_Beach.aspx",
     "https://en.wikipedia.org/wiki/Naval_Facility_Centerville_Beach"),
    ("NAVFAC Cape Hatteras", 35.258167, -75.522056, "1956-1982",
     "https://web.archive.org/web/20150709023422/http://www.public.navy.mil/subfor/cus/Pages/NAVFAC_Cape_Hatteras.aspx",
     "https://en.wikipedia.org/wiki/Naval_Facility_Cape_Hatteras"),
    ("NAVFAC Nantucket", 41.2411972, -70.0070333, "1955-1976",
     "https://web.archive.org/web/20151017053344/http://www.public.navy.mil/subfor/cus/Pages/NAVFAC_Nantucket.aspx",
     "https://en.wikipedia.org/wiki/Naval_Facility_Nantucket"),
    ("NAVFAC Bermuda", 32.264083, -64.877833, "1955-1992",
     "https://web.archive.org/web/20151017052815/http://www.public.navy.mil/subfor/cus/Pages/NAVFAC_Bermuda.aspx",
     "https://en.wikipedia.org/wiki/Naval_Facility_Bermuda"),
]

ARGO_DAC = {"AO": "AOML (USA)", "BO": "BODC (UK)", "CS": "CSIRO (Australia)", "HZ": "CSIO (China)", "IF": "Coriolis / Ifremer (France)",
            "IN": "INCOIS (India)", "JA": "JMA (Japan)", "KM": "KMA (Korea)", "KO": "KORDI (Korea)", "ME": "MEDS (Canada)",
            "NM": "NMDIS (China)", "GE": "BSH (Germany)"}


def _get(url, cache_dir=None, name=None, binary=False):
    path = os.path.join(cache_dir, name) if cache_dir and name else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            body = f.read()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read()
        if path:
            with open(path, "wb") as f:
                f.write(body)
    return body if binary else body.decode("utf-8", "replace")


# ── parsers (pure, unit-tested) ─────────────────────────────────────────────
def argo_last_positions(index_text, now, days=ARGO_DAYS):
    """Last profile per float from the GDAC profile index (CSV after '#'
    comments: file,date,latitude,longitude,ocean,profiler_type,institution,
    date_update). Kept: floats whose last profile is within `days` of `now`
    and has a position."""
    last = {}
    rows = (ln for ln in index_text.splitlines() if ln and not ln.startswith("#"))
    rd = csv.reader(rows)
    header = next(rd, None)
    if not header or header[0] != "file":
        raise ValueError("unexpected Argo index header")
    for r in rd:
        if len(r) < 7 or not r[1] or not r[2] or not r[3]:
            continue
        m = re.match(r"^([a-z]+)/(\d+)/", r[0])
        if not m:
            continue
        wmo = m.group(2)
        if wmo not in last or r[1] > last[wmo][1]:
            last[wmo] = (m.group(1), r[1], r[2], r[3], r[6])
    cutoff = (now - timedelta(days=days)).strftime("%Y%m%d%H%M%S")
    out = []
    for wmo, (dac, d, la, lo, inst) in sorted(last.items()):
        if d < cutoff:
            continue
        try:
            lat, lon = float(la), float(lo)
        except ValueError:
            SKIPPED["argo_unparsable_position"] += 1
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        out.append({"k": "float", "id": wmo, "lat": round(lat, 3), "lon": round(lon, 3),
                    "t": f"{d[0:4]}-{d[4:6]}-{d[6:8]}T{d[8:10]}:{d[10:12]}:{d[12:14]}Z",
                    "org": ARGO_DAC.get(inst, inst), "dac": dac, "src": "argo"})
    return out


def dart_stations(xml_text):
    root = ET.fromstring(xml_text)
    out = []
    for st in root.iter("station"):
        a = st.attrib
        if a.get("type") != "dart":
            continue
        try:
            lat, lon = float(a["lat"]), float(a["lon"])
        except (KeyError, ValueError):
            SKIPPED["dart_unparsable_position"] += 1
            continue
        out.append({"k": "pressure", "id": a.get("id"), "n": (a.get("name") or "").strip() or None, "lat": lat, "lon": lon,
                    "org": a.get("owner"), "feed": 1 if a.get("dart") == "y" else 0, "src": "ndbc-dart"})
    return out


def latest_obs_ids(text):
    return {ln.split()[0] for ln in text.splitlines() if ln and not ln.startswith("#") and ln.split()}


def latest_obs_positions(text):
    """{station id: (lat, lon)} from NDBC latest_obs.txt (whitespace columns: STN LAT LON ...)."""
    out = {}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        try:
            out[p[0]] = (float(p[1]), float(p[2]))
        except (IndexError, ValueError):
            SKIPPED["position_table_bad_line"] += 1
            continue
    return out


COLOCATED_KM = 2.0


def colocated_buoy(row, buoys, km=COLOCATED_KM):
    """The NDBC station within `km` of a sensor site (the same physical site), or None."""
    import math
    best = None
    for sid, (la, lo) in buoys.items():
        dx = math.radians(lo - row["lon"]) * math.cos(math.radians((la + row["lat"]) / 2))
        d = math.hypot(dx, math.radians(la - row["lat"])) * 6371.0
        if d <= km and (best is None or d < best[1]):
            best = (sid, d)
    return best[0] if best else None


def ooi_sites(csv_text, now):
    """Group OOI ERDDAP datasets by site (reference designator's first 8
    characters). Position = the median of the site's datasets' stated
    latitude/longitude. Cabled = OOI's own dataset titles say "Cabled".
    Uncabled sites are kept only when a sea-floor or sub-surface package is
    named and data arrived within MOORING_DAYS."""
    rd = csv.DictReader(io.StringIO(csv_text))
    sites = {}
    for r in rd:
        did = (r.get("datasetID") or "")
        m = re.match(r"^ooi-([a-z0-9]{8})-", did, re.I)
        if not m:
            continue
        try:
            lat, lon = float(r.get("minLatitude") or "nan"), float(r.get("minLongitude") or "nan")
        except ValueError:
            SKIPPED["ooi_unparsable_position"] += 1
            continue
        if lat != lat or lon != lon:
            continue
        s = sites.setdefault(m.group(1).upper(), {"lat": [], "lon": [], "titles": [], "max": ""})
        s["lat"].append(lat)
        s["lon"].append(lon)
        s["titles"].append(r.get("title") or "")
        s["max"] = max(s["max"], r.get("maxTime") or "")
    cutoff = (now - timedelta(days=MOORING_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for code, s in sorted(sites.items()):
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        titles = " | ".join(s["titles"])
        cabled = "cabled" in titles.lower()
        deep = bool(re.search(r"seafloor|benthic|multi-function node|mooring riser|subsurface|deep profiler|jbox", titles, re.I))
        name = _site_name(s["titles"])
        if cabled:
            kind = "observatory"
        elif deep and s["max"] >= cutoff:
            kind = "mooring"
        else:
            continue
        out.append({"k": kind, "id": code, "n": name, "lat": round(med(s["lat"]), 4), "lon": round(med(s["lon"]), 4),
                    "t": s["max"] or None, "org": "NSF Ocean Observatories Initiative", "src": "ooi",
                    "url": f"https://ooinet.oceanobservatories.org/data_access/?search={code}"})
    return out


def _site_name(titles):
    """OOI dataset titles read "<Array>: <Site>: <Node>: <Instrument>": the most
    common "<Site> (<Array>)" names the site."""
    counts = {}
    for t in titles:
        parts = [x.strip() for x in t.split(": ")]
        head = f"{parts[1]} ({parts[0]})" if len(parts) > 2 else parts[0]
        if head:
            counts[head] = counts.get(head, 0) + 1
    return max(counts, key=lambda k: (counts[k], k)) if counts else None


def gliders(cache_dir, now):
    since = (now - timedelta(days=GLIDER_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    q = GLIDER_ERDDAP + "/tabledap/allDatasets.csv?" + urllib.parse.quote(f"datasetID,institution,maxTime&maxTime>={since}", safe="=&,>")
    text = _get(q, cache_dir, "gliders_all.csv")
    rd = list(csv.reader(io.StringIO(text)))
    out = []
    for r in rd[2:]:
        if len(r) < 3 or r[0] == "allDatasets":
            continue
        did, inst = r[0], r[1]
        url = (GLIDER_ERDDAP + f"/tabledap/{did}.csv?" +
               urllib.parse.quote('time,latitude,longitude&orderByMax("time")', safe="=&,()\""))
        try:
            rows = list(csv.reader(io.StringIO(_get(url, cache_dir, f"glider_{did}.csv"))))
            t, la, lo = rows[2][0], float(rows[2][1]), float(rows[2][2])
        except Exception as e:  # noqa: BLE001  a dataset without a position: not drawn
            print(f"glider {did}: {e}", file=sys.stderr)
            continue
        out.append({"k": "glider", "id": did, "lat": round(la, 4), "lon": round(lo, 4), "t": t, "org": inst, "src": "ioos-gliders",
                    "url": f"{GLIDER_ERDDAP}/tabledap/{did}.html"})
    return out


def static_rows():
    out = []
    for code, name, lat, lon, typ in IMS_HA:
        out.append({"k": "hydrophone", "id": code, "n": name, "lat": lat, "lon": lon, "sub": typ, "org": "CTBTO IMS",
                    "src": "ctbto-ims", "approx": "nominal station location (0.1 degree), not the hydrophones' positions"})
    out.append({"k": "observatory", "id": "MARS", "n": MARS[0], "lat": round(MARS[1], 5), "lon": round(MARS[2], 5),
                "depth_m": MARS[3], "cable": MARS[4], "org": "MBARI", "src": "mbari", "url": "https://www.mbari.org/mars"})
    for name, lat, lon, years, navy, wiki in SOSUS:
        out.append({"k": "sosus", "id": name, "n": name, "lat": lat, "lon": lon, "years": years, "org": "US Navy (historical)",
                    "src": "us-navy-cus", "url": navy, "loc_src": wiki,
                    "approx": "the shore facility's published location (approximate); no offshore array position was ever officially published"})
    return out


def build(cache_dir=None, now=None):
    now = now or datetime.now(timezone.utc)
    argo_raw = gzip.decompress(_get(ARGO_INDEX, cache_dir, "argo_prof.txt.gz", binary=True)).decode("utf-8", "replace")
    m = re.search(r"Date of update\s*:\s*(\d{14})", argo_raw)
    argo_as_of = m.group(1) if m else None
    feats = argo_last_positions(argo_raw, now)
    dart = dart_stations(_get(NDBC_ACTIVE, cache_dir, "activestations.xml"))
    buoy_ids = latest_obs_ids(_get(NDBC_LATEST, cache_dir, "latest_obs.txt"))
    dup = sorted(d["id"] for d in dart if d["id"] in buoy_ids)
    feats += [d for d in dart if d["id"] not in buoy_ids]
    q = OOI_ERDDAP + "?" + urllib.parse.quote("datasetID,institution,title,minLatitude,minLongitude,maxTime", safe=",")
    ooi = ooi_sites(_get(q, cache_dir, "ooi_all.csv"), now)
    buoys = latest_obs_positions(_get(NDBC_LATEST, cache_dir, "latest_obs.txt"))
    for o in ooi:
        co = colocated_buoy(o, buoys)
        if co:
            o["ndbc"] = co  # the same site as an NDBC buoy the "buoys" layer already draws: a tie, not a duplicate
    feats += ooi
    feats += gliders(cache_dir, now)
    feats += static_rows()
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} features over the declared cap {MAX_FEATURES}")
    counts = {k: sum(1 for f in feats if f["k"] == k) for k in KINDS}
    return {
        "_doc": ("Underwater and sea-floor sensors from lawfully published sources (RAW overlay). Rows: k kind (" + ", ".join(KINDS) +
                 "), id, n name, lat, lon, t last report / last surfacing (UTC, where the source states one), org operator, "
                 "src key into `sources`, url source page, approx why a position is approximate. Built by " + BUILDER +
                 "; inventory and exclusions in research/ocean_sensors.md."),
        "built_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": {"argo_index": argo_as_of, "argo_window_days": ARGO_DAYS, "glider_window_days": GLIDER_DAYS,
                  "mooring_window_days": MOORING_DAYS, "ims_map": "2026-05", "sosus": "historical (closed stations)"},
        "dart_in_buoys_feed": dup,
        "counts": counts,
        "sources": SOURCES,
        "count": len(feats),
        "rows": feats,
    }


def manifest_inputs(doc):
    by = {}
    for r in doc["rows"]:
        by[r["src"]] = by.get(r["src"], 0) + 1
    return {"sources": [{"id": k, "name": v["name"], "as_of": doc["built_at"][:10], "licence": v["licence"],
                         "commercial_use": v["commercial_ok"] is True, "share_alike": False, "feature_count": by.get(k, 0)}
                        for k, v in SOURCES.items()],
            "licence": "per source (see sources)", "attribution": "; ".join(v["credit"] for v in SOURCES.values()),
            "feature_count": doc["count"], "coverage": {"floats": doc["counts"]["float"], "fixed": doc["count"] - doc["counts"]["float"] - doc["counts"]["glider"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    doc = build(args.cache)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              reject_dir=args.cache or None, override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    print(json.dumps({"written": OUT, "bytes": os.path.getsize(OUT), "counts": doc["counts"], "dart_in_buoys_feed": doc["dart_in_buoys_feed"], "skipped": dict(SKIPPED)}))


if __name__ == "__main__":
    main()
