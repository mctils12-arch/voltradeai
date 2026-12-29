#!/usr/bin/env python3
"""
US critical-mineral deposits and mines: point-layer builder (RAW reference
geography, no predictive claim). Owner work order 2026-12-16, item 14:
"CRITICAL-MINERAL MINES — USGS mineral resources data (copper, lithium, rare
earths, etc.; public)."

OUTPUT: client/public/minerals/critical_minerals.json (GeoJSON, compact keys
documented in its `_doc`, plus `meta`).

SOURCE: USGS data release "Critical mineral deposits of the United States"
(Hammarstrom, Woodruff, Dicken and Zach; ver. 3.0, September 2026;
doi:10.5066/P9K1HBNT; ScienceBase item 6464de5bd34ec179a83d9e6c), workbook
table "2026_CM_deposits". Licence: CC0 1.0 (public domain dedication, stated
on the release page). The release compiles USMIN, MRDS, ARDF, Long and others
(1998) and S&P Global Market Intelligence site data; it is the USMIN-family
product and supersedes using MRDS (2011 vintage) directly.

Every card value is a column of that table, shown as published:
  name, state, mineral system, deposit type, the critical minerals the release
  lists for the deposit (2025 US critical minerals list), its production /
  resources CATEGORY and rank (the release's own five categories), and the
  production, resource and comment text verbatim (the texts carry their own
  years, e.g. "Production (1893-1944)", "Reserves (1995)"). The table has NO
  operator and NO current operating-status column: "recent producer" means
  the release reports critical-mineral production since 2015, not that the
  mine runs today. The card says both.

COMMODITY CLASS (symbol): the first matching class in CLASS_PRIORITY over the
release's own CritMin list (presence-priority, the same rule the chemicals
layer uses for feedstock). The card lists every critical mineral.
COLOUR: the release's production/resources category (DepCat).
"""
import argparse
import io
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_REL = "client/public/minerals/critical_minerals.json"
OUT = os.path.join(ROOT, OUT_REL)
DATASET_ID = "critical_minerals"
USER_AGENT = "voltradeai-reference-geography/1.0 (critical minerals layer build)"
ITEM = "https://www.sciencebase.gov/catalog/item/6464de5bd34ec179a83d9e6c?format=json"
RELEASE_PAGE = "https://doi.org/10.5066/P9K1HBNT"
TABLE_FILE = "critical_mineral_deposits_all_tables_v3.xlsx.xlsx"
SHEET = "2026_CM_deposits"
MAX_FEATURES = 3000          # mirrored by MINERAL_MAX_FEATURES in client/src/lib/criticalMinerals.ts
HEADER = ["Deposit_na", "Lat_WGS84", "Long_WGS84", "State", "MinSystem", "DepType", "CritMin", "DepCat", "Rank",
          "Prduction1", "Prduction2", "Prduction3", "Resources1", "Resources2", "Resources3", "Resources4",
          "Comments1", "Comments2", "Comments3", "References", "Links"]

# the release's five categories (its Explanation sheet), in rank order high -> low
CATEGORIES = {
    "CM-recent producer+resources": "recent",
    "CM-past producer+resources": "past_res",
    "CM resources": "resources",
    "Past producer+CM resources": "past_noncm",
    "CM-past producer": "past",
}
CLASSES = ("ree", "battery", "pgm", "uranium", "alloy", "industrial", "base", "other")
CLASS_PRIORITY = [
    ("ree", {"ree", "yttrium", "scandium"}),
    ("battery", {"lithium", "cobalt", "nickel", "graphite", "manganese"}),
    ("pgm", {"platinum", "palladium", "rhodium", "iridium", "ruthenium", "pge"}),
    ("uranium", {"uranium"}),
    ("alloy", {"tungsten", "tin", "chromium", "vanadium", "titanium", "niobium", "tantalum", "beryllium", "zirconium",
               "hafnium", "antimony", "bismuth", "germanium", "gallium", "indium", "tellurium", "rhenium", "molybdenum"}),
    ("industrial", {"fluorspar", "fluorite", "barite", "phosphate", "potash", "boron", "magnesium", "aluminum", "arsenic",
                    "high purity quartz"}),
    ("base", {"copper", "lead", "zinc", "silver"}),
]


def _get(url, cache=None, name=None, tries=3):
    if cache and name and os.path.exists(os.path.join(cache, name)):
        with open(os.path.join(cache, name), "rb") as f:
            return f.read()
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            if cache and name:
                os.makedirs(cache, exist_ok=True)
                with open(os.path.join(cache, name), "wb") as f:
                    f.write(body)
            return body
        except Exception as e:  # network retry; the last error is raised below
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def split_minerals(s):
    """'copper, lead, silver' -> ['copper', 'lead', 'silver']; also splits the release's few space-joined pairs
    ('tantalum tin', 'palladium rhenium') so each named mineral is classed."""
    out = []
    for part in (s or "").split(","):
        p = part.strip()
        if not p:
            continue
        if p.lower() in ("tantalum tin", "palladium rhenium"):
            out.extend(p.split())
        else:
            out.append(p)
    return out


def commodity_class(minerals):
    low = {m.lower() for m in minerals}
    for cls, names in CLASS_PRIORITY:
        if low & names:
            return cls
    return "other"


def latest_year(*texts, now_year=None):
    """Latest past-or-present 4-digit year cited anywhere in the record's own text, or None."""
    years = [int(y) for t in texts if t for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", str(t))]
    years = [y for y in years if y <= (now_year or datetime.now(timezone.utc).year)]   # mine-life end dates are projections, not data years
    return max(years) if years else None


def join_text(*parts):
    """The release splits long cells across numbered columns; rejoin them as written."""
    return "".join(str(p) for p in parts if p not in (None, "")).strip() or None


def build_feature(r):
    rec = dict(zip(HEADER, r))
    lat, lon = rec["Lat_WGS84"], rec["Long_WGS84"]
    if lat is None or lon is None:
        return None
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    mins = split_minerals(rec["CritMin"])
    prod = join_text(rec["Prduction1"], rec["Prduction2"], rec["Prduction3"])
    res = join_text(rec["Resources1"], rec["Resources2"], rec["Resources3"], rec["Resources4"])
    com = join_text(rec["Comments1"], rec["Comments2"], rec["Comments3"])
    if prod and prod.rstrip(".").strip().lower() == "none":
        prod = None
    cat = str(rec["DepCat"] or "").strip()
    props = {
        "n": str(rec["Deposit_na"]).strip(), "st": rec["State"], "ms": rec["MinSystem"], "dt": rec["DepType"],
        "cm": mins, "cls": commodity_class(mins), "cat": CATEGORIES.get(cat, "unknown"), "catx": cat or None,
        "rk": rec["Rank"], "pr": prod, "rs": res, "co": com, "ref": rec["References"], "url": rec["Links"],
        "yr": latest_year(prod, res, com),
    }
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
            "properties": {k: v for k, v in props.items() if v not in (None, "", [])}}


def parse_table(rows):
    if [str(c) for c in rows[0][:len(HEADER)]] != HEADER:
        raise SystemExit(f"{SHEET} header changed: {rows[0]}")
    feats, dropped = [], []
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        f = build_feature(r)
        if f is None:
            dropped.append(str(r[0]))
        else:
            feats.append(f)
    return feats, dropped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)

    item = json.loads(_get(ITEM, args.cache, "item.json"))
    f = next((x for x in item.get("files", []) if x.get("name") == TABLE_FILE), None)
    if not f:
        raise SystemExit(f"{TABLE_FILE} not in the ScienceBase item; files: {[x.get('name') for x in item.get('files', [])]}")
    title = item.get("title") or ""
    revised = next((d.get("dateString") for d in item.get("dates", []) if d.get("type") == "lastRevision"), None)
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(_get(f["url"], args.cache, "tables.xlsx")), read_only=True)
    feats, dropped = parse_table(list(wb[SHEET].iter_rows(values_only=True)))
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} features exceed MAX_FEATURES {MAX_FEATURES}")
    m = re.search(r"ver\. ([\d.]+), ([A-Za-z]+ \d{4})", title)
    doc = {
        "type": "FeatureCollection",
        "_doc": ("US critical-mineral deposits (scripts/critical_minerals_build.py). Keys: n deposit name, st state, ms mineral "
                 "system, dt deposit type, cm critical minerals as the release lists them, cls commodity class (presence-priority "
                 "over cm), cat production/resources category (recent|past_res|resources|past_noncm|past), catx the release's "
                 "category text, rk its rank, pr production text, rs resources/reserves text, co comments, ref references, url "
                 "link, yr latest year cited in the record's own text."),
        "meta": {
            "release": title, "release_version": m.group(1) if m else None, "version_date": m.group(2) if m else None,
            "last_revision": revised, "doi": RELEASE_PAGE, "licence": "CC0 1.0",
            "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "counts": {"deposits": len(feats), "dropped_no_location": len(dropped),
                       "by_category": dict(Counter(x["properties"]["cat"] for x in feats)),
                       "by_class": dict(Counter(x["properties"]["cls"] for x in feats))},
        },
        "features": feats,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"), ensure_ascii=False)
    man = publish_build(doc, tmp, args)
    print(json.dumps({"version": man["version"], "guard": man["guard"]["verdict"], **doc["meta"]}, indent=1))
    return 0


def manifest_inputs(doc):
    meta = doc.get("meta") or {}
    rev = meta.get("last_revision")
    cats = (meta.get("counts") or {}).get("by_category") or {}
    return {"sources": [{"id": "usgs_cm", "name": "USGS Critical mineral deposits of the United States", "url": RELEASE_PAGE,
                         "as_of": rev, "licence": "CC0 1.0", "commercial_use": True, "share_alike": False,
                         "feature_count": len(doc.get("features") or []), "max_age_h": 24 * 365 * 2,
                         "max_age_note": "a USGS data release revised every one to two years; stale once two years pass without a check"}],
            "licence": "CC0 1.0 (USGS data release)", "attribution": "U.S. Geological Survey",
            "feature_count": len(doc.get("features") or []),
            "coverage": {f"by_category.{k}": v for k, v in cats.items()}}


def publish_build(doc, tmp, args):
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/critical_minerals_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); candidate kept in "
                         f"{m['rejected_candidate_dir']}. A real upstream shrink: re-run with --allow-shrink \"<reason>\".")
    return m


if __name__ == "__main__":
    sys.exit(main())
