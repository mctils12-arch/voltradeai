#!/usr/bin/env python3
"""
Cell sites: the antenna locations written into phone companies' US cellular
licences. RAW overlay (positions, heights and licence holders as filed with the
FCC; no predictive claim).

SOURCE: the FCC licence locations as Homeland Security's HIFLD programme
compiled them ("Cellular Towers"), read from the public feature service that
still carries the last HIFLD edition (its data was last edited 2025-08-25; the
HIFLD Open site itself has closed). A US government work, public domain. 24,148
rows on 2026-12-27.

WHAT IT IS NOT: a list of every cell site. A licence in this band (850 MHz
cellular) lists the sites that set the edge of the licensed area, so rural and
suburban sites are common and most city rooftops are absent. The card and the
legend say so. The communication towers layer (FCC tower registrations) leaves
out structures that need no registration; 9,694 rows here have no registration
number, 463 are on a building.

ONE ROW PER PLACE: licences filed at the same 0.1 arc-second position become one
site that names every licence holder. The street address field is NOT read: many
are a landowner's home or farm. A structure height of 0 means "not stated"; one
above 700 m is dropped as a filing error (the tallest US mast is 629 m).

    python3 scripts/cell_sites_build.py [--rows saved_rows.json] [--allow-shrink REASON]
"""
import argparse
import collections
import json
import os
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_REL = "client/public/cellsites/cell_sites.json"
OUT = os.path.join(ROOT, OUT_REL)
DATASET_ID = "cell_sites"
BUILDER = "scripts/cell_sites_build.py"
MAX_FEATURES = 40000
SERVICE = ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
           "Cellular_Towers_in_the_United_States/FeatureServer/0")
FIELDS = "Licensee,Callsign,LocNum,LocCity,LocState,TowReg,AllStruc,StrucType,LicStatus,latdec,londec,UniqSysID"
PAGE = 2000
MAX_HEIGHT_M = 700

# FCC structure codes -> the communication-towers layer's symbol classes
STRUCTURE = {"GTOWER": "guyed", "TOWER": "tower", "LTOWER": "tower", "NTOWER": "tower",
             "MTOWER": "mono", "MAST": "mono", "POLE": "mono", "UPOLE": "mono", "PIPE": "mono",
             "B": "building", "BANT": "building", "BPOLE": "building", "BMAST": "building", "BPIPE": "building", "BTWR": "building",
             "TANK": "tank", "SILO": "tank", "STACK": "tank",
             "NNTANN": "array", "NNLTANN": "array", "NNGTANN": "array"}


def fetch_rows(cache=None):
    """Every row, page by page; a page already in `cache` is not asked for again, so an interrupted run carries on."""
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"where": "1=1", "outFields": FIELDS, "returnGeometry": "false", "orderByFields": "OBJECTID",
                                    "resultOffset": offset, "resultRecordCount": PAGE, "f": "json"})
        held = os.path.join(cache, f"cell_sites_{offset}.json") if cache else None
        if held and os.path.exists(held):
            with open(held) as f:
                page = json.load(f)
        else:
            req = urllib.request.Request(f"{SERVICE}/query?{q}", headers={"User-Agent": "voltradeai-datacore/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                page = json.load(r)
            if "features" not in page:
                raise SystemExit(f"the service did not answer with rows at offset {offset}: {str(page)[:200]}")
            if held:
                os.makedirs(cache, exist_ok=True)
                with open(held + ".part", "w") as f:
                    json.dump(page, f)
                os.replace(held + ".part", held)
        rows += [f["attributes"] for f in page["features"]]
        if len(page["features"]) < PAGE:
            return rows
        offset += PAGE


def source_edited():
    req = urllib.request.Request(f"{SERVICE}?f=json", headers={"User-Agent": "voltradeai-datacore/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        ms = json.load(r).get("editingInfo", {}).get("dataLastEditDate")
    import datetime
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).strftime("%Y-%m-%d") if ms else None


def titled(s):
    """'SALT LAKE CITY' -> 'Salt Lake City'; a mixed-case name is kept as filed."""
    s = " ".join((s or "").split())
    return s.title() if s.isupper() else s


def build_doc(rows, as_of, built_at):
    holders, index, sites, dropped = [], {}, {}, collections.Counter()
    for a in rows:
        if a.get("LicStatus") != "A":
            dropped["not active"] += 1
            continue
        lat, lon = a.get("latdec"), a.get("londec")
        if not lat or not lon or abs(lat) > 90 or abs(lon) > 180:
            dropped["no position"] += 1
            continue
        # one company, two spellings of its case: one name
        name = " ".join((a.get("Licensee") or "").split())
        key = name.upper()
        if key not in index:
            index[key] = len(holders)
            holders.append(name)
        h = a.get("AllStruc") or 0
        cls = STRUCTURE.get((a.get("StrucType") or "").strip(), "other")
        pos = (round(lat, 5), round(lon, 5))
        s = sites.setdefault(pos, {"c": "other", "h": 0, "asr": 0, "p": "", "l": []})
        if s["c"] == "other":
            s["c"] = cls
        if 0 < h <= MAX_HEIGHT_M:
            s["h"] = max(s["h"], round(h, 1))
        s["asr"] = s["asr"] or int(a.get("TowReg") or 0)
        s["p"] = s["p"] or ", ".join(x for x in (titled(a.get("LocCity")), (a.get("LocState") or "").strip()) if x)
        lic = [index[key], a.get("Callsign") or "", int(a.get("UniqSysID") or 0)]
        if lic not in s["l"]:
            s["l"].append(lic)
    out = [[p[0], p[1], s["c"], s["h"], s["asr"], s["p"], s["l"]] for p, s in sorted(sites.items())]
    if len(out) > MAX_FEATURES:
        raise SystemExit(f"{len(out)} sites is over the layer's declared cap of {MAX_FEATURES}")
    return {
        "built_at": built_at, "as_of": as_of, "licence": "US government work (public domain)",
        "attribution": "FCC cellular licences, compiled by HIFLD (public domain)",
        "columns": ["lat", "lon", "class", "height_m", "registration", "place", "licences[holder, call sign, FCC licence id]"],
        "filings": len(rows), "count": len(out), "dropped": dict(dropped),
        "on_buildings": sum(r[2] == "building" for r in out), "unregistered": sum(not r[4] for r in out),
        "holders": holders, "rows": out,
    }


def manifest_inputs(doc):
    return {"sources": [{"id": "hifld", "name": "FCC cellular licence locations, HIFLD Cellular Towers (last edition)", "as_of": doc["as_of"],
                         "licence": "US government work (public domain)", "commercial_use": True, "share_alike": False,
                         "feature_count": doc["filings"]}],
            "licence": doc["licence"], "attribution": doc["attribution"], "feature_count": doc["count"],
            "coverage": {"filings": doc["filings"], "on_buildings": doc["on_buildings"], "unregistered": doc["unregistered"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", help="rows saved from the service (a list of attribute objects), instead of reading it")
    ap.add_argument("--as-of", help="with --rows: the service's data edit date")
    ap.add_argument("--cache", help="folder for the pages read so far, so an interrupted run carries on")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    rows = json.load(open(args.rows)) if args.rows else fetch_rows(args.cache)
    doc = build_doc(rows, args.as_of if args.rows else source_edited(), dm.utc_now_iso())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=doc["built_at"], builder_script=BUILDER,
                              reject_dir=None, override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    print(json.dumps({k: doc[k] for k in ("count", "filings", "on_buildings", "unregistered", "dropped", "as_of")} | {"bytes": os.path.getsize(OUT)}))


if __name__ == "__main__":
    main()
