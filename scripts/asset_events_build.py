#!/usr/bin/env python3
"""
Dated, sourced EVENTS on oil and gas assets: tileset builder (tileset contract v1.1).
Map Master Prompt Part 5 (Agent C). Every event here is a RAW record: what a regulator
published or what changed between two of our own builds, with its date and source. Nothing
is interpreted ("likely outage" and the like would be a SIGNAL under the ROOT VALIDATION
LADDER and is not produced here). The event shape follows server/disruptionEvents.ts's RAW
convention (a dated record, its source, what was observed), as map features.

OUTPUT: <out>/spec.json + one .geojsonl per sublayer (never the repo). scripts/tileset_bake.py
validates and bakes them; `--publish <baked>.pmtiles` then writes the served pair
client/public/tiles/asset_events.pmtiles + asset_events.meta.json (about 6 MB, the way the towers
and dams tilesets are served, so no bucket keys are needed).

THE SOURCE'S OWN DATE is the date PHMSA wrote the text file inside the zip, not the day we
downloaded it: the DOT portal's copy can lag PHMSA's site by months, and the page says so.

LONGITUDE SIGN: a few reports are filed with a positive longitude that puts a US pipeline in Asia
(three in the file of 2026-02-27, all off Louisiana and Alabama). The minus sign is restored, the
feature says so (`lonfix`) and its confidence is "derived". Guam and the Northern Marianas, which
really are at positive longitudes, are left alone.

SUBLAYERS
  pipeline_incidents  US PHMSA pipeline accident / incident reports since 2010, hazardous
                      liquid (form 7000-1) and gas transmission & gathering (7000-2), as the
                      operators filed them: date and time, place, operator, commodity, cause,
                      what was released, deaths and injuries, reported property damage.
                      Source: data.transportation.gov dataset 27nc-rsge (the same files as
                      phmsa.dot.gov, whose CDN refuses scripted downloads). US government
                      work: public domain ("Rights: public" on the DOT data portal).
                      Personal names on the forms (preparer, contact, authorizer) are NEVER read.
  status_changes      (with --previous) every asset whose decoded status differs between the
                      previous build's .geojsonl and this one, keyed by the contract's stable id:
                      a change detected between two dataset versions, dated by the two builds.
                      confidence "derived" (the documented rule is this comparison).

LOD: incidents with a death or an in-patient injury from z0, every incident from z4;
status changes from z0. maxzoom 10.
NOT here: BSEE offshore incident and shut-in records (BSEE publishes incident investigations
as PDFs and hurricane shut-ins as press statistics, not as located records; filed).
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from datetime import date, datetime, timezone

USER_AGENT = "voltradeai-reference-geography/1.0 (asset events build)"
DOT_FILES = "https://data.transportation.gov/api/views/27nc-rsge/files/{asset}?download=true&filename={name}"
PHMSA_FILES = {
    "hl": {"asset": "1d547e17-2be1-4a32-9958-a1d5a946ade9", "name": "accident_hazardous_liquid_jan2010_present.zip",
           "words": "Hazardous liquid accident (PHMSA form 7000-1)", "unit": "bbl", "release": "UNINTENTIONAL_RELEASE_BBLS"},
    "gt": {"asset": "2b05c2d8-d14a-4c56-ac1c-7d23a4bc31c8", "name": "incident_gas_transmission_gathering_jan2010_present.zip",
           "words": "Gas transmission or gathering incident (PHMSA form 7000-2)", "unit": "mcf", "release": "UNINTENTIONAL_RELEASE"},
}
PHMSA_PAGE = "https://www.phmsa.dot.gov/data-and-statistics/pipeline/distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data"
MAXZOOM = 10
MAX_FEATURES = 100000     # mirrored by ASSET_EVENT_MAX_FEATURES in client/src/lib/assetEvents.ts
# Columns read from the PHMSA files. Nothing else is read (the forms carry personal names).
PHMSA_COLUMNS = ("REPORT_NUMBER", "NAME", "LOCAL_DATETIME", "LOCATION_LATITUDE", "LOCATION_LONGITUDE",
                 "COMMODITY_RELEASED_TYPE", "FATAL", "INJURE", "SYSTEM_PART_INVOLVED", "ON_OFF_SHORE",
                 "ONSHORE_STATE_ABBREVIATION", "ONSHORE_COUNTY_NAME", "OFFSHORE_STATE_ABBREVIATION", "OFF_INSTATE_AREA",
                 "PIPE_FAC_NAME", "CAUSE", "CAUSE_DETAILS", "EST_COST_PROP_DAMAGE", "ADDITIONAL_NRC_REPORT_NUMBERS",
                 "UNINTENTIONAL_RELEASE_BBLS", "UNINTENTIONAL_RELEASE")

SOURCES = {
    "phmsa": {"name": "US PHMSA pipeline accident and incident reports (via the DOT data portal, dataset 27nc-rsge)",
              "url": "https://data.transportation.gov/d/27nc-rsge", "licence": "US government work, public domain",
              "licence_url": "https://data.transportation.gov/d/27nc-rsge",
              "licence_clause": "Rights: public (DOT data portal metadata); a U.S. government work is not subject to copyright.",
              "commercial_use": True, "share_alike": False},
    "own_builds": {"name": "Our own builds of the assets layers (status compared between two versions)",
                   "url": "https://github.com/mctils12-arch/voltradeai", "licence": "derived from the assets layers' sources",
                   "licence_url": "https://github.com/mctils12-arch/voltradeai",
                   "licence_clause": "Each change is between two builds whose sources' licences allow commercial use.",
                   "commercial_use": True, "share_alike": False},
}

INCIDENT_FIELDS = {
    "system": {"type": "string", "enum": ["hl", "gt"], "required": True, "note": "hl hazardous liquid, gt gas transmission & gathering"},
    "when": {"type": "string", "required": True, "note": "local date and time as the operator reported it (YYYY-MM-DD HH:MM)"},
    "year": {"type": "integer", "required": True},
    "op": {"type": "string", "note": "operator"}, "commodity": {"type": "string"}, "cause": {"type": "string"},
    "cause_detail": {"type": "string"}, "part": {"type": "string", "note": "system part involved"},
    "shore": {"type": "string", "note": "ONSHORE / OFFSHORE"}, "place": {"type": "string", "note": "state, county or offshore area"},
    "fac": {"type": "string", "note": "pipeline or facility name"},
    "release": {"type": "number", "note": "unintentional release as reported"}, "unit": {"type": "string", "enum": ["bbl", "mcf"]},
    "fatal": {"type": "integer"}, "injure": {"type": "integer"},
    "prop_usd": {"type": "number", "unit": "USD", "note": "estimated property damage as reported (nominal)"},
    "nrc": {"type": "string", "note": "NRC report number(s)"}, "sid": {"type": "string", "note": "PHMSA report number"},
    "lonfix": {"type": "boolean", "note": "the report's longitude lacked its minus sign; restored by us"},
    "serious": {"type": "boolean", "note": "a death or an in-patient injury reported (PHMSA's 'serious' criterion)"},
}
CHANGE_FIELDS = {
    "layer": {"type": "string", "required": True, "note": "which assets layer: pipelines / wells / platforms"},
    "change": {"type": "string", "enum": ["status_changed", "added", "removed"], "required": True},
    "from_status": {"type": "string"}, "to_status": {"type": "string"},
    "prev_build": {"type": "string", "required": True}, "this_build": {"type": "string", "required": True},
    "asset_id": {"type": "string", "required": True, "note": "the asset's stable contract id"},
    "n": {"type": "string", "note": "asset name"}, "asset_source": {"type": "string", "note": "the asset's own source id"},
}


def stable_id(source, sid):
    return int(hashlib.sha1(f"{source}:{sid}".encode()).hexdigest()[:13], 16)


def http(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def clean(v):
    s = " ".join(str(v or "").split())
    return s or None


def to_int(v):
    try:
        x = int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None
    return x if x >= 0 else None


def to_num(v):
    try:
        x = float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None


def phmsa_when(v):
    try:
        return datetime.strptime((v or "").strip(), "%m/%d/%Y %H:%M").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return None


def file_date(zip_bytes):
    """The date PHMSA wrote the data file inside the zip (YYYY-MM-DD)."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    return date(*next(i for i in z.infolist() if i.filename.lower().endswith(".txt")).date_time[:3]).isoformat()


def sign_missing(lon):
    """True for a longitude no US pipeline can have but its negative could (Guam and the Marianas are real)."""
    return 64 <= lon <= 180 and not 144 <= lon <= 147


def phmsa_rows(zip_bytes):
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
    for row in csv.DictReader(io.StringIO(z.read(name).decode("latin1")), delimiter="\t"):
        yield {k: row.get(k) for k in PHMSA_COLUMNS}    # only the listed columns survive this line


def incident_features(system, rows):
    cfg = PHMSA_FILES[system]
    out, meta = [], {"rows": 0, "no_position": 0, "no_date": 0}
    for r in rows:
        meta["rows"] += 1
        try:
            lat, lon = float(r["LOCATION_LATITUDE"]), float(r["LOCATION_LONGITUDE"])
        except (TypeError, ValueError):
            meta["no_position"] += 1
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            meta["no_position"] += 1
            continue
        lonfix = sign_missing(lon)
        if lonfix:
            lon = -lon
            meta["longitude_sign_restored"] = meta.get("longitude_sign_restored", 0) + 1
        when = phmsa_when(r["LOCAL_DATETIME"])
        if not when:
            meta["no_date"] += 1
            continue
        fatal, injure = to_int(r["FATAL"]), to_int(r["INJURE"])
        shore = clean(r["ON_OFF_SHORE"])
        place = (", ".join(x for x in (clean(r["ONSHORE_COUNTY_NAME"]), clean(r["ONSHORE_STATE_ABBREVIATION"])) if x)
                 if shore == "ONSHORE" else
                 ", ".join(x for x in (clean(r["OFF_INSTATE_AREA"]), clean(r["OFFSHORE_STATE_ABBREVIATION"])) if x)) or None
        release = to_num(r[cfg["release"]])
        props = {
            "source": "phmsa", "confidence": "derived" if lonfix else "source", "zg": 0 if (fatal or injure) else 4,
            "system": system, "when": when, "year": int(when[:4]), "op": clean(r["NAME"]),
            "commodity": clean(r["COMMODITY_RELEASED_TYPE"]), "cause": clean(r["CAUSE"]), "cause_detail": clean(r["CAUSE_DETAILS"]),
            "part": clean(r["SYSTEM_PART_INVOLVED"]), "shore": shore, "place": place, "fac": clean(r["PIPE_FAC_NAME"]),
            "release": release, "unit": cfg["unit"] if release else None, "fatal": fatal, "injure": injure,
            "prop_usd": to_num(r["EST_COST_PROP_DAMAGE"]), "nrc": clean(r["ADDITIONAL_NRC_REPORT_NUMBERS"]),
            "sid": clean(r["REPORT_NUMBER"]), "serious": bool(fatal or injure),
            "lonfix": True if lonfix else None,
        }
        props = {k: v for k, v in props.items() if v is not None and v != ""}
        out.append({"type": "Feature", "id": stable_id(f"phmsa-{system}", props.get("sid") or f"{when}|{lat}|{lon}"),
                    "properties": props, "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]}})
    return out, meta


def _point(geom):
    """A representative point: a Point as is, a line's middle vertex."""
    if geom["type"] == "Point":
        return geom["coordinates"]
    coords = geom["coordinates"] if geom["type"] == "LineString" else geom["coordinates"][0]
    return coords[len(coords) // 2]


def read_layer(path):
    out = {}
    with open(path) as f:
        for line in f:
            feat = json.loads(line)
            out[feat["id"]] = feat
    return out


def status_changes(layer, prev_path, new_path, prev_build, this_build):
    """Change events between two builds of one assets layer, keyed by the contract's stable id. Additions and
    removals are reported too (a removal is a record leaving the source, not a claim about the asset)."""
    prev, new = read_layer(prev_path), read_layer(new_path)
    out = []
    for fid in sorted(set(prev) | set(new)):
        a, b = prev.get(fid), new.get(fid)
        sa = a and a["properties"].get("status")
        sb = b and b["properties"].get("status")
        if a and b and sa == sb:
            continue
        change = "status_changed" if a and b else "added" if b else "removed"
        ref = b or a
        props = {"source": "own_builds", "confidence": "derived", "zg": 0, "layer": layer, "change": change,
                 "prev_build": prev_build, "this_build": this_build, "asset_id": str(fid)}
        if sa:
            props["from_status"] = sa
        if sb:
            props["to_status"] = sb
        for k_src, k_dst in (("n", "n"), ("sid", "asset_source")):
            v = ref["properties"].get(k_src)
            if v not in (None, ""):
                props[k_dst] = str(v)
        out.append({"type": "Feature", "id": stable_id(f"change-{layer}-{this_build}", fid), "properties": props,
                    "geometry": {"type": "Point", "coordinates": _point(ref["geometry"])}})
    return out


def spec(counts, as_of, retrieved, with_changes):
    subs = [{
        "id": "pipeline_incidents", "geometry": "point", "minzoom": 0, "maxzoom": MAXZOOM, "fields": INCIDENT_FIELDS,
        "lod": [{"minzoom": 0, "rule": "incidents with a death or an in-patient injury reported"},
                {"minzoom": 4, "rule": "every incident"}],
        "confidence_rule": "source: place, time and facts as the operator reported them to PHMSA; "
                           "derived: the same, with a longitude's missing minus sign restored (lonfix)",
        "max_age_h": 24 * 45, "rebuild_every_h": 24 * 30, "shrink": {"max_drop_fraction": 0.02},
    }]
    if with_changes:
        subs.append({
            "id": "status_changes", "geometry": "point", "minzoom": 0, "maxzoom": MAXZOOM, "fields": CHANGE_FIELDS,
            "lod": [{"minzoom": 0, "rule": "every change"}],
            "confidence_rule": "derived: the asset's decoded status differs between two of our builds (same stable id)",
            "max_age_h": 24 * 45, "rebuild_every_h": 24 * 30, "shrink": {"max_drop_fraction": 1.0},
        })
    srcs = [{"id": "phmsa", **SOURCES["phmsa"], "as_of": as_of, "retrieved": retrieved, "feature_count": counts.get("phmsa", 0)}]
    if with_changes:
        srcs.append({"id": "own_builds", **SOURCES["own_builds"], "as_of": as_of, "retrieved": retrieved,
                     "feature_count": counts.get("own_builds", 0)})
    return {"contract": 1, "id": "asset_events", "title": "Events on oil and gas assets (raw records)",
            "builder": "scripts/asset_events_build.py",
            "attribution": "US PHMSA pipeline incident reports (public domain)" + ("; status changes between our builds" if with_changes else ""),
            "sources": srcs, "sublayers": subs}


def write(out_dir, incidents, changes, as_of):
    os.makedirs(out_dir, exist_ok=True)
    feats = {"pipeline_incidents": incidents}
    if changes is not None:
        feats["status_changes"] = changes
    counts = {"phmsa": len(incidents), "own_builds": len(changes or [])}
    if sum(len(v) for v in feats.values()) > MAX_FEATURES:
        raise SystemExit("events exceed the declared cap")
    for sub, fs in feats.items():
        ids = set()
        with open(os.path.join(out_dir, f"{sub}.geojsonl"), "w") as f:
            for feat in fs:
                if feat["id"] in ids:
                    raise SystemExit(f"{sub}: repeated id {feat['id']}")
                ids.add(feat["id"])
                f.write(json.dumps(feat, separators=(",", ":"), ensure_ascii=False) + "\n")
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(out_dir, "spec.json"), "w") as f:
        json.dump(spec(counts, as_of, retrieved, changes is not None), f, indent=1, ensure_ascii=False)
    return counts


def summarize(incidents):
    ps = [f["properties"] for f in incidents]
    return {"count": len(ps), "by_system": {k: sum(1 for p in ps if p["system"] == k) for k in PHMSA_FILES},
            "serious": sum(1 for p in ps if p["serious"]), "longitude_sign_restored": sum(1 for p in ps if p.get("lonfix")),
            "oldest": min(p["when"] for p in ps)[:10], "newest": max(p["when"] for p in ps)[:10]}


DATASET_ID, BUILDER = "asset_events", "scripts/asset_events_build.py"
TILES_REL = "client/public/tiles/asset_events.pmtiles"
META_REL = "client/public/tiles/asset_events.meta.json"


def manifest_inputs(meta):
    """The dataset manifest's facts, read from the served meta file."""
    return {"sources": [{k: x[k] for k in ("id", "name", "url", "as_of", "licence", "feature_count")}
                        | {"commercial_use": True, "share_alike": False} for x in meta["sources"]],
            "licence": "US government work, public domain", "attribution": meta["attribution"],
            "feature_count": meta["summary"]["count"],
            "coverage": {f"by_system.{k}": v for k, v in meta["summary"]["by_system"].items()}}


def publish(archive, out_dir, override_reason=None):
    """A baked archive -> the served pair (asset_events.pmtiles, asset_events.meta.json), through the shrink guard."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dataset_manifest as dm
    with open(os.path.join(out_dir, "spec.json")) as f:
        sp = json.load(f)
    with open(os.path.join(out_dir, "build_summary.json")) as f:
        built = json.load(f)
    subs = [{"id": "pipeline_incidents", "feature_count": built["counts"]["phmsa"]}]
    if any(x["id"] == "status_changes" for x in sp["sublayers"]):
        subs.append({"id": "status_changes", "feature_count": built["counts"]["own_builds"]})
    meta = {
        "built_at": dm.utc_now_iso(), "source_date": sp["sources"][0]["as_of"], "attribution": sp["attribution"],
        "sources": [{k: x[k] for k in ("id", "name", "url", "as_of", "retrieved", "licence", "licence_url", "feature_count")}
                    for x in sp["sources"]],
        "summary": built["summary"], "tileset": {"minzoom": 0, "maxzoom": MAXZOOM, "sublayers": subs},
    }
    tiles_tmp = os.path.join(out_dir, "asset_events.pmtiles.candidate")
    meta_tmp = os.path.join(out_dir, "asset_events.meta.json.candidate")
    shutil.copyfile(archive, tiles_tmp)
    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
        f.write("\n")
    m = dm.publish_repo_build(
        DATASET_ID, [(TILES_REL, tiles_tmp), (META_REL, meta_tmp)], built_at=meta["built_at"], builder_script=BUILDER,
        override_reason=override_reason, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--publish", metavar="ARCHIVE", help="serve this baked archive of --out: client/public/tiles/asset_events.pmtiles + its meta file, and stop")
    ap.add_argument("--allow-shrink", metavar="REASON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous", nargs=4, metavar=("LAYER", "PREV_GEOJSONL", "NEW_GEOJSONL", "PREV_BUILD_DATE"),
                    help="add status changes of one assets layer between two builds")
    args = ap.parse_args(argv)
    if args.publish:
        print(json.dumps(publish(args.publish, args.out, args.allow_shrink)["tileset"]))
        return
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    incidents, metas, as_ofs = [], {}, []
    for system, cfg in PHMSA_FILES.items():
        path = os.path.join(args.cache, cfg["name"]) if args.cache else None
        if path and os.path.exists(path):
            raw = open(path, "rb").read()
        else:
            raw = http(DOT_FILES.format(**cfg))
            if path:
                open(path, "wb").write(raw)
        as_ofs.append(file_date(raw))
        feats, metas[system] = incident_features(system, phmsa_rows(raw))
        incidents += feats
    changes = None
    if args.previous:
        layer, prev, new, prev_build = args.previous
        changes = status_changes(layer, prev, new, prev_build, date.today().isoformat())
    counts = write(args.out, incidents, changes, min(as_ofs))
    summary = {"counts": counts, "summary": summarize(incidents), "phmsa": metas}
    with open(os.path.join(args.out, "build_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"out": args.out, **summary}, indent=1))


if __name__ == "__main__":
    main()
