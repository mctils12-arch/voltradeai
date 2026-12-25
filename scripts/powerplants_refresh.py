#!/usr/bin/env python3
"""powerplants_refresh.py — the SCHEDULED rebuild of the US power plants layer
(datacore/powerplants/us_power_plants.json), from download to guarded publish.

Runs the three hand-run steps as one, reusing their functions unchanged:
  1. build_powerplants.build_plants       GPPD plants, EIA-860 coordinates, audited position fixes
  2. eia860m_refresh_registry             current solar/wind capacity (EIA-860M) + the plants GPPD lacks
  3. eia860m_add_brand_new_plants         solar/wind plants newer than the EIA-860 annual file
and leaves out every plant EIA-860M lists as retired with nothing still operating,
then publishes through dataset_manifest.publish_repo_build (a build that loses more than
the shrink limit is refused and the served file stays).

The newest editions are read from EIA's own index pages. EIA lists a file before it exists and
answers with a redirect or an HTML page, so an edition counts only when its bytes are a zip/xlsx;
otherwise the next one is tried. EIA refuses a pretend-browser User-Agent; this one says what it is.

    python3 scripts/powerplants_refresh.py [--cache DIR] [--allow-shrink REASON]
"""
import argparse
import calendar
import importlib.util
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_REL = "datacore/powerplants/us_power_plants.json"
BUILDER = "scripts/powerplants_refresh.py"
DATASET_ID = "powerplants"
GPPD_URL = ("https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
            "output_database/global_power_plant_database.csv")
ANNUAL_PAGE = "https://www.eia.gov/electricity/data/eia860/"
MONTHLY_PAGE = "https://www.eia.gov/electricity/data/eia860m/"
UA = "voltradeai-datacore/1.0 (+https://voltradeai.com)"
MONTHS = [m.lower() for m in calendar.month_name[1:]]
VERIFIED_TOP = 100  # server/powerplants.test.ts: every top-100 plant is imagery-verified


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def annual_editions(html, base=ANNUAL_PAGE):
    """[(year, url)] newest first; the early-release file (…ER.zip) is not a final edition."""
    found = {int(y): urllib.parse.urljoin(base, h) for h, y in re.findall(r'href="([^"]*eia860(\d{4})\.zip)"', html, re.I)}
    return sorted(found.items(), reverse=True)


def monthly_editions(html, base=MONTHLY_PAGE):
    """[((year, month), url)] newest first."""
    found = {}
    for h, m, y in re.findall(r'href="([^"]*?([a-z]+)_generator(\d{4})\.xlsx)"', html, re.I):
        if m.lower() in MONTHS:
            found[(int(y), MONTHS.index(m.lower()) + 1)] = urllib.parse.urljoin(base, h)
    return sorted(found.items(), reverse=True)


def month_end(year, month):
    return f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"


def fetch(url, timeout=300):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
        return r.read()


def newest_real(editions, cache, suffix, get=fetch, tries=4):
    """(edition, path) of the newest edition whose bytes really are a zip container."""
    errors = []
    for ed, url in editions[:tries]:
        path = os.path.join(cache, f"{'-'.join(map(str, ed)) if isinstance(ed, tuple) else ed}{suffix}")
        if not (os.path.exists(path) and zipfile.is_zipfile(path)):
            try:
                body = get(url)
            except OSError as e:
                errors.append(f"{url}: {e}")
                continue
            with open(path, "wb") as f:
                f.write(body)
        if zipfile.is_zipfile(path):
            return ed, path
        errors.append(f"{url}: listed but not published yet")
    raise RuntimeError("no usable edition: " + "; ".join(errors or ["none listed on the index page"]))


def annual_sheets(zip_path, out_dir):
    """{plants, solar, wind} paths out of the annual zip, whatever year it carries."""
    want = {"plants": r"2___Plant_Y\d{4}\.xlsx$", "solar": r"3_3_Solar_Y\d{4}\.xlsx$", "wind": r"3_2_Wind_Y\d{4}\.xlsx$"}
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for key, pat in want.items():
            names = [n for n in z.namelist() if re.search(pat, n)]
            if len(names) != 1:
                raise RuntimeError(f"annual file: expected one {key} sheet, found {names}")
            out[key] = os.path.join(out_dir, key + ".xlsx")
            with z.open(names[0]) as src, open(out[key], "wb") as dst:
                dst.write(src.read())
    return out


def hold_unverified_top(plants, top=VERIFIED_TOP):
    """(plants, held): drop unverified rows until the largest `top` are all imagery-verified.
    A plant that size is shown only once someone has checked its position; the report names it."""
    plants = sorted(plants, key=lambda p: -p[1])
    held = []
    while True:
        bad = [p for p in plants[:top] if p[6] != 1]
        if not bad:
            return plants, held
        held += bad
        ids = {id(p) for p in bad}
        plants = [p for p in plants if id(p) not in ids]


def monthly_generators(xlsx_path, sheet):
    """(plant id, technology) of every generator on one EIA-860M sheet."""
    import openpyxl
    rows = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)[sheet].iter_rows(values_only=True)
    hdr = next(r for r in rows if r and "Plant ID" in r)
    i_id, i_tech = hdr.index("Plant ID"), hdr.index("Technology")
    odd = []
    for r in rows:
        v = str(r[i_id] if i_id < len(r) and r[i_id] is not None else "").strip().removesuffix(".0")
        if v.isdigit():
            yield int(v), str(r[i_tech] or "")
        elif v:
            odd.append(v[:60])
    # the sheet ends in a few note lines; more than that means EIA changed the plant codes, and a plant
    # missing here could be taken for closed
    if odd:
        print(f"[powerplants] {sheet}: {len(odd)} rows without a plant code: {odd[:3]}")
    if len(odd) > 10:
        raise SystemExit(f"{sheet}: {len(odd)} rows without a plant code, expected only note lines")


def closed_plants(operating, retired):
    """Plant codes with a retired generator and none still operating. EIA's Operating sheet also holds
    units on standby or out of service, so a plant that is only idle stays. A battery installed at a
    closed station does not keep the old station on the map."""
    running = {pid for pid, tech in operating if "batter" not in tech.lower()}
    return {pid for pid, tech in retired if "batter" not in tech.lower()} - running


def build(gppd, sheets, monthly):
    bpp, ref, new = _load("build_powerplants"), _load("eia860m_refresh_registry"), _load("eia860m_add_brand_new_plants")
    dst = os.path.join(ROOT, "datacore", "powerplants")
    with open(os.path.join(dst, "imagery_verified.json"), encoding="utf-8") as f:
        verified = set(json.load(f)["ids"])
    with open(os.path.join(dst, "position_overrides.json"), encoding="utf-8") as f:
        overrides = {o["gppd_idnr"]: o for o in json.load(f)["overrides"]}
    as_of, rows = ref.load_eia860m_operating_plant_rows(monthly)
    capacity, bad_ids = ref.eia860m_capacity_by_plant_fuel(rows)
    closed = closed_plants(monthly_generators(monthly, "Operating"), monthly_generators(monthly, "Retired"))
    eia = bpp.load_eia(sheets["plants"])
    base, _, _ = bpp.build_plants(gppd, eia, verified, overrides, capacity_override=capacity, closed=closed)
    every, _, _ = bpp.build_plants(gppd, eia, verified, overrides, capacity_override=capacity)
    by_fuel = defaultdict(dict)
    for (code, fuel), mw in capacity.items():
        by_fuel[fuel][code] = mw
    missing, _ = ref.build_missing_plants_supplement(gppd, sheets["plants"], sheets["solar"], sheets["wind"],
                                                     capacity_override_by_fuel_code=by_fuel)
    gppd_codes = new.gppd_all_usa_codes(new.load_gppd_country_idnr_rows(gppd))
    monthly_plants = new.eia860m_plants_by_fuel(new.load_eia860m_operating_rows(monthly))
    brand_new = []
    for fuel in ("solar", "wind"):
        annual = set(new.eia860_capacity_by_code(new.load_eia860_generator_rows(sheets[fuel])))
        brand_new += new.build_brand_new_plant_rows(fuel, monthly_plants.get(fuel, {}), annual, gppd_codes)[0]
    plants, held = hold_unverified_top(base + missing + brand_new)
    return plants, {"eia860m_as_of": as_of, "gppd_rows": len(base),
                    "closed_plants_removed": len(every) - len(base), "closed_mw_removed": round(sum(p[1] for p in every) - sum(p[1] for p in base)), "missing_plants_added": len(missing),
                    "brand_new_plants_added": len(brand_new), "skipped_bad_plant_id": bad_ids,
                    "held_back_until_imagery_verified": [{"name": p[0], "mw": p[1], "fuel": p[2]} for p in held]}


def manifest_inputs(doc):
    """The dataset manifest's inputs, read from the built file itself."""
    year = doc["editions"]["eia860"]
    my, mm = map(int, doc["editions"]["eia860m"].split("-"))
    return {
        "licence": "CC BY 4.0 (WRI GPPD); public domain (EIA-860)", "attribution": doc["source"],
        "feature_count": len(doc["plants"]), "coverage": {"verified": doc["verified_count"]},
        "sources": [
            {"id": "gppd", "name": "WRI Global Power Plant Database v1.3.0", "as_of": None, "licence": "CC BY 4.0"},
            {"id": "eia860", "name": f"EIA-860 annual, {year}", "as_of": f"{year}-12-31", "licence": "public domain",
             "max_age_h": 17520, "max_age_note": "EIA publishes one final annual file, about nine months after the year ends"},
            {"id": "eia860m", "name": "EIA-860M monthly", "as_of": month_end(my, mm), "licence": "public domain",
             "max_age_h": 2880, "max_age_note": "EIA publishes each month about four weeks after it ends"},
        ],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", help="directory for downloads (reused when present)")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    cache = args.cache or os.path.join(tempfile.gettempdir(), "powerplants_refresh")
    os.makedirs(cache, exist_ok=True)
    year, annual_zip = newest_real(annual_editions(fetch(ANNUAL_PAGE).decode("utf-8", "replace")), cache, "-eia860.zip")
    (my, mm), monthly = newest_real(monthly_editions(fetch(MONTHLY_PAGE).decode("utf-8", "replace")), cache, "-eia860m.xlsx")
    gppd = os.path.join(cache, "gppd.csv")
    if not os.path.exists(gppd):
        body = fetch(GPPD_URL)
        with open(gppd, "wb") as f:
            f.write(body)
    plants, report = build(gppd, annual_sheets(annual_zip, cache), monthly)
    out = {
        "_doc": "US power plants (RAW reference layer). Plants: WRI GPPD v1.3.0 (CC BY 4.0) plus the solar and wind plants it "
                f"lacks from EIA-860 {year} and EIA-860M {MONTHS[mm - 1].title()} {my}; coordinates preferentially from EIA-860; "
                "solar and wind capacity from EIA-860M. Other fuels keep GPPD's capacity. Plants EIA-860M lists as retired with nothing "
                "still operating are left out. row[6]=1 means position imagery-verified, "
                "0 means as the registry reports it. Rebuilt on a schedule by " + BUILDER + ".",
        "source": "Global Power Plant Database v1.3.0 (WRI, CC BY 4.0) + EIA-860",
        "editions": {"eia860": year, "eia860m": f"{my}-{mm:02d}"},
        "fuels": ["nuclear", "coal", "gas", "oil", "hydro", "wind", "solar", "other"],
        "count": len(plants), "verified_count": sum(p[6] for p in plants), "plants": plants,
    }
    tmp = os.path.join(ROOT, OUT_REL + ".candidate")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    dm = _load("dataset_manifest")
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              override_reason=args.allow_shrink, **manifest_inputs(out))
    print(json.dumps({**report, "plants": len(plants), "status": m["status"], "version": m["version"]}, indent=1))
    if m["status"] == "rejected":
        raise SystemExit("refused by the shrink guard: " + str(m["guard"]["reason"]))


if __name__ == "__main__":
    main()
