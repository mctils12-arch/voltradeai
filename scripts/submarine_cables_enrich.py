#!/usr/bin/env python3
"""
Submarine cables: ENRICHMENT JOIN (map work order Part 3 item 2, 2026-12-08).

Called by `scripts/submarine_cables_build.py --enrich-existing`; adds facts to
cables already in the committed file. Nothing here changes a geometry.

SOURCES (licences read at the source 2026-12-08; datacore/LICENSING_AUDIT.md):
  * Wikidata (CC0): the items the file already holds (joined by explicit
    wikidata/wikipedia tag in the build). Their English Wikipedia sitelink and
    aliases are read here.
  * English Wikipedia (CC BY-SA 4.0): FACTS ONLY from the article's
    "Infobox submarine communications cable" (owners, landing points, design
    capacity, length, first use date), never prose. Reached only through the
    item's own sitelink (an identifier), never by searching a name. Each joined
    item keeps the article revision id it was read from. CC BY-SA: attributed
    on the layer, and the derived file is treated like our ODbL work (not
    offered for download).
  * FCC (US government work, public domain, 17 U.S.C. 105): the 2024 circuit
    capacity report, DA 25-1072 (docs.fcc.gov/public/attachments/DA-25-1072A2.pdf),
    read through `pdftotext -layout`: per US-international cable its region,
    available capacity at 31 Dec 2024 and planned capacity at 31 Dec 2026
    (Table 3; "*" = withheld at the filer's request), and its foreign landing
    countries (Attachment A). JOIN RULE (confidence "derived"): the FCC's cable
    name, normalised, equals exactly one Wikidata label/alias/enwiki title among
    the file's items, and that item is the only candidate for that FCC row.
  NOT used: TeleGeography (not licensed; P13628 is stored as an identifier for
  a link and never followed).

Every value carries where it came from: `wp` (Wikipedia, with revid) and `fcc`
(FCC, with the report id and the join rule) are separate sub-objects of an
item, so the card can say "(Wikipedia)" / "(FCC, matched by name)".
"""
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
FCC_REPORT_URL = "https://docs.fcc.gov/public/attachments/DA-25-1072A2.pdf"
FCC_REPORT_ID = "FCC DA 25-1072 (circuit capacity data, 31 Dec 2024)"
INFOBOX_RE = re.compile(r"\{\{\s*Infobox[ _]submarine[ _]communications[ _]cable", re.I)
BITRATE_GBPS = {"tbit/s": 1000.0, "tbps": 1000.0, "tb/s": 1000.0, "gbit/s": 1.0, "gbps": 1.0, "gb/s": 1.0,
                "mbit/s": 0.001, "mbps": 0.001, "mb/s": 0.001}


# ── Wikipedia infobox (pure) ───────────────────────────────────────────────
def _template_body(text, start):
    """The text of the template opening at `start` up to its matching }}."""
    depth, j = 0, start
    while j < len(text):
        if text.startswith("{{", j):
            depth += 1
            j += 2
            continue
        if text.startswith("}}", j):
            depth -= 1
            j += 2
            if depth == 0:
                return text[start:j]
            continue
        j += 1
    return text[start:]


def _split_top(body, sep="|"):
    parts, cur, depth, k = [], "", 0, 0
    while k < len(body):
        two = body[k:k + 2]
        if two in ("{{", "[["):
            depth += 1
            cur += two
            k += 2
            continue
        if two in ("}}", "]]"):
            depth -= 1
            cur += two
            k += 2
            continue
        if body[k] == sep and depth == 0:
            parts.append(cur)
            cur = ""
            k += 1
            continue
        cur += body[k]
        k += 1
    parts.append(cur)
    return parts


def parse_infobox(wikitext):
    """{field: raw value} of the cable infobox, or None when the article has none."""
    m = INFOBOX_RE.search(wikitext or "")
    if not m:
        return None
    body = _template_body(wikitext, m.start())[2:-2]
    out = {}
    for part in _split_top(body)[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            k, v = k.strip().lower(), v.strip()
            if v:
                out[k] = v
    return out


def strip_markup(s):
    s = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->", "", s or "", flags=re.S)
    s = re.sub(r"\{\{\s*(?:flagicon|flag icon|flagdeco)[^}]*\}\}", "", s, flags=re.I)
    s = re.sub(r"\{\{\s*[Cc]oord\s*\|[^}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\{\{\s*(?:nowrap|nobr)\s*\|([^}]*)\}\}", r"\1", s, flags=re.I)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"'''?|<[^>]+>", "", s)
    return re.sub(r"\s+", " ", s).strip(" ,;|")


def coord_template(s):
    """[lon, lat] from a {{Coord|…}} template (decimal or d/m/s with N/S/E/W), else None."""
    m = re.search(r"\{\{\s*[Cc]oord\s*\|([^}]*)\}\}", s or "")
    if not m:
        return None
    parts = [x.strip() for x in m.group(1).split("|") if x.strip() and "=" not in x and ":" not in x]

    def take(xs):
        """degrees [minutes [seconds]] then a hemisphere letter -> (signed value, tokens used)."""
        v, k = 0.0, 0
        for x in xs:
            if x in ("N", "E", "S", "W"):
                return (-v if x in ("S", "W") else v), k + 1
            if k == 3:
                raise ValueError("no hemisphere after d/m/s")
            v += float(x) / (60 ** k)
            k += 1
        raise ValueError("no hemisphere")
    try:
        if len(parts) == 2 and not any(x in ("N", "S", "E", "W") for x in parts):
            lat, lon = float(parts[0]), float(parts[1])
        else:
            lat, used = take(parts)
            lon, _ = take(parts[used:])
    except (ValueError, IndexError):
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat or lon):
        return [round(lon, 4), round(lat, 4)]
    return None


def landing_items(value):
    """The infobox landing_points value split into its listed items, in order:
    [{"name": plain text, "links": [linked page titles], "coord": [lon, lat] | None}]."""
    v = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", value or "", flags=re.S)
    m = re.search(r"\{\{\s*(?:unbulleted list|ubl|plainlist|plain list|flatlist|bulleted list|ordered list)\s*\|", v, re.I)
    if m:
        body = _template_body(v, m.start())[2:-2]
        raw = []
        for part in _split_top(body)[1:]:
            kv = re.match(r"^\s*([A-Za-z0-9_ ]+?)\s*=(.*)$", part, re.S)
            if kv and not kv.group(1).strip().isdigit():
                continue  # a named list option (item1_value=, class=, style=), not an item
            raw.append(kv.group(2) if kv else part)
    else:
        raw = re.split(r"\n\s*[#*]+|<br\s*/?>|^\s*[#*]+|\n(?=\s*'*\s*\d+\.\s)", v, flags=re.M)
    out = []
    for it in raw:
        it = re.sub(r"^\s*'*\s*\d+\.?\s*'*\s*(?=\S)", "", it.strip()) if re.match(r"^\s*'*\s*\d+\.", it.strip()) else it.strip()
        name = re.sub(r"\(\s*\)", "", strip_markup(it)).strip(" ,;")
        if not name or name.endswith(":"):  # a heading inside the list ("ULYSSES-1:"), not a place
            continue
        out.append({"name": name[:120], "links": [l.strip() for l in re.findall(r"\[\[([^\]|#]+)", it)],
                    "coord": coord_template(it)})
    return out


def parse_bitrate_gbps(value):
    """One stated bitrate ("7.68 Tbit/s") -> Gbit/s; None when there is none or
    more than one distinct value (a range or per-segment list is not one design capacity)."""
    vals = set()
    for num, unit in re.findall(r"([0-9]+(?:[.,][0-9]+)?)\s*(Tbit/s|Tbps|Tb/s|Gbit/s|Gbps|Gb/s|Mbit/s|Mbps|Mb/s)", strip_markup(value), re.I):
        vals.add(round(float(num.replace(",", ".")) * BITRATE_GBPS[unit.lower()], 3))
    return vals.pop() if len(vals) == 1 else None


def parse_length_km(value):
    """A stated length in km. "12.935 km" is ambiguous (a thousands dot or a
    decimal point) and is read as nothing rather than guessed."""
    if re.search(r"\b\d{1,3}\.\d{3}\s*(km|mi)\b", strip_markup(value)):
        return None
    m = re.search(r"\{\{\s*convert\s*\|\s*([0-9][0-9,.]*)\s*\|\s*(km|mi|nmi)\b", value or "", re.I)
    if m:
        n = float(m.group(1).replace(",", ""))
        return round(n * {"km": 1.0, "mi": 1.609344, "nmi": 1.852}[m.group(2).lower()], 1)
    m = re.search(r"([0-9][0-9,.]*)\s*(km|kilomet)", strip_markup(value), re.I)
    return round(float(m.group(1).replace(",", "")), 1) if m else None


def parse_year(value):
    m = re.search(r"\{\{\s*(?:start date|start date and age|dts)\s*\|\s*(?:df=y\s*\|\s*)?(\d{4})", value or "", re.I)
    if m:
        return int(m.group(1))
    years = re.findall(r"\b(18[5-9]\d|19\d\d|20[0-4]\d)\b", strip_markup(value))
    return int(years[0]) if len(set(years)) == 1 else None


# An owners value that names nobody ("Consortium", "18 companies", "Carrier
# consortium of 25") is a count or a word, not an owner: never shown as a name.
GENERIC_OWNER = re.compile(r"(?i)(and|others|etc\.?|various|n/?a|(a |the )?(carrier |international )?consortium"
                           r"( of \d+( \w+)?)?|\d+ (companies|carriers|operators|members|partners|telecom(munication)? companies))")


def split_names(value):
    """Owners field -> names (list templates, <br>, commas outside parentheses)."""
    v = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", value or "", flags=re.S)
    m = re.search(r"\{\{\s*(?:unbulleted list|ubl|plainlist|plain list|flatlist|hlist)\s*\|", v, re.I)
    raw = _split_top(_template_body(v, m.start())[2:-2])[1:] if m else re.split(r"<br\s*/?>|\n\s*[*#]", v)
    names = []
    for it in raw:
        for piece in re.split(r",(?![^()]*\))", strip_markup(it)):
            piece = re.sub(r"^\((.*)\)$", r"\1", piece.strip(" .;")).strip()
            piece = re.sub(r"(?i)\s+(and|&)\s+(others|more|other partners)$|\s+etc\.?$", "", piece).strip()
            if 1 < len(piece) <= 80 and not GENERIC_OWNER.fullmatch(piece):
                names.append(piece)
    seen, out = set(), []
    for n in names:
        if n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def wikipedia_facts(infobox, revid, title):
    """Facts the infobox states (absent when it does not). Never prose."""
    if not infobox:
        return None
    f = {"title": title, "revid": revid}
    owners = split_names(infobox.get("owners", ""))
    if owners:
        f["owners"] = owners[:40]
    lp = landing_items(infobox.get("landing_points", ""))
    if lp:
        f["landing"] = [{k: v for k, v in (("name", x["name"]), ("coord", x["coord"])) if v} for x in lp][:60]
    gbps = parse_bitrate_gbps(infobox.get("design_capacity", ""))
    if gbps:
        f["design_gbps"] = gbps
    km = parse_length_km(infobox.get("length", ""))
    if km:
        f["length_km"] = km
    y = parse_year(infobox.get("first_use_date", ""))
    if y:
        f["rfs_year"] = y
    return f if len(f) > 2 else None


# ── FCC circuit capacity report (pure, on pdftotext -layout text) ──────────
def _num(tok):
    return None if tok == "*" else float(tok.replace(",", ""))


def parse_fcc_report(text):
    """{cable name: {region, available_gbps|None, planned_gbps|None, withheld: bool,
    foreign_landing: [countries]}} from Table 3 and Attachment A."""
    lines = text.splitlines()
    out = {}
    region = None
    in_t3 = False
    pending = None
    for line in lines:
        s = line.strip()
        if s == "Table 3":
            in_t3 = True
            continue
        if s == "Table 4":
            in_t3 = False
        if not in_t3:
            continue
        m = re.match(r"^(Americas|Atlantic|Pacific) Region$", s)
        if m:
            region = m.group(1)
            continue
        m = re.match(r"^(?:\d+\s+)?(.+?)\s{2,}(\*|[0-9][0-9,]*\.[0-9])\s+(\*|[0-9][0-9,]*\.[0-9])$", s)
        if m and not m.group(1).startswith(("Total", "Americas Region", "Atlantic Region", "Pacific Region")):
            name = re.sub(r"^\d+\s+", "", m.group(1)).strip()
            if pending:
                name = f"{pending} {name}"
                pending = None
            out[name] = {"region": region, "available_gbps": _num(m.group(2)), "planned_gbps": _num(m.group(3)),
                         "withheld": m.group(2) == "*"}
            continue
        m = re.match(r"^\d+\s+(.+)$", s)
        if m and region and not re.search(r"\s{2,}", s):
            pending = m.group(1).strip()  # a cable name wrapped onto two lines
        elif s and region and not s[0].isdigit() and not re.search(r"\s{2,}|Capacity|Cable System|as of", s):
            pending = s if pending is None else pending
    # Attachment A only ("No. Region Cable Name Foreign Landing Point"); Attachment B swaps the columns
    in_a = False
    for line in lines:
        s = line.strip()
        if s == "Attachment A":
            in_a = True
            continue
        if s == "Attachment B":
            in_a = False
        if not in_a:
            continue
        m = re.match(r"^\d+\s+(Americas|Atlantic|Pacific)\s+(.+?)\s{2,}(\S.*?)$", s)
        if m:
            name, country = m.group(2).strip(), m.group(3).strip()
            row = out.setdefault(name, {"region": m.group(1)})
            row.setdefault("foreign_landing", [])
            if country not in row["foreign_landing"]:
                row["foreign_landing"].append(country)
    return out


def norm_name(s):
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"\(([^)]*)\)", r" \1 ", s)
    s = re.sub(r"\b(cable system|cable network|submarine cable system|submarine cable|cable|system|network|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]", "", s)


def fcc_join(fcc, items):
    """{qid: (fcc name, fcc row)} where the FCC name (or its parenthesised short
    form) equals exactly one item's normalised label/alias/title and no other
    FCC row claims that item. `items` = {qid: [names]}."""
    index = {}
    for q, names in items.items():
        for n in names:
            k = norm_name(n)
            if len(k) >= 3:
                index.setdefault(k, set()).add(q)
    claims = {}
    for name, row in fcc.items():
        keys = {norm_name(name)}
        short = re.search(r"\(([^)]+)\)", name)
        if short:
            keys.add(norm_name(short.group(1)))
            keys.add(norm_name(re.sub(r"\([^)]*\)", "", name)))
        qs = set()
        for k in keys:
            qs |= index.get(k, set())
        if len(qs) == 1:
            claims.setdefault(qs.pop(), []).append(name)
    return {q: (names[0], fcc[names[0]]) for q, names in claims.items() if len(names) == 1}


# ── network (cached) ───────────────────────────────────────────────────────
def _get(url, user_agent, cache_path=None, tries=10):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return f.read()
    wait = 15
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            if body[:1] == b"{" and b'"error"' in body[:200]:
                raise RuntimeError(body[:160])
            if cache_path:
                with open(cache_path, "wb") as f:
                    f.write(body)
            return body
        except Exception as e:  # noqa: BLE001  (429 / busy: back off, one request at a time)
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            time.sleep(min(int(ra) if ra and str(ra).isdigit() else wait, 120))
            wait = min(wait * 2, 120)
    raise RuntimeError("gave up: " + url)


def fetch_sitelinks(qids, wd_get):
    """{qid: {"enwiki": title, "aliases": [...]}} through the build's own Wikidata getter."""
    out = {}
    qs = sorted(qids)
    for i in range(0, len(qs), 50):
        doc = wd_get({"action": "wbgetentities", "ids": "|".join(qs[i:i + 50]), "props": "sitelinks|aliases|labels",
                      "sitefilter": "enwiki", "languages": "en"}, f"sl_{i}_{len(qs)}")
        for q, e in (doc.get("entities") or {}).items():
            out[q] = {"enwiki": ((e.get("sitelinks") or {}).get("enwiki") or {}).get("title"),
                      "names": [((e.get("labels") or {}).get("en") or {}).get("value")] +
                               [a["value"] for a in (e.get("aliases") or {}).get("en", [])]}
    return out


def fetch_wikitext(titles, user_agent, cache_dir=None):
    """{title: (revid, wikitext)} for enwiki titles, 50 per request, redirects followed."""
    out = {}
    ts = sorted(set(t for t in titles if t))
    for i in range(0, len(ts), 50):
        chunk = ts[i:i + 50]
        url = WIKIPEDIA_API + "?" + urllib.parse.urlencode({
            "action": "query", "prop": "revisions", "rvprop": "content|ids", "rvslots": "main", "redirects": 1,
            "titles": "|".join(chunk), "format": "json", "formatversion": 2})
        cp = os.path.join(cache_dir, f"wp_rev_{i}_{len(ts)}.json") if cache_dir else None
        doc = json.loads(_get(url, user_agent, cp))
        q = doc.get("query") or {}
        back = {}
        for x in q.get("normalized", []) + q.get("redirects", []):
            back[x["to"]] = back.get(x["from"], x["from"])
        for pg in q.get("pages", []):
            if pg.get("revisions"):
                rev = pg["revisions"][0]
                out[back.get(pg["title"], pg["title"])] = (rev["revid"], rev["slots"]["main"]["content"])
        time.sleep(1)
    return out


def fetch_fcc_text(user_agent, cache_dir=None):
    pdf = os.path.join(cache_dir or "/tmp", "DA-25-1072A2.pdf")
    if not os.path.exists(pdf):
        with open(pdf, "wb") as f:
            f.write(_get(FCC_REPORT_URL, user_agent))
    try:
        return subprocess.run(["pdftotext", "-layout", pdf, "-"], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"pdftotext (poppler-utils) is needed to read the FCC report: {e}")


# ── the stage ──────────────────────────────────────────────────────────────
def enrich(doc, sitelinks, wikitext, fcc):
    """Attach `wp` and `fcc` facts to the file's Wikidata items. Returns counts."""
    counts = {"items": len(doc.get("wikidata", {})), "with_enwiki": 0, "with_infobox": 0, "wikipedia_facts": 0, "fcc": 0}
    names = {}
    for q, item in doc.get("wikidata", {}).items():
        item.pop("wp", None)
        item.pop("fcc", None)
        sl = sitelinks.get(q) or {}
        names[q] = [n for n in sl.get("names", []) + [item.get("label"), sl.get("enwiki")] if n]
        title = sl.get("enwiki")
        if not title:
            continue
        counts["with_enwiki"] += 1
        rev = wikitext.get(title)
        if not rev:
            continue
        ib = parse_infobox(rev[1])
        if ib is not None:
            counts["with_infobox"] += 1
        f = wikipedia_facts(ib, rev[0], title)
        if f:
            item["wp"] = f
            counts["wikipedia_facts"] += 1
    for q, (name, row) in fcc_join(fcc, names).items():
        rec = {"name": name, "report": FCC_REPORT_ID, "join": "name"}
        for k in ("region", "available_gbps", "planned_gbps", "withheld", "foreign_landing"):
            if row.get(k) is not None:
                rec[k] = row[k]
        doc["wikidata"][q]["fcc"] = rec
        counts["fcc"] += 1
    return counts
