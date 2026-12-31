#!/usr/bin/env python3
"""Star systems for the space view: every confirmed planet with a known distance, from the Open Exoplanet Catalogue.

    git clone --depth 1 https://github.com/OpenExoplanetCatalogue/open_exoplanet_catalogue <dir>
    python3 -I scripts/space/build_systems.py <dir>

SOURCE: Open Exoplanet Catalogue, MIT licence (Copyright (C) 2012 Hanno Rein and contributors): free to use and sell,
the notice has to travel with it (it is written into systems.json). Newer published figures for single systems, and the
few sentences about them, are in systems_notes.json, each with its own source.

WRITES client/public/space/deep/systems.json (the stars, one short row each: what is fetched far out) and
client/public/space/deep/systems/<n>.json (their planets, 64 files: only the one you fly to is fetched). Running it again
on a newer copy of the catalogue is the whole refresh; no drawing code knows a system by name.

WHAT IS NOT MEASURED IS MARKED, never quietly filled in. Each planet carries `x`, letters for the figures worked out here:
  r radius from its mass   m mass from its radius   l the mass is a lower limit   t temperature from the starlight it gets
  p where it is on its orbit is not known today   i its orbit's tilt   n which way the orbit is turned on the sky
  e the orbit's stretch (taken as round)
"""
import datetime, glob, hashlib, json, math, os, re, subprocess, sys
import xml.etree.ElementTree as ET

SHARDS = 64
EPOCH_JD = 2461406.0                 # 2027-01-01 12:00 UTC: mean anomalies are given for this moment
RJ_RE, MJ_ME, AU_RSUN = 11.209, 317.83, 215.032
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "client", "public", "space", "deep")


def num(el, tag):
    c = el.find(tag)
    if c is None or not (c.text or "").strip():
        return None, None
    try:
        v = float(c.text)
    except ValueError:
        return None, None
    errs = [abs(float(c.get(k))) for k in ("errorminus", "errorplus") if c.get(k)]
    if errs:
        return v, max(errs)
    d = c.text.strip().split(".")
    return v, 10.0 ** -(len(d[1]) if len(d) > 1 else 0)          # no error given: the last digit written


def sig(v, n=5):
    return None if v is None else float(f"{v:.{n}g}")


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def sexa(t, hours):
    p = t.split()
    s = -1 if p[0].startswith("-") else 1
    v = [abs(float(x)) for x in p] + [0, 0]
    return s * (v[0] + v[1] / 60 + v[2] / 3600) * (15 if hours else 1)


def star_of(el):
    """What is known of a star, with the gaps filled from the others by the usual rules for ordinary stars (marked)."""
    m, r, t = (num(el, k)[0] for k in ("mass", "radius", "temperature"))
    sp = (el.findtext("spectraltype") or "").strip()
    name = el.findtext("name") or ""
    pulsar = "PSR" in name or "pulsar" in sp.lower()
    dwarf = sp.upper().startswith("D") and not sp.startswith("d")
    x = ""
    if t is None:
        by = {"O": 35000, "B": 15000, "A": 8500, "F": 6600, "G": 5700, "K": 4600, "M": 3300, "L": 1900, "T": 1100}
        if sp[:1] in by:
            t = by[sp[0]]
        elif pulsar:
            t = 30000
        elif dwarf:
            t = 10000
        elif m:
            t = 5772 * m ** 0.55 if m > 0.45 else 3300
        x += "t"
    if m is None and r:
        m = r if r < 1.5 else 1.2; x += "m"
    if r is None:
        if pulsar: r = 1.7e-5
        elif dwarf: r = 0.012
        elif m: r = max(0.1, m ** (0.8 if m < 1 else 0.57))
        x += "r"
    if m is None:
        m = 1.4 if pulsar else 0.6 if dwarf else None
        x += "m"
    age = num(el, "age")[0]
    return {"n": name, "m": sig(m, 4), "r": sig(r, 4), "t": round(t) if t else None, "sp": sp or None, "age": sig(age, 3), "x": x,
            **({"k": "pulsar"} if pulsar else {"k": "white dwarf"} if dwarf else {})}


def radius_from_mass(me):            # Chen & Kipping 2017, the middle of their fit
    return 1.008 * me ** 0.279 if me < 2.04 else 0.808 * me ** 0.589 if me < 132 else 17.74 * me ** -0.044


def mass_from_radius(re_):
    return (re_ / 1.008) ** (1 / 0.279) if re_ < 1.23 else (re_ / 0.808) ** (1 / 0.589) if re_ < 11 else None


def planet_of(el, stars, lum, letter):
    x = set()
    mj, _ = num(el, "mass"); rj, _ = num(el, "radius")
    me, re_ = (mj * MJ_ME if mj else None), (rj * RJ_RE if rj else None)
    mt = el.find("mass")
    if mt is not None and mt.get("type") == "msini": x.add("l")
    if re_ is None and me: re_ = radius_from_mass(me); x.add("r")
    if me is None and re_: me = mass_from_radius(re_); x.add("m")
    if re_ is None: return None
    M = sum(s["m"] or 0 for s in stars) or 1.0
    P, dP = num(el, "period"); a, _ = num(el, "semimajoraxis")
    if a is None and P: a = (M * (P / 365.25) ** 2) ** (1 / 3)
    if a is None:
        for s in el.findall("separation"):
            if s.get("unit") == "AU" and s.text: a = float(s.text); x.add("e")
    if P is None and a: P = 365.25 * math.sqrt(a ** 3 / M); dP = P
    if not a or not P: return None
    e, _ = num(el, "eccentricity")
    if e is None: e = 0.0; x.add("e")
    e = min(max(e, 0), 0.97)
    i, _ = num(el, "inclination")
    transits = (el.findtext("istransiting") or "").strip() == "1" or el.find("transittime") is not None
    if i is None: i = 89.9 if transits else None
    if i is None: x.add("i")
    node, _ = num(el, "ascendingnode")
    if node is None: x.add("n")
    w, _ = num(el, "periastron")
    if w is None: w = 90.0 if transits else 0.0
    # where it is today: from a transit or a closest approach that was timed, if the period is known well enough to count on
    M0 = None
    tt, _ = num(el, "transittime"); tp, _ = num(el, "periastrontime")
    t0 = tt if tt and 2.3e6 < tt < 2.6e6 else tp if tp and 2.3e6 < tp < 2.6e6 else None
    if t0:
        if t0 == tt:
            f = math.radians(90 - w)
            E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(f / 2), math.sqrt(1 + e) * math.cos(f / 2))
            m0 = E - e * math.sin(E)
        else: m0 = 0.0
        turns = (EPOCH_JD - t0) / P
        if abs(turns) * (dP or P) / P < 0.08: M0 = (math.degrees(m0) + 360 * turns) % 360
    if M0 is None: x.add("p")
    T, _ = num(el, "temperature")
    if T is None or not 3 < T < 6000:
        T = 278.5 * lum ** 0.25 / math.sqrt(a) if lum else None; x.add("t")
    y = el.findtext("discoveryyear")
    return {"n": letter, "r": sig(re_, 4), "m": sig(me, 4), "P": sig(P, 9), "a": sig(a), "e": sig(e, 3), "i": sig(i, 5), "w": sig(w % 360, 4), "node": sig(node, 4),
            "M0": None if M0 is None else round(M0, 2), "T": None if T is None else round(T), "y": int(y) if y and y.isdigit() else None,
            "by": el.findtext("discoverymethod"), "x": "".join(sorted(x))}


def main():
    src = sys.argv[1]
    notes = json.load(open(os.path.join(HERE, "systems_notes.json")))
    as_of = subprocess.run(["git", "-C", src, "log", "-1", "--format=%cI"], capture_output=True, text=True).stdout.strip()[:10]
    hosts, skipped = [], {"no distance": 0, "no size or orbit": 0}

    def walk(node, up, companions):
        """`node`: a <star> or <binary> that planets go round. Everything else that belongs to the system is a companion."""
        planets = [p for p in node.findall("planet") if any(l.text == "Confirmed planets" for l in p.findall("list")) and not any("Retracted" in (l.text or "") for l in p.findall("list"))]
        if planets:
            stars = [star_of(s) for s in ([node] if node.tag == "star" else list(node.iter("star")))]
            lum = sum(((s["r"] or 0) ** 2) * ((s["t"] or 0) / 5772) ** 4 for s in stars if s.get("k") != "pulsar")
            name = node.findtext("name") or up["name"]
            out = []
            for p in planets:
                nm = p.findtext("name") or ""
                m = re.search(r"([a-z])$", nm.strip()); let = m.group(1) if m and len(nm) > 1 and not nm[-2].isalpha() else None
                q = planet_of(p, stars, lum, let or nm)
                if q: out.append(q)
                else: skipped["no size or orbit"] += 1
            if out:
                h = {"name": name, **{k: up[k] for k in ("ra", "dec", "pc", "hip")}, "stars": stars, "L": sig(lum, 4), "planets": sorted(out, key=lambda q: q["a"]), "comp": companions}
                if node.tag == "binary":
                    a, _ = num(node, "semimajoraxis"); P, _ = num(node, "period"); e, _ = num(node, "eccentricity")
                    M = sum(s["m"] or 0 for s in stars) or 1
                    if a is None and P: a = (M * (P / 365.25) ** 2) ** (1 / 3)
                    if a and P is None: P = 365.25 * math.sqrt(a ** 3 / M)
                    if a and len(stars) == 2: h["pair"] = {"a": sig(a), "P": sig(P), "e": sig(e or 0, 3)}
                hosts.append(h)
        for c in node:
            if c.tag in ("star", "binary"):
                others = [s.findtext("name") for s in node.iter("star") if s not in list(c.iter("star"))] if node.tag != "system" else []
                sep = next((float(s.text) for s in node.findall("separation") if s.get("unit") == "AU" and s.text), None) or num(node, "semimajoraxis")[0] if node.tag == "binary" else None
                walk(c, up, companions + [{"n": o, "au": sig(sep, 3)} for o in others if o])

    for f in sorted(glob.glob(os.path.join(src, "systems", "*.xml"))):
        r = ET.parse(f).getroot()
        if r.findtext("name") == "Sun": continue
        pc, _ = num(r, "distance")
        if not pc or not r.findtext("rightascension"):
            skipped["no distance"] += len(list(r.iter("planet"))); continue
        hips = [m.group(1) for n in r.iter("name") for m in [re.match(r"HIP (\d+)$", n.text or "")] if m]
        walk(r, {"name": r.findtext("name"), "ra": round(sexa(r.findtext("rightascension"), True), 5), "dec": round(sexa(r.findtext("declination"), False), 5), "pc": sig(pc, 6), "hip": int(hips[0]) if hips else 0}, [])

    seen, shards = {}, [dict() for _ in range(SHARDS)]
    rows = []
    for h in sorted(hosts, key=lambda h: h["pc"]):
        n = notes["systems"].get(slug(h["name"]), {})
        h["name"] = n.get("name", h["name"])
        s = slug(h["name"])
        if s in seen: continue
        seen[s] = 1
        if "star" in n: h["stars"][0].update(n["star"])
        st = h["stars"][0]
        for p in h["planets"]:
            q = n.get("planets", {}).get(p["n"])
            if q:
                p.update({k: v for k, v in q.items() if k not in ("T0", "x")})
                if "x" in q: p["x"] = q["x"]
                if "T0" in q:
                    f0 = math.radians(90 - p["w"]); e = p["e"]
                    E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(f0 / 2), math.sqrt(1 + e) * math.cos(f0 / 2))
                    p["M0"] = round((math.degrees(E - e * math.sin(E)) + 360 * (EPOCH_JD - q["T0"]) / p["P"]) % 360, 2)
        if n.get("L"): h["L"] = n["L"]
        k = int(hashlib.md5(s.encode()).hexdigest()[:4], 16) % SHARDS
        body = {"stars": [{a: b for a, b in t.items() if b not in (None, "")} for t in h["stars"]], "L": h["L"], "planets": [{a: b for a, b in p.items() if b not in (None, "")} for p in h["planets"]]}
        for key in ("pair",):
            if h.get(key): body[key] = h[key]
        if h["comp"]: body["comp"] = [{a: b for a, b in c.items() if b} for c in h["comp"]][:4]
        for key in ("about", "src", "rev"):
            if n.get(key): body[key] = n[key]
        shards[k][s] = body
        amax = max(p["a"] * (1 + p["e"]) for p in h["planets"])
        rows.append([h["name"], h["ra"], h["dec"], h["pc"], st["t"] or 0, st["r"] or 0, len(h["planets"]), k, h["hip"], sig(amax, 3), n.get("rank", 0)])
    head = {"source": "Open Exoplanet Catalogue", "url": "https://github.com/OpenExoplanetCatalogue/open_exoplanet_catalogue",
            "license": "MIT, Copyright (C) 2012 Hanno Rein", "asOf": as_of, "epochJd": EPOCH_JD,
            "row": "name, right ascension, declination (J2000 degrees), parsecs, star temperature K, star radius (Sun = 1), planets, file, Hipparcos number or 0, widest orbit AU, fame", "systems": rows}
    os.makedirs(os.path.join(OUT, "systems"), exist_ok=True)
    dump = lambda p, d: open(p, "w").write(json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    dump(os.path.join(OUT, "systems.json"), head)
    for i, sh in enumerate(shards): dump(os.path.join(OUT, "systems", f"{i}.json"), sh)
    missing = [k for k in notes["systems"] if k not in seen and slug(notes["systems"][k].get("name", k)) not in seen]
    print(len(rows), "systems,", sum(r[6] for r in rows), "planets, as of", as_of, "| left out:", skipped, "| notes without a system:", missing)


main()
