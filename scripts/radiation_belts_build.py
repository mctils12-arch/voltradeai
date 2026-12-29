#!/usr/bin/env python3
"""radiation_belts_build.py - bakes the trapped-radiation field the space
radiation cloud draws (client/src/lib/beltCloud/beltField.json).

WHAT IT IS: NASA's AE-8 (electrons) and AP-8 (protons) trapped-particle
models, solar-maximum versions, read on a small grid: distance from the
magnetic centre (1 to 9 Earth radii, log spaced) by |sin(magnetic latitude)|.
AE-8/AP-8 are US government work (NASA GSFC / NSSDC: Vette 1991, NSSDC 91-24;
Sawyer and Vette 1976, NSSDC 76-06), free to use commercially. The Python
reader is `aep8` (BSD-3-Clause), needed only to run this script: it is not a
dependency of the site.

WHAT IT IS NOT: a measurement. AE-8/AP-8 are long-run averages of 1960s and
70s satellite data. The live half (how full the outer belt is today) is NOAA's
GOES reading, applied in the browser (beltModel.ts).

GEOMETRY: a tilted, off-centre magnetic dipole worked out here from the first
eight IGRF-14 coefficients (public; moved to EPOCH with their published
yearly change). The offset is what brings the inner belt down over the South
Atlantic.

  python3 -m pip install aep8 && python3 scripts/radiation_belts_build.py [--check]
"""
import base64
import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "client/src/lib/beltCloud/beltField.json"
EPOCH = 2027.0
# IGRF-14 (doi 10.5281/zenodo.14012302): value at 2025.0, value at 2030.0, nT
IGRF14 = {
    "g10": (-29350.0, -29287.0), "g11": (-1410.3, -1360.3), "h11": (4545.5, 4438.0),
    "g20": (-2556.2, -2612.2), "g21": (2950.9, 2924.4), "h21": (-3133.6, -3270.1),
    "g22": (1648.7, 1607.2), "h22": (-814.2, -869.7),
}
NR, NS, R_MAX = 96, 48, 9.0
# what 0 and 255 mean, log10 of particles per cm2 per s (all directions)
ELECTRON = {"mev": 2.0, "lo": 2.0, "hi": 6.0}
PROTON = {"mev": 10.0, "lo": 1.5, "hi": 5.6}


def dipole(epoch=EPOCH):
    """Unit vector to the magnetic north pole and the offset of the centre
    (Earth radii), geographic axes x=0E, y=90E, z=north. Fraser-Smith 1987."""
    f = (epoch - 2025.0) / 5.0
    c = {k: a + (b - a) * f for k, (a, b) in IGRF14.items()}
    g10, g11, h11, g20, g21, h21, g22, h22 = (c[k] for k in ("g10", "g11", "h11", "g20", "g21", "h21", "g22", "h22"))
    b0 = math.sqrt(g10**2 + g11**2 + h11**2)
    pole = [-g11 / b0, -h11 / b0, -g10 / b0]
    s3 = math.sqrt(3)
    l0 = 2 * g10 * g20 + s3 * (g11 * g21 + h11 * h21)
    l1 = -g11 * g20 + s3 * (g10 * g21 + g11 * g22 + h11 * h22)
    l2 = -h11 * g20 + s3 * (g10 * h21 - h11 * g22 + g11 * h22)
    e = (l0 * g10 + l1 * g11 + l2 * h11) / (4 * b0**2)
    centre = [(l1 - g11 * e) / (3 * b0**2), (l2 - h11 * e) / (3 * b0**2), (l0 - g10 * e) / (3 * b0**2)]
    return pole, centre


def shell(r, s):
    """McIlwain L and B/B0 of a dipole at distance r and |sin(latitude)| s."""
    import numpy as np
    c2 = np.maximum(1e-9, 1 - s**2)
    return r / c2, np.sqrt(1 + 3 * s**2) / c2**3


def build():
    import aep8
    import astropy.units as u
    import numpy as np
    r = np.exp(np.linspace(0, math.log(R_MAX), NR))[None, :]
    s = np.linspace(0, 1, NS)[:, None]
    L, bb0 = shell(r * np.ones_like(s), s * np.ones_like(r))
    ok = (L < 11.5) & (bb0 < 900)

    def layer(kind, cfg):
        fx = aep8.model(kind, "max").integral_flux_for_geomagnetic_coordinates(
            np.where(ok, L, 1.2), np.where(ok, bb0, 1.0), cfg["mev"] * u.MeV).value
        lg = np.log10(np.maximum(1e-6, np.where(ok, fx, 0)))
        return np.clip(np.rint((lg - cfg["lo"]) / (cfg["hi"] - cfg["lo"]) * 255), 0, 255).astype(np.uint8)

    e, p = layer("e", ELECTRON), layer("p", PROTON)
    geo = float(aep8.model("e", "max").integral_flux_for_geomagnetic_coordinates(6.73, 1.0, 2.0 * u.MeV).value)
    pole, centre = dipole()
    rnd = lambda v: [round(x, 6) for x in v]
    return {
        "_doc": "Baked by scripts/radiation_belts_build.py from NASA AE-8/AP-8 (solar maximum) and IGRF-14. Regenerate, never hand-edit. A long-run average model, not a measurement.",
        "epoch": EPOCH, "nr": NR, "ns": NS, "rMax": R_MAX,
        "pole": rnd(pole), "centre": rnd(centre),
        "electron": ELECTRON, "proton": PROTON,
        # the model's own >2 MeV electron flux where NOAA's GOES satellites sit (L about 6.7),
        # per cm2 per s per steradian, the unit GOES reports in
        "geoElectronPerSr": round(geo / (4 * math.pi), 1),
        "e": base64.b64encode(e.tobytes()).decode(), "p": base64.b64encode(p.tobytes()).decode(),
    }


if __name__ == "__main__":
    doc = json.dumps(build(), indent=1) + "\n"
    if "--check" in sys.argv:
        same = OUT.read_text() == doc
        print("up to date" if same else "DIFFERS from the committed file")
        sys.exit(0 if same else 1)
    OUT.write_text(doc)
    print(f"wrote {OUT} ({len(doc)} bytes)")
