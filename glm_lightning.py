#!/usr/bin/env python3
"""glm_lightning.py — decode GOES GLM L2 LCFA flash lists (display-only).

Called by server/glmLightning.ts (the /data `lightning` layer) as
    python3 glm_lightning.py FILE.nc [FILE.nc ...]
and prints ONE JSON object on stdout:
    {"files": [{"file", "platform", "slot", "start", "end", "flashes": n,
                "error": null|str}], "flashes": [[t_ms, lat, lon, energy_fJ,
                area_km2, qf, sat], ...]}

GLM L2 files are netCDF-4 (HDF5). They are read with h5py, so the CF
packing is applied here by hand, exactly as the file's attributes state it:
`_Unsigned = "true"` int16 fields are reinterpreted as uint16 BEFORE
scale_factor / add_offset, and `_FillValue` rows become null. Times are
`product_time` (seconds since 2000-01-01 12:00:00 UTC, the J2000 epoch used by
GOES-R) plus `flash_time_offset_of_first_event`, cross-checked against the
offset variable's own units string. Nothing is inferred: a file that cannot be
read is reported with its error and contributes no flashes.

Boundary: no imports from trading logic (bot_engine / ml / system_config).
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone

J2000_UTC_MS = int(datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _attr(ds, name, default=None):
    v = ds.attrs.get(name, default)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if hasattr(v, "shape") and getattr(v, "shape", None) == (1,):
        return v[0].item() if hasattr(v[0], "item") else v[0]
    if hasattr(v, "item") and getattr(v, "shape", None) == ():
        return v.item()
    return v


def unpack(ds):
    """CF-unpack an h5py dataset -> list[float|None] (handles _Unsigned, _FillValue, scale/offset)."""
    import numpy as np

    raw = ds[()]
    arr = np.atleast_1d(np.asarray(raw))
    fill = ds.attrs.get("_FillValue")
    fill_v = None if fill is None else np.asarray(fill).ravel()[0]
    is_fill = (arr == fill_v) if fill_v is not None else np.zeros(arr.shape, dtype=bool)
    if str(_attr(ds, "_Unsigned", "")).lower() == "true" and arr.dtype.kind == "i":
        arr = arr.view(arr.dtype.str.replace("i", "u"))
    out = arr.astype("float64")
    sf = ds.attrs.get("scale_factor")
    ao = ds.attrs.get("add_offset")
    if sf is not None:
        out = out * float(np.asarray(sf).ravel()[0])
    if ao is not None:
        out = out + float(np.asarray(ao).ravel()[0])
    return [None if f else float(v) for v, f in zip(out.tolist(), is_fill.tolist())]


_UNITS_RE = re.compile(r"seconds since (\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2}(?:\.\d+)?)")


def offset_epoch_ms(units: str | None, product_time_s: float | None) -> int | None:
    """The epoch the flash time offsets count from. The variable's units string
    ("seconds since 2026-12-16 08:00:00.000") is authoritative; product_time is
    the fallback when the string does not parse."""
    if units:
        m = _UNITS_RE.search(units)
        if m:
            day, clock = m.group(1), m.group(2)
            if "." not in clock:
                clock += ".000"
            dt = datetime.strptime(f"{day} {clock[:12]}", "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
    if product_time_s is not None:
        return J2000_UTC_MS + int(round(product_time_s * 1000))
    return None


def decode_file(path: str, sat_code: int):
    import h5py

    meta = {"file": path.rsplit("/", 1)[-1], "platform": None, "slot": None, "start": None, "end": None,
            "sub_lon": None, "fov": None, "flashes": 0, "error": None}
    rows = []
    try:
        with h5py.File(path, "r") as f:
            meta["platform"] = _attr(f, "platform_ID")
            meta["slot"] = _attr(f, "orbital_slot")
            meta["start"] = _attr(f, "time_coverage_start")
            meta["end"] = _attr(f, "time_coverage_end")
            if "nominal_satellite_subpoint_lon" in f:
                sl = unpack(f["nominal_satellite_subpoint_lon"])
                meta["sub_lon"] = sl[0] if sl else None
            if "lat_field_of_view_bounds" in f and "lon_field_of_view_bounds" in f:
                la_b = unpack(f["lat_field_of_view_bounds"])
                lo_b = unpack(f["lon_field_of_view_bounds"])
                if None not in la_b and None not in lo_b and len(la_b) == 2 and len(lo_b) == 2:
                    # [west, south, east, north] as the file publishes it (east/west may exceed +-180)
                    meta["fov"] = [min(lo_b), min(la_b), max(lo_b), max(la_b)]
            if "flash_lat" not in f:
                meta["error"] = "no flash_lat variable"
                return meta, rows
            lat = unpack(f["flash_lat"])
            lon = unpack(f["flash_lon"])
            toff_ds = f["flash_time_offset_of_first_event"]
            toff = unpack(toff_ds)
            pt = None
            if "product_time" in f:
                pt_v = unpack(f["product_time"])
                pt = pt_v[0] if pt_v else None
            epoch = offset_epoch_ms(_attr(toff_ds, "units"), pt)
            energy = unpack(f["flash_energy"]) if "flash_energy" in f else [None] * len(lat)
            area = unpack(f["flash_area"]) if "flash_area" in f else [None] * len(lat)
            qf = unpack(f["flash_quality_flag"]) if "flash_quality_flag" in f else [None] * len(lat)
            for i in range(len(lat)):
                la, lo, to = lat[i], lon[i], toff[i]
                if la is None or lo is None or to is None or epoch is None:
                    continue
                if not (-90 <= la <= 90 and -180 <= lo <= 180):
                    continue
                e = energy[i]
                a = area[i]
                rows.append([
                    epoch + int(round(to * 1000)),
                    round(la, 4), round(lo, 4),
                    None if e is None else round(e * 1e15, 2),   # J -> femtojoules
                    None if a is None else round(a / 1e6, 1),    # m2 -> km2
                    None if qf[i] is None else int(qf[i]),
                    sat_code,
                ])
            meta["flashes"] = len(rows)
    except Exception as exc:  # report, never guess: the file contributes nothing
        meta["error"] = f"{type(exc).__name__}: {exc}"
        rows = []
    return meta, rows


def sat_code_of(path: str) -> int:
    m = re.search(r"_G(\d{2})_", path)
    return int(m.group(1)) if m else 0


def main(argv: list[str]) -> int:
    files, flashes = [], []
    for p in argv:
        meta, rows = decode_file(p, sat_code_of(p))
        files.append(meta)
        flashes.extend(rows)
    sys.stdout.write(json.dumps({"files": files, "flashes": flashes}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
