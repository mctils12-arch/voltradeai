"""glm_lightning.py: CF unpacking of GOES GLM L2 LCFA flash fields (h5py).

Builds a tiny HDF5 file shaped like a real GLM-L2-LCFA file (attributes copied
from OR_GLM-L2-LCFA_G19_s20263500800000..., read 2026-12-16) and checks the
decoder applies _Unsigned before scale/offset, maps _FillValue to null, and
anchors times on the offset variable's units string.
"""
import json
import subprocess
import sys

import pytest

h5py = pytest.importorskip("h5py")
np = pytest.importorskip("numpy")

import glm_lightning as g  # noqa: E402


def _make(path, n_bad_fill=True):
    with h5py.File(path, "w") as f:
        f.attrs["platform_ID"] = "G19"
        f.attrs["orbital_slot"] = "GOES-East"
        f.attrs["time_coverage_start"] = "2026-12-16T08:00:00.0Z"
        f.attrs["time_coverage_end"] = "2026-12-16T08:00:20.0Z"
        f.create_dataset("flash_lat", data=np.array([30.5, -10.25, 95.0], dtype="f4"))
        f.create_dataset("flash_lon", data=np.array([-90.0, -60.0, -50.0], dtype="f4"))
        # unsigned int16 stored signed: 60000 -> -5536 as int16
        t = f.create_dataset("flash_time_offset_of_first_event", data=np.array([13107, -5536, 0], dtype="i2"))
        t.attrs["scale_factor"] = np.array([0.00038148], dtype="f4")
        t.attrs["add_offset"] = np.array([-5.0], dtype="f4")
        t.attrs["_Unsigned"] = "true"
        t.attrs["units"] = "seconds since 2026-12-16 08:00:00.000"
        e = f.create_dataset("flash_energy", data=np.array([100, -1, 7], dtype="i2"))
        e.attrs["_FillValue"] = np.array([-1], dtype="i2")
        e.attrs["scale_factor"] = np.array([9.99996e-16], dtype="f4")
        e.attrs["add_offset"] = np.array([2.8515e-16], dtype="f4")
        e.attrs["_Unsigned"] = "true"
        a = f.create_dataset("flash_area", data=np.array([3000, 10, 1], dtype="i2"))
        a.attrs["_FillValue"] = np.array([-1], dtype="i2")
        a.attrs["scale_factor"] = np.array([152601.86], dtype="f4")
        a.attrs["add_offset"] = np.array([0.0], dtype="f4")
        a.attrs["_Unsigned"] = "true"
        q = f.create_dataset("flash_quality_flag", data=np.array([0, 3, 0], dtype="i2"))
        q.attrs["_Unsigned"] = "true"
        f.create_dataset("nominal_satellite_subpoint_lon", data=np.float32(-75.2))
        f.create_dataset("lat_field_of_view_bounds", data=np.array([57.6, -57.6], dtype="f4"))
        f.create_dataset("lon_field_of_view_bounds", data=np.array([-139.4, -11.0], dtype="f4"))


def test_unpack_and_times(tmp_path):
    p = tmp_path / "OR_GLM-L2-LCFA_G19_s20263500800000_e20263500800200_c20263500800220.nc"
    _make(str(p))
    meta, rows = g.decode_file(str(p), 19)
    assert meta["error"] is None and meta["slot"] == "GOES-East"
    assert meta["sub_lon"] == pytest.approx(-75.2, abs=1e-4)
    assert meta["fov"] == pytest.approx([-139.4, -57.6, -11.0, 57.6], abs=1e-4)
    assert len(rows) == 2, "the out-of-range latitude row is dropped, never clamped"
    t0 = g.offset_epoch_ms("seconds since 2026-12-16 08:00:00.000", None)
    # 13107 * 0.00038148 - 5 = 0.0001 s; unsigned 60000 * 0.00038148 - 5 = 17.889 s
    assert rows[0][0] == t0 + 0
    assert rows[1][0] == t0 + round((60000 * 0.00038148 - 5) * 1000)
    assert rows[0][1:3] == [30.5, -90.0]
    assert rows[0][3] == pytest.approx(100 * 0.99999 + 0.285, abs=0.05)  # fJ
    assert rows[1][3] is None, "_FillValue energy is null, not zero"
    assert rows[0][4] == pytest.approx(3000 * 152601.86 / 1e6, abs=0.1)  # km2
    assert rows[1][5] == 3 and rows[0][6] == 19


def test_epoch_falls_back_to_product_time():
    assert g.offset_epoch_ms(None, 850680000.0) == g.J2000_UTC_MS + 850680000000
    assert g.offset_epoch_ms("garbage", None) is None


def test_cli_reports_unreadable_files_without_guessing(tmp_path):
    p = tmp_path / "OR_GLM-L2-LCFA_G18_s20263500800000_e20263500800200_c20263500800223.nc"
    _make(str(p))
    out = subprocess.run([sys.executable, "glm_lightning.py", str(p), str(tmp_path / "missing.nc")],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    assert [f["error"] is None for f in d["files"]] == [True, False]
    assert {r[6] for r in d["flashes"]} == {18}
