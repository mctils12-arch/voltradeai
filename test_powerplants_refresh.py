"""scripts/powerplants_refresh.py: edition discovery, the not-yet-published trap, the verified top 100. No network."""
import importlib.util
import io
import json
import os
import zipfile

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("powerplants_refresh", os.path.join(ROOT, "scripts", "powerplants_refresh.py"))
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


def _zip(name="a.txt"):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, "x")
    return b.getvalue()


def test_annual_editions_newest_first_without_the_early_release():
    html = '<a href="archive/xls/eia8602024.zip"> <a href="xls/eia8602025.zip"> <a href="xls/eia8602026ER.zip">'
    assert pr.annual_editions(html) == [
        (2025, "https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip"),
        (2024, "https://www.eia.gov/electricity/data/eia860/archive/xls/eia8602024.zip")]


def test_monthly_editions_order_across_a_year_end():
    html = ''.join(f'<a href="/electricity/data/eia860m/xls/{m}_generator{y}.xlsx">'
                   for m, y in (("december", 2026), ("january", 2027), ("november", 2026)))
    assert [e for e, _ in pr.monthly_editions(html)] == [(2027, 1), (2026, 12), (2026, 11)]
    assert pr.month_end(2027, 2) == "2027-02-28"


def test_a_listed_but_unpublished_edition_is_skipped(tmp_path):
    real = _zip()
    pages = {"dec": b"<html>not here yet</html>", "nov": real}
    ed, path = pr.newest_real([((2026, 12), "dec"), ((2026, 11), "nov")], str(tmp_path), ".xlsx", get=pages.__getitem__)
    assert ed == (2026, 11) and open(path, "rb").read() == real


def test_no_real_edition_fails_loudly(tmp_path):
    with pytest.raises(RuntimeError, match="listed but not published yet"):
        pr.newest_real([(2025, "u")], str(tmp_path), ".zip", get=lambda u: b"")
    with pytest.raises(RuntimeError, match="none listed"):
        pr.newest_real([], str(tmp_path), ".zip")


def test_unverified_giants_are_held_back_until_the_top_is_all_verified():
    row = lambda n, mw, v: [n, mw, "wind", "", 0, 0, v]
    plants, held = pr.hold_unverified_top([row("a", 90, 1), row("new", 100, 0), row("b", 80, 1), row("also new", 85, 0), row("small", 5, 0)], top=2)
    assert [p[0] for p in plants] == ["a", "b", "small"]
    assert sorted(p[0] for p in held) == ["also new", "new"]


def test_a_plant_is_closed_only_when_nothing_there_still_runs():
    operating = [(1, "Natural Gas Steam Turbine"), (3, "Batteries")]
    retired = [(1, "Conventional Steam Coal"), (2, "Conventional Steam Coal"), (3, "Conventional Steam Coal"), (4, "Batteries")]
    assert pr.closed_plants(operating, retired) == {2, 3}


def test_the_built_layer_has_no_known_closed_plant():
    names = {p[0] for p in json.load(open(os.path.join(ROOT, pr.OUT_REL), encoding="utf-8"))["plants"]}
    assert not names & {"G G Allen", "FirstEnergy W H Sammis", "Homer City Generating Station", "Indian Point 2", "Indian Point 3"}


def test_the_dataset_is_scheduled_with_this_builder():
    reg = json.load(open(os.path.join(ROOT, "datacore", "datasets.json"), encoding="utf-8"))
    row = next(d for d in reg["datasets"] if d["id"] == "powerplants")
    assert row["builder"] == pr.BUILDER and row["rebuild_every_h"] == 720 and "builder_note" not in row


def test_monthly_generators_reads_codes_and_refuses_a_changed_sheet(tmp_path):
    import openpyxl
    import pytest

    def sheet(rows):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Operating"
        for r in [["note"], ["Plant ID", "Technology"], *rows]:
            ws.append(r)
        path = str(tmp_path / "m.xlsx")
        wb.save(path)
        return path

    rows = [[3, "Coal"], ["7", None], [None, None], ["NOTES: capacity from ...", None]]
    assert list(pr.monthly_generators(sheet(rows), "Operating")) == [(3, "Coal"), (7, "")]
    with pytest.raises(SystemExit):
        list(pr.monthly_generators(sheet([[f"P-{i}", "Coal"] for i in range(20)]), "Operating"))
