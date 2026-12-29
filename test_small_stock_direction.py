"""small_stock_direction.py: the registered numbers are the document's, nothing
reads the future, delistings count, costs are charged, and the pass marks tell a
planted signal from noise. Synthetic prices only; no network."""
import gzip
import json
import math
import os
import re

import numpy as np
import pytest

import price_panel as pp
import small_stock_direction as m

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = pp.day_num("2016-04-01")


def calendar(n):
    out, d = [], FIRST
    while len(out) < n:
        if (d + 3) % 7 < 5:                       # 1970-01-01 was a Thursday
            out.append(d)
        d += 1
    return np.array(out, dtype=np.int64)


def series(c, o=None, h=None, l=None, v=300_000, days=None, sym="ABC", event=None, ends=False, rc=None):
    c = np.asarray(c, float)
    n = len(c)
    o = c if o is None else np.asarray(o, float)
    h = np.maximum(o, c) * 1.01 if h is None else np.asarray(h, float)
    l = np.minimum(o, c) * 0.99 if l is None else np.asarray(l, float)
    v = np.full(n, v, dtype=np.int64) if np.isscalar(v) else np.asarray(v, dtype=np.int64)
    return pp.Series(symbol=sym, mode="default", seg=0, part=0, asset_ids=[f"id-{sym}"], status="active", event=event, flags=[],
                     days=calendar(n) if days is None else days, o=o, h=h, l=l, c=c, v=v,
                     raw_close=c.copy() if rc is None else np.asarray(rc, float), event_ends_series=ends)


def walk(n, seed=0, vol=0.03, start=8.0):
    rng = np.random.default_rng(seed)
    c = start * np.exp(np.cumsum(vol * rng.standard_normal(n)))
    o = c * np.exp(0.01 * rng.standard_normal(n))
    return c, o


def table(s, last=None, mkt=None):
    return m.series_table(s, mkt if mkt is not None else {int(d): 0.5 for d in s.days}, int(s.last_day if last is None else last))


# ── the registration ────────────────────────────────────────────────────────
def test_constants_are_the_registered_ones():
    doc = open(os.path.join(HERE, m.PREREG), encoding="utf-8").read()
    tests = m.registered_tests()
    assert len(tests) == m.N_TESTS == 33 and "## Tests, 33 in all" in doc
    assert len({t["id"] for t in tests}) == 33
    assert abs(m.BAR - 0.05 / 33) < 1e-12 and "0.05 / 33 = 0.0015" in doc
    for text, ok in (
        ("Raw close at least $1. Trailing 20-day dollar volume between $0.5 million and $20 million. At least 80 earlier bars.",
         (m.SMALL_MIN_PRICE, m.SMALL_MIN_ADV, m.SMALL_MAX_ADV, m.MIN_BARS) == (1.0, 0.5e6, 20e6, 80)),
        ("Daily volatility over the 20 earlier days at least 1%", m.MIN_DAILY_VOL == 0.01),
        ("The day's move at least 5% either way, raw close at least $5, at least 500,000 shares that day.",
         (m.MOVER_MIN_MOVE, m.MOVER_MIN_PRICE, m.MOVER_MIN_SHARES) == (0.05, 5.0, 500_000)),
        ("Selection: decisions in 2018 to 2021. Holdout: 2022-01-01", m.SEL_YEARS == (2018, 2021) and m.HOLDOUT_FROM == "2022-01-01"),
        ("10,000 resamples of 20-session blocks", (m.RESAMPLES, m.BLOCK) == (10_000, 20)),
        ("150 trees, 15 leaves, learning rate 0.05, at least 2,000 rows a leaf, seed 7",
         (m.TREE_ROUNDS, m.TREES["num_leaves"], m.TREES["learning_rate"], m.TREES["min_data_in_leaf"], m.TREES["seed"]) == (150, 15, 0.05, 2000, 7)),
        ("known 10 sessions before January 1", m.EMBARGO_SESSIONS == 10),
        ("thinned to at most 500,000", m.MAX_TRAIN == 500_000),
        ("buy the 5% of names with the highest predicted chance (at least 5 names)", (m.TOP_SHARE, m.TOP_MIN) == (0.05, 5)),
        ("half the Abdi-Ranaldo spread over the last 60 days", m.SPREAD_DAYS == 60),
    ):
        assert text in doc, text
        assert ok, text


def test_the_gap_is_only_used_where_the_open_is_known():
    for t in m.registered_tests():
        assert ("G" in t["cols"]) == (t["target"] == "D2" and t["id"].startswith(("T8", "T10", "T11", "T12-logit", "T12-trees"))), t["id"]


@pytest.mark.parametrize("name,keep", [
    ("Nauticus Robotics, Inc. Common Stock", True), ("Fundamental Global Inc. Common Shares", True), ("Unity Software Inc.", True),
    ("Global Net Lease, Inc.", True), (None, True), ("", True), ("Banco Example S.A. American Depositary Shares", True),
    ("Defiance Daily Target 2X Long IONQ ETF", False), ("T-REX 2X Inverse Example", False), ("ProShares UltraPro", False),
    ("Example Acquisition Corp. Warrants", False), ("Example Acquisition Corp. Units", False), ("Example Corp 6.5% Notes due 2029", False),
    ("Example Bank Preferred Stock Series B", False), ("Example Closed End Fund", False)])
def test_funds_and_paper_are_not_stocks(name, keep):
    assert m.is_stock_name(name) is keep


# ── nothing reads the future ────────────────────────────────────────────────
def test_features_do_not_change_when_the_future_does():
    c, o = walk(200, 3)
    cut = 150
    c2, o2 = c.copy(), o.copy()
    c2[cut + 1:] *= 3.0
    o2[cut + 1:] *= 0.2
    vol = np.random.default_rng(1).integers(200_000, 900_000, 200)
    vol2 = vol.copy()
    vol2[cut + 1:] = 5
    a, b = table(series(c, o, v=vol)), table(series(c2, o2, v=vol2))
    day = calendar(200)[cut]
    ia, ib = a["day"] <= day, b["day"] <= day
    assert ia.sum() > 40
    np.testing.assert_array_equal(a["day"][ia], b["day"][ib])               # who is in the universe
    for k in [k for k in m.COLS if k != "G"] + ["cost", "S", "P"]:
        np.testing.assert_array_equal(a[k][ia], b[k][ib], err_msg=k)
    before = ia & (a["day"] < day)                                           # the gap may use the next open, nothing later
    np.testing.assert_array_equal(a["G"][before], b["G"][b["day"] < day])


def test_features_and_outcomes_by_hand():
    c, o = walk(120, 5)
    vol = np.random.default_rng(2).integers(200_000, 900_000, 120)
    s = series(c, o, v=vol)
    t = table(s)
    i = 100
    j = int(np.flatnonzero(t["day"] == s.days[i])[0])
    r = np.diff(np.log(c))                                                   # r[k] is the return of day k+1
    sd = r[i - 21:i - 1].std()
    assert t["F1"][j] == pytest.approx(r[i - 1] / sd, rel=1e-5)
    assert t["F2"][j] == pytest.approx(math.log(c[i] / c[i - 5]) / sd / math.sqrt(5), rel=1e-5)
    assert t["F3"][j] == pytest.approx(r[i - 1] / sd * math.log(vol[i] / vol[i - 20:i].mean()), rel=1e-4)
    assert t["F4"][j] == pytest.approx(r[i - 20:i].max(), rel=1e-5)
    assert t["F5"][j] == pytest.approx(2 * (c[i] - s.l[i]) / (s.h[i] - s.l[i]) - 1, abs=1e-5)
    on, intr = np.log(o[1:] / c[:-1]), np.log(c[1:] / o[1:])
    assert t["F6"][j] == pytest.approx((on[i - 20:i].mean() - intr[i - 20:i].mean()) / sd, rel=1e-4)
    assert t["F7"][j] == 0.5
    assert t["G"][j] == pytest.approx(math.log(o[i + 1] / c[i]) / sd, rel=1e-4)
    assert t["D1"][j] == pytest.approx(c[i + 1] / c[i] - 1, rel=1e-4)
    assert t["D2"][j] == pytest.approx(c[i + 1] / o[i + 1] - 1, abs=1e-6)
    assert t["W5"][j] == pytest.approx(c[i + 5] / o[i + 1] - 1, abs=1e-6)


def test_market_move_uses_earlier_days_for_its_scale():
    c, _ = walk(100, 9, vol=0.01, start=200)
    z = m.market_moves(series(c, sym="IWM"))
    r = np.diff(np.log(c))
    assert z[int(calendar(100)[60])] == pytest.approx(r[59] / r[39:59].std(), rel=1e-6)


# ── who is in ───────────────────────────────────────────────────────────────
def test_price_floor_uses_the_price_of_the_day_not_the_split_adjusted_one():
    c, o = walk(120, 5)
    assert table(series(c, o)) is not None
    assert table(series(c, o, rc=c / 20)) is None                            # really traded under $1: a later reverse split hides it
    assert table(series(c, o, v=1_000)) is None                              # too thin
    big = c * 5
    big[100:] *= 1.12                                                        # one 12% day
    t = table(series(big, v=50_000_000))
    assert t["S"].sum() == 0 and t["P"].sum() >= 1                           # too big for S, still a mover on a big day
    assert table(series(np.full(120, 10.0) + np.arange(120) * 1e-4)) is None  # a cash-like fund never moves 1% a day
    assert table(series(c[:60], o[:60])) is None                             # not enough history


def test_a_stock_that_stops_trading_counts_as_a_loss_and_a_buyout_does_not():
    c, o = walk(130, 5)
    c[-1] = c[-2]
    s = series(c, o)
    t = table(s, last=s.last_day + 60)
    assert t["day"][-1] == s.last_day and t["D1"][-1] == pytest.approx(-0.30)
    assert np.isnan(t["D2"][-1])                                             # there is no next open to buy
    assert t["W5"][-2] == pytest.approx(c[-1] / o[-1] * 0.70 - 1, rel=1e-5)
    live = table(s)
    assert np.isnan(live["D1"][-1]) and np.isnan(live["W5"][-2])             # still trading: unknown, not a loss
    bought = series(c, o, event={"kind": "merger", "date": pp.day_str(s.last_day)}, ends=True)
    assert table(bought, last=s.last_day + 60)["D1"][-1] == pytest.approx(0.0)


# ── money ───────────────────────────────────────────────────────────────────
def test_half_spread_recovers_a_known_bounce():
    rng = np.random.default_rng(4)
    n, half = 4000, 0.01
    mid = np.exp(np.cumsum(0.004 * rng.standard_normal((n, 40)).reshape(-1) / math.sqrt(40))).reshape(n, 40) * 10
    seen = mid * np.exp(half * rng.choice([-1, 1], size=mid.shape))
    s = series(seen[:, -1], seen[:, 0], seen.max(1), seen.min(1))
    est = m.half_spread(s)
    assert np.sqrt(np.mean(est[100:] ** 2)) == pytest.approx(half, rel=0.15)


def test_money_buys_the_top_names_and_pays_both_sides():
    D, N = 80, 100
    day = np.repeat(np.arange(D), N)
    p = np.tile(np.arange(N) / N, D)
    r = np.where(p >= 0.95, 0.05, 0.01) + np.repeat(np.linspace(-1e-4, 1e-4, D), N)
    r[::N] = np.nan                                                          # unknown outcomes are left out, not zero
    a = m.money(day, p, r, np.full(len(day), 0.004), np.ones(len(day), bool))
    assert a["names_a_day"] == 5 and a["days"] == D
    assert a["gross_pct"] == pytest.approx(5.0, abs=0.2) and a["net_pct"] == pytest.approx(a["gross_pct"] - 0.8, abs=1e-3)
    assert a["round_trip_cost_pct"] == pytest.approx(0.8, abs=1e-6)
    short = m.money(day, p, r, np.full(len(day), 0.004), np.ones(len(day), bool), top=False)
    assert short["gross_pct"] == pytest.approx(-1.0, abs=0.05) and short["net_pct"] < short["gross_pct"]
    assert m.money(day[:N * 10], p[:N * 10], r[:N * 10], np.zeros(N * 10), np.ones(N * 10, bool)) is None   # ten days are not a record


def test_whole_days_are_resampled_so_stocks_moving_together_count_once():
    """The same day-level luck, copied to 1 or to 500 names, must look equally unsure."""
    x = np.random.default_rng(3).standard_normal(400) - 0.05
    one, many = m.block_p(x, np.ones(400), below=True), m.block_p(x * 500, np.full(400, 500.0), below=True)
    assert one[0] == many[0] and one[1] == pytest.approx(many[1])
    assert m.block_p(np.full(400, -1.0), np.ones(400), below=True)[0] == pytest.approx(1 / 10_001)
    assert m.block_p(np.full(400, 1.0), np.ones(400), below=True)[0] == 1.0


# ── models and the pass marks ───────────────────────────────────────────────
def test_logit_finds_planted_weights():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40_000, 2)) * [1, 5] + [0, 3]
    y = (rng.random(40_000) < 1 / (1 + np.exp(-(0.2 + 0.7 * X[:, 0])))).astype(float)
    w, mu, sd = m.fit_logit(X, y)
    assert w[1] == pytest.approx(0.7, abs=0.05) and abs(w[2]) < 0.05
    assert m.predict_logit((w, mu, sd), X).mean() == pytest.approx(y.mean(), abs=1e-3)


def rows_with(signal, D=2700, N=60, seed=1):
    rng = np.random.default_rng(seed)
    days = calendar(D)
    n = D * N
    rows = {c: rng.standard_normal(n).astype(np.float32) for c in m.COLS}
    rows.update(day=np.repeat(days, N).astype(np.int32), cost=np.full(n, 0.002, np.float32), S=np.ones(n, bool), P=np.ones(n, bool))
    noise = 0.03 * rng.standard_normal(n) + np.repeat(0.01 * rng.standard_normal(D), N)
    for t in m.TARGETS:
        rows[t] = (signal * rows["F1"] + noise).astype(np.float32)
    return rows, days


def one(tests, tid):
    return next(t for t in tests if t["id"] == tid)


def test_a_planted_signal_passes_both_marks_and_noise_passes_neither():
    pick = [t for t in m.registered_tests() if t["id"] in ("T1-D2", "T2-D2")]
    rows, days = rows_with(0.004)
    got = m.evaluate(rows, days, pick)
    hit, miss = one(got, "T1-D2"), one(got, "T2-D2")
    assert hit["predicts"] and hit["pays"] and hit["holdout"]["p"] < m.BAR and hit["holdout"]["d_brier_e4"] < 0
    assert not miss["predicts"] and not miss["pays"]
    assert m.verdict(got)[0] == "PREDICTS_AND_PAYS_PROVISIONAL"
    assert set(hit["by_year_e4"]) == {str(y) for y in range(2022, 2027)}
    rows["cost"][:] = 0.02                                                   # the same signal, dearer stocks
    dear = m.evaluate(rows, days, pick)
    assert one(dear, "T1-D2")["predicts"] and not one(dear, "T1-D2")["pays"]
    assert m.verdict(dear)[0] == "PREDICTS_BUT_DOES_NOT_PAY"


def test_a_signal_that_dies_before_the_holdout_or_starts_in_it_does_not_pass():
    pick = [t for t in m.registered_tests() if t["id"] == "T1-D2"]
    rows, days = rows_with(0.004)
    noise, _ = rows_with(0.0, seed=2)
    hold = rows["day"] >= pp.day_num(m.HOLDOUT_FROM)
    dies = {**rows, "D2": np.where(hold, noise["D2"], rows["D2"])}
    assert not m.evaluate(dies, days, pick)[0]["predicts"]
    starts = {**rows, "D2": np.where(hold, rows["D2"], noise["D2"])}
    got = m.evaluate(starts, days, pick)[0]
    if got["predicts"]:                                                      # only allowed if the selection years agree
        assert got["selection"]["d_brier_e4"] < 0


def test_training_never_sees_the_year_it_predicts(monkeypatch):
    seen = []
    real = m.fit_predict

    def spy(model, X, y, Xt):
        seen.append((float(X[:, 0].max()), float(Xt[:, 0].min())))
        return real(model, X, y, Xt)
    monkeypatch.setattr(m, "fit_predict", spy)
    rows, days = rows_with(0.0, N=10)
    pos = np.searchsorted(days, rows["day"])
    rows["F2"] = pos.astype(np.float32)                                      # the session number as a "signal"
    rows["S"] = np.ones(len(pos), bool)
    m.evaluate(rows, days, [t for t in m.registered_tests() if t["id"] == "T9-F2-W5"])
    pairs = [(a, b) for a, b in seen if b > 100]
    assert len(pairs) >= 8
    for last_train, first_test in pairs:
        assert first_test - last_train >= m.EMBARGO_SESSIONS + 5


def test_verdicts():
    def t(target, predicts=False, pays=False, ref=("price",)):
        return {"id": "x", "target": target, "predicts": predicts, "pays": pays, "ref": ref}
    assert m.verdict([t("D1"), t("D2")])[0] == "NOTHING_PREDICTS"
    assert m.verdict([t("D1", True, ref=None), t("D2")])[0] == "TRAITS_ONLY"
    assert m.verdict([t("D1", True), t("D2")])[0] == "BOUNCE_ONLY"
    assert m.verdict([t("D1", True), t("D2", True)])[0] == "PREDICTS_BUT_DOES_NOT_PAY"
    assert m.verdict([t("D2", True, True)])[0] == "PREDICTS_AND_PAYS_PROVISIONAL"


# ── end to end over a panel on disk ─────────────────────────────────────────
def write_panel(root, all_series, as_of):
    d = os.path.join(root, "b20261228")
    os.makedirs(os.path.join(d, "bars"))
    lines = []
    for s in all_series:
        q = lambda x: np.round(np.asarray(x) * 10_000).astype(np.int64)  # noqa: E731
        c = q(s.c)
        lines.append({"s": s.symbol, "mode": "default", "seg": 0, "seg_start": pp.day_str(s.first_day), "seg_end": pp.day_str(s.last_day),
                      "ids": s.asset_ids, "st": s.status, "ev": s.event, "flags": [], "d0": pp.day_str(s.first_day), "n": len(c), "k": 4,
                      "dd": np.diff(s.days, prepend=s.days[0]).tolist(), "c": np.diff(c, prepend=0).tolist(), "o": (q(s.o) - c).tolist(),
                      "h": (q(s.h) - c).tolist(), "l": (q(s.l) - c).tolist(), "v": s.v.tolist(), "f": [[0, 1.0]]})
    with gzip.open(os.path.join(d, "bars", "b00000.jsonl.gz"), "wt") as fh:
        fh.write("\n".join(json.dumps(x) for x in lines) + "\n")
    json.dump({"as_of": as_of}, open(os.path.join(d, "manifest.json"), "w"))
    json.dump({"build_id": "b20261228", "completed_at": "x"}, open(os.path.join(root, "current.json"), "w"))


def test_run_end_to_end_writes_statistics_only(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "MIN_NAMES_A_DAY", 10)
    monkeypatch.setattr(m, "MIN_DELISTED", 1)
    n = 2700
    made = [series(*walk(n, 99, 0.01, 200), sym="IWM")]
    for i in range(30):
        c, o = walk(n, i, 0.02)
        c, o = np.clip(c, 2, 60), np.clip(o, 2, 60)
        if i == 3:                                                           # delisted in 2023
            c, o = c[:1800], o[:1800]
        made.append(series(c, o, sym=f"ZQ{chr(65 + i % 26)}{chr(65 + i // 26)}"))
    root, out = str(tmp_path / "panel"), str(tmp_path / "out")
    write_panel(root, made, pp.day_str(made[0].last_day))
    names = {s.asset_ids[0]: "Example Common Stock" for s in made}
    names["id-ZQAA"], names["id-ZQBA"] = "Example 2X Long ETF", ""
    pick = [t for t in m.registered_tests() if t["id"] in ("T0-D1", "T1-D2", "T9-F1-W5")]
    res = m.run(root, out, names, tests=pick)
    assert res["status"] == "ok", res
    raw = open(os.path.join(out, "latest.json"), encoding="utf-8").read()
    got = json.loads(raw)
    assert got["series"]["removed_by_name"] == 1 and got["series"]["delisted_used"] == 1
    assert got["preregistration"] == m.PREREG and got["build_id"] == "b20261228" and len(got["tests"]) == 3
    assert got["universes"]["S"]["rows"] > 10_000
    assert not re.search(r"ZQ[A-Z]{2}|IWM", raw)                             # no ticker leaves the server
    json.dumps(got, allow_nan=False)                                         # a NaN would break the page's JSON
    assert got["study_code"] == m.code_hash()
    card = m.summary(os.path.join(out, "latest.json"))
    assert (card["n_tests"], len(card["tests"]), card["verdict"]) == (3, 3, got["verdict"])
    assert card["tests"][1]["net_pct"] == one(got["tests"], "T1-D2")["money"]["holdout"]["net_pct"]
    # the same panel under the real floors is refused before any statistic
    monkeypatch.undo()
    r = m.run(root, str(tmp_path / "o2"), names, tests=pick)
    assert r["status"] == "insufficient" and "delisted" in r["reason"] and not os.path.exists(tmp_path / "o2")


def test_unfit_inputs_and_an_absent_or_broken_result(tmp_path):
    rows = {"S": np.ones(1000, bool), "day": np.repeat(pp.day_num("2023-01-03") + np.arange(5), 200)}
    st = {"used": 1000, "name_unknown": 10, "delisted_used": 400}
    assert m.unfit(rows, st) is None
    assert "no name" in m.unfit(rows, {**st, "name_unknown": 400})
    assert "delisted" in m.unfit(rows, {**st, "delisted_used": 3})
    assert "a day" in m.unfit({**rows, "S": np.arange(1000) % 5 == 0}, st)
    assert m.summary(str(tmp_path / "none.json")) is None
    (tmp_path / "bad.json").write_text('{"verdict": 1}')
    assert m.summary(str(tmp_path / "bad.json")) is None


def test_missing_inputs_stop_the_run_and_never_guess(tmp_path, monkeypatch):
    assert m.run(str(tmp_path), str(tmp_path / "o"))["status"] == "skipped"
    root = str(tmp_path / "p")
    c, o = walk(200, 1)
    write_panel(root, [series(c, o)], "2017-01-10")
    assert "IWM" in m.run(root, str(tmp_path / "o"), {})["reason"]
    root2 = str(tmp_path / "p2")
    write_panel(root2, [series(c, o, sym="IWM"), series(c, o)], "2017-01-10")

    def boom():
        raise OSError("down")
    monkeypatch.setattr(m, "fetch_names", boom)
    r = m.run(root2, str(tmp_path / "o"))
    assert r["status"] == "insufficient" and "names" in r["reason"]          # otherwise funds would be tested as stocks
    assert not os.path.exists(tmp_path / "o" / "latest.json")
