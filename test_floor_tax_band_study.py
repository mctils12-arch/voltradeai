"""Tests for scripts/floor_tax_band_study.py (research/floor_tax_band_study_2026-12-22.md)."""
import os
import random
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import floor_tax_band_study as tb  # noqa: E402
import reaction_speed_study as rs  # noqa: E402


def _series(n=900, seed=11, vol=0.012):
    rng = random.Random(seed)
    r = [rng.gauss(0.0004, vol * (2.5 if 300 < i < 380 else 1.0)) for i in range(n)]
    rf = [0.0001] * n
    d0 = date(2014, 1, 2)
    days, k = [], 0
    while len(days) < n:
        d = d0 + timedelta(days=k)
        k += 1
        if d.weekday() < 5:
            days.append(d.isoformat())
    return days, r, rf


def _v1(r):
    return lambda i, _dd: rs.rule(rs.sample_sigma(r, i))


def test_live_band_reproduces_the_live_simulator_exactly():
    days, r, rf = _series()
    mine = tb.simulate_tax_band(days, r, rf, _v1(r), tb.SELL_BANDS["V1_live"], resets=(0, 400))
    assert mine == rs.simulate(r, rf, _v1(r))


def test_decision_book_matches_the_measurement_ledger():
    days, r, rf = _series()
    for method in ("fifo", "hifo"):
        rets, ws = tb.simulate_tax_band(days, r, rf, _v1(r), 0.25, lot_method=method)
        book = tb.DecisionBook(method)
        for i in range(len(r)):
            book.step(days[i], ws[i], r[i], rets[i], i + 1 == len(r) or days[i + 1][:4] != days[i][:4])
        res = rs.after_tax(days, r, rets, ws, method)
        assert abs(book.W - res["wealth_after_tax"]) < 1e-4


def test_wider_band_only_ever_holds_more_exposure_on_a_cut_and_trades_less():
    days, r, rf = _series()
    _, w_live = rs.simulate(r, rf, _v1(r))
    _, w_t = tb.simulate_tax_band(days, r, rf, _v1(r), 0.40)
    changes = lambda ws: sum(1 for k in range(1, len(ws)) if ws[k] != ws[k - 1])  # noqa: E731
    assert changes(w_t) <= changes(w_live)
    assert w_t != w_live                    # the band binds somewhere on this path


def test_st_gain_if_counts_only_short_term_lots_and_only_on_a_sale():
    b = tb.DecisionBook()
    b.step("2020-01-02", 1.0, 0.10, 0.10, False)      # 1 unit bought at 1.0; P -> 1.10
    assert b.st_gain_if(1.5, "2020-01-03") == 0.0      # a buy realizes nothing
    g = b.st_gain_if(0.5, "2020-01-03")
    assert g > 0                                       # half the units sold at a gain, short-term
    assert b.st_gain_if(0.5, "2021-06-01") == 0.0      # same sale after 365 days: long-term only


def test_no_decision_reads_the_return_it_is_held_over():
    days, r, rf = _series()
    _, ws = tb.simulate_tax_band(days, r, rf, _v1(r), 0.25, resets=(0, 400))
    for i in (150, 330, 360, 700):
        r2 = list(r)
        for j in range(i, len(r2)):
            r2[j] = -r2[j] * 3.0                       # rewrite r[i] and everything after
        _, ws2 = tb.simulate_tax_band(days, r2, rf, _v1(r2), 0.25, resets=(0, 400))
        assert ws2[:i + 1] == ws[:i + 1]


def test_bonferroni_counts_all_nine_alternatives():
    assert tb.N_TRIED == 9
    assert abs(tb.BOOT_ALPHA - 0.05 / 9) < 1e-12
