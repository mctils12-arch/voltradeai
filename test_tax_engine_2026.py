"""Tax estimator (alphadesk/tax_engine.py): 2026 tables, and losses in one term
offsetting gains in the other (site review 2026-12-27)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphadesk"))
from alphadesk.tax_engine import TAX_YEAR, TaxProfile, Trade, estimate  # noqa: E402
from alphadesk.planner import build_plan  # noqa: E402


def st(gain, sym="AAA"):
    return Trade(sym, 100_000 + gain, 100_000, "2026-02-02", "2026-06-01")


def lt(gain, sym="BBB"):
    return Trade(sym, 100_000 + gain, 100_000, "2024-01-02", "2026-06-01")


def test_2026_standard_deduction_and_brackets():
    r = estimate(TaxProfile(w2_income=16_100 + 50_400), [st(1_000)])
    assert TAX_YEAR == r.tax_year == 2026
    assert r.taxable_ordinary_income == 50_400
    assert r.federal_st_tax == 220.0  # the first dollar over 50,400 is taxed at 22%


def test_long_term_loss_comes_off_short_term_gain():
    r = estimate(TaxProfile(w2_income=100_000), [st(10_000), lt(-10_000)])
    assert (r.short_term_gain, r.long_term_gain) == (10_000, -10_000)
    assert r.total_tax == 0


def test_short_term_loss_comes_off_long_term_gain():
    both = estimate(TaxProfile(w2_income=100_000), [st(-4_000), lt(10_000)])
    net = estimate(TaxProfile(w2_income=100_000), [lt(6_000)])
    assert both.total_tax == net.total_tax == 900.0


def test_a_net_loss_owes_nothing_and_says_what_it_is_worth():
    r = estimate(TaxProfile(w2_income=100_000), [st(-10_000), lt(2_000)])
    assert r.total_tax == 0
    assert any("$3,000" in n and "$5,000 carries over" in n for n in r.notes)


def test_a_target_on_the_losing_side_is_refused():
    p = build_plan("AAA", 100, 10_000, 0.01, stop=95, target_price=90)
    assert all(t.price > 100 for t in p.targets)
    assert any("would be a loss" in w for w in p.warnings)
    q = build_plan("AAA", 100, 10_000, 0.01, stop=105, target_price=90, direction="short")
    assert any(t.price == 90 for t in q.targets)
