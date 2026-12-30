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


# Worked examples, 2026-12-28 (Rev. Proc. 2025-32, Pub. 550, 26 CFR 1.1091-1, Rev. Rul. 2008-5).
def tr(sym, gain, buy, sell, account="taxable", cost=50_000):
    return Trade(sym, cost + gain, cost, buy, sell, account)


W2 = TaxProfile(w2_income=100_000)  # 83,900 taxable: the 22% bracket


def test_the_rest_of_the_standard_deduction_covers_gains():
    assert estimate(TaxProfile(), [tr("A", 10_000, "2026-02-02", "2026-06-01")]).total_tax == 0
    r = estimate(TaxProfile(), [tr("A", 60_000, "2024-01-02", "2026-06-01")])
    assert r.total_tax == 0  # 60,000 - 16,100 = 43,900, under the 49,450 limit for 0%
    assert any("No income was entered" in n for n in r.notes)
    # 70,000 - 16,100 = 53,900: 4,450 of it is over the 0% limit, at 15%
    assert estimate(TaxProfile(), [tr("A", 70_000, "2024-01-02", "2026-06-01")]).total_tax == 667.5


def test_the_deduction_comes_off_short_term_gains_first():
    r = estimate(TaxProfile(w2_income=6_100), [tr("A", 12_000, "2026-02-02", "2026-06-01"),
                                               tr("B", 20_000, "2024-01-02", "2026-06-01")])
    assert r.federal_st_tax == 200.0  # 10,000 of the 12,000 is covered, 2,000 at 10%
    assert r.federal_lt_tax == 0


def test_income_over_the_deduction_is_unchanged():
    assert estimate(W2, [tr("A", 10_000, "2026-02-02", "2026-06-01")]).total_tax == 2_200


def test_a_wash_sale_loss_moves_into_the_new_shares():
    r = estimate(W2, [tr("AAA", -5_000, "2026-01-05", "2026-03-01"), tr("AAA", 6_000, "2026-03-10", "2026-06-01")])
    assert (r.short_term_gain, r.total_tax, r.after_tax_gain) == (1_000, 220.0, 780.0)
    assert r.wash_sale_disallowed == -5_000
    assert "counts when those were sold" in r.flags[0]


def test_the_time_held_moves_with_the_loss():
    # 340 days, then 60 more after the rebuy: long-term together (Pub. 550)
    r = estimate(W2, [tr("AAA", -1_000, "2025-02-05", "2026-01-11"), tr("AAA", 3_000, "2026-01-20", "2026-03-21")])
    assert (r.short_term_gain, r.long_term_gain) == (0, 2_000)


def test_a_loss_can_move_through_two_rebuys():
    r = estimate(W2, [tr("AAA", -1_000, "2026-01-05", "2026-02-02"), tr("AAA", -500, "2026-02-10", "2026-03-02"),
                      tr("AAA", 4_000, "2026-03-10", "2026-06-01")])
    assert r.short_term_gain == 2_500


def test_a_closed_position_is_not_a_wash_sale():
    r = estimate(W2, [tr("AAA", -2_000, "2026-01-05", "2026-02-10"), tr("AAA", -500, "2026-01-20", "2026-02-10")])
    assert r.wash_sale_disallowed == 0 and r.short_term_gain == -2_500


def test_selling_part_of_one_purchase_is_not_a_wash_sale():
    r = estimate(W2, [tr("AAA", -2_000, "2026-01-05", "2026-01-20"), tr("AAA", 1_000, "2026-01-05", "2026-06-01")])
    assert r.wash_sale_disallowed == 0 and r.short_term_gain == -1_000


def test_the_irs_example_of_a_purchase_before_the_sale():
    # 26 CFR 1.1091-1 example 1: bought Dec 1 and Dec 15, the first lot sold Jan 3
    r = estimate(W2, [tr("A", -1_000, "2025-12-01", "2026-01-03"), tr("A", 0, "2025-12-15", "")])
    assert r.wash_sale_disallowed == -1_000 and r.short_term_gain == 0
    assert "shares you still hold" in r.flags[0]


def test_one_purchase_answers_for_one_loss():
    r = estimate(W2, [tr("A", -1_000, "2026-01-05", "2026-03-02"), tr("A", -700, "2026-01-06", "2026-03-03"),
                      tr("A", 0, "2026-03-20", "")])
    assert r.wash_sale_disallowed == -1_000 and r.short_term_gain == -700


def test_a_rebuy_in_an_ira_loses_the_loss():
    r = estimate(W2, [tr("A", -5_000, "2026-01-05", "2026-03-01"), tr("A", 6_000, "2026-03-10", "2026-06-01", "roth_ira")])
    assert (r.short_term_gain, r.sheltered_gain, r.wash_sale_disallowed) == (0, 6_000, -5_000)
    assert "lost for good" in r.flags[0]


def test_trades_with_no_symbol_are_not_the_same_stock():
    for blank in ("", "\u2014"):
        r = estimate(W2, [tr(blank, -5_000, "2026-01-05", "2026-02-01"), tr(blank, 6_000, "2026-02-10", "2026-06-01")])
        assert (r.short_term_gain, r.total_tax, r.wash_sale_disallowed) == (1_000, 220.0, 0)


def test_only_this_tax_year_counts():
    r = estimate(W2, [tr("A", 10_000, "2026-02-02", "2026-12-30"), tr("B", -10_000, "2026-02-02", "2027-01-05"),
                      tr("C", 9_000, "2025-01-02", "2025-12-30")])
    assert (r.short_term_gain, r.total_tax) == (10_000, 2_200)
    assert r.flags[0] == "2 sales from 2025 and 2027 are not in this 2026 estimate."


def test_a_december_loss_with_a_january_rebuy_does_not_count():
    r = estimate(W2, [tr("A", 10_000, "2026-02-02", "2026-06-01"), tr("B", -10_000, "2026-02-02", "2026-12-30"),
                      tr("B", 0, "2027-01-10", "")])
    assert r.total_tax == 2_200 and r.wash_sale_disallowed == -10_000


def test_last_years_loss_moves_into_this_years_shares():
    r = estimate(W2, [tr("A", -4_000, "2025-06-02", "2025-12-20"), tr("A", 5_000, "2026-01-05", "2026-03-02")])
    assert r.short_term_gain == 1_000 and r.wash_sale_disallowed == 0


def test_wages_use_up_the_social_security_base():
    assert estimate(TaxProfile(w2_income=250_000, income_1099=20_000), []).se_tax == 535.63
    assert estimate(TaxProfile(income_1099=20_000), []).se_tax == 2825.91
    assert estimate(TaxProfile(income_1099=400), []).se_tax == 0


def test_a_target_on_the_losing_side_is_refused():
    p = build_plan("AAA", 100, 10_000, 0.01, stop=95, target_price=90)
    assert all(t.price > 100 for t in p.targets)
    assert any("would be a loss" in w for w in p.warnings)
    q = build_plan("AAA", 100, 10_000, 0.01, stop=105, target_price=90, direction="short")
    assert any(t.price == 90 for t in q.targets)
