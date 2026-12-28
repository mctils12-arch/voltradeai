"""Research: who is being bought, what options cost, the day of the price, and scores of 0 (2026-12-28)."""
import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphadesk"))
from alphadesk import analysis, catalyst, engine, market, options, providers  # noqa: E402
from alphadesk.config import Keys  # noqa: E402
from alphadesk.models import Catalyst, MarketContext, NewsItem, OptionsSnapshot, Pillar, Quote  # noqa: E402
from alphadesk.tax import TaxProfile  # noqa: E402

ACME, BIGCO = (["Acme Shipping Services Ltd."], "ACM"), (["BigCo Holdings, Inc."], "BIG")


def news(headline, summary=""): return NewsItem(headline=headline, summary=summary)
def filing(text): return NewsItem(headline="8-K", summary=text, source="SEC EDGAR")
def deal(items, who=ACME, price=30.0): return catalyst.detect_deal(items if isinstance(items, list) else [items], price, *who)


BEING_BOUGHT = [
    news("Acme to be acquired by BigCo for $35.00 per share in cash"),
    news("Acme Agrees to Be Acquired by BigCo for $35.00 Per Share"),
    news("BigCo to acquire Acme for $35 a share"),
    news("BigCo to Acquire Rival Acme in $4.5 Billion Deal", "BigCo will pay cash. Acme stockholders will receive $35.00 per share in cash."),
    news("Acme (NYSE: ACM) in talks to be bought by BigCo at $35 a share"),
    news("Acme rejects BigCo's $35 per share offer"),
    news("BigCo raises bid for Acme to $35 a share"),
    news("Acme Jumps After $35-a-Share Buyout Offer"),
    news("Acme jumps on deal", "The company will be acquired by BigCo for $35.00 per share."),
    news("Acme Enters into Definitive Agreement to Be Acquired by BigCo", "Under the terms, shareholders will receive $35.00 per share in cash at closing."),
    filing('Acme Shipping Services Ltd. (NYSE: ACM) today announced that it has entered into a definitive merger agreement to be acquired by '
           'BigCo Holdings, Inc. for $35.00 per share in an all-cash transaction. The merger is expected to be completed in the second quarter.'),
]


@pytest.mark.parametrize("item", BEING_BOUGHT, ids=lambda i: (i.summary or i.headline)[:40])
def test_a_deal_is_shown_for_the_company_being_bought_and_never_for_the_buyer(item):
    assert (deal(item).kind, deal(item).deal_price) == ("pending_acquisition", 35.0)
    assert deal(item, BIGCO).kind == "none"


def test_a_filing_of_its_own_says_the_company():
    item = filing('At the Effective Time, each share of common stock, par value $0.01 per share, of the Company ("Company Common Stock") '
                  "will be converted into the right to receive $35.00 in cash, without interest.")
    assert deal(item).deal_price == 35.0
    buyers = ["The Company agreed to acquire all outstanding shares of Widget Inc. for $35.00 per share in cash.",
              "Each share of Widget common stock, other than shares owned by the Company, will be converted into the right to receive $35.00 in cash.",
              'Acme Shipping Services Ltd. ("Parent") entered into a merger agreement with Widget Inc. (the "Company"). '
              "Each share of common stock of the Company will be converted into the right to receive $35.00 in cash."]
    assert [deal(filing(b)).kind for b in buyers] == ["none"] * 3


@pytest.mark.parametrize("item", [
    news("Acme Q3 results", "Earnings were $2.31 per share. Acme completed the acquisition of Widget Co."),
    news("Acme earned $2.31 per share and completed the acquisition of Widget Co."),
    filing("Common stock, par value $0.01 per share. Item 1.01 Entry into a Material Definitive Agreement"),
    news("Biden policy lifts Acme", "Acme earned $2.31 per share"),
    news("Acme declares dividend of $2.31 per share after takeover bid"),
    news("Acme rises as Widget to be acquired by Zeta for $2.31 per share"),
    news("Acme rises after Widget gets $2.31 per share takeover bid"),
    news("Acme to buy Widget for $2.31 per share in cash"),
    news("Acme makes $2.31 per share bid for Widget"),
    news("Acme to buy back shares at $2.31 per share in tender offer"),
], ids=lambda i: (i.summary or i.headline)[:40])
@pytest.mark.parametrize("price", [2.0, 100.0])
def test_other_figures_and_other_peoples_deals_are_not_a_buyout(item, price):
    assert deal(item, price=price).kind == "none"


def test_a_price_far_from_the_current_one_is_not_this_deal():
    item = news("BigCo to acquire Acme for $35 a share")
    assert [deal(item, price=p).kind == "none" for p in (100.0, 70.0, 35 / 3, 11.0)] == [True, False, False, True]


def test_a_closed_deal_is_never_pending():
    pending = news("BigCo to acquire Acme for $35 a share")
    for done in ("BigCo completes acquisition of Acme", "BigCo's acquisition of Acme has closed", "BigCo has completed the acquisition of Acme for $35 per share"):
        assert deal([pending, news(done)]).kind == "none", done
    still_open = news("Acme deal", "BigCo's acquisition of Acme is expected to be completed in May, subject to regulatory approval.")
    assert deal([pending, still_open]).status == "regulatory_pending"
    assert deal([pending, news("BigCo completes acquisition of Widget", "It is also buying Acme.")]).kind == "pending_acquisition"
    shown = catalyst.build_view(Catalyst(kind="pending_acquisition", deal_price=35.0, status="closed"), 34.0)
    assert shown.assessment == "" and shown.catalyst.kind == "none"


def test_without_a_name_nothing_is_claimed_from_a_headline():
    assert catalyst.detect_deal([BEING_BOUGHT[0]], 30.0, []).kind == "none"
    p = providers.LiveProvider(Keys(), yahoo_info=lambda t: {"longName": "Acme Shipping Services Ltd.", "shortName": None})
    assert p.company_names("ACM") == ["Acme Shipping Services Ltd."]


def test_names_are_matched_as_the_press_writes_them():
    pat = lambda n: catalyst._name_pattern([n])  # noqa: E731
    assert pat("ZIM Integrated Shipping Services Ltd.").search("ZIM jumps") and pat("NVIDIA Corporation").search("Nvidia's bid")
    # the legal name cut short in the middle, but never after "of"
    assert pat("ZIM Integrated Shipping Services Ltd.").search("ZIM Integrated Shipping agrees").group() == "ZIM Integrated Shipping"
    assert not pat("Trustees of Philadelphia Foundry Inc.").search("Trustees of").group().endswith("of")
    zim = ["ZIM Integrated Shipping Services Ltd."]
    d = catalyst.detect_deal([news("ZIM Integrated Shipping agrees to be acquired by Hapag-Lloyd for $35 per share in cash")], 30.0, zim)
    assert (d.kind, d.deal_price) == ("pending_acquisition", 35.0)
    assert not pat("American Airlines Group Inc.").search("American buyers") and pat("American Airlines Group Inc.").search("American Airlines deal")
    assert not pat("Target Corporation").search("a price target") and not pat("Acme Inc.").search("Acmeville")


@pytest.mark.parametrize("iv,level", [(0.28, "fairly priced"), (0.27, "fairly priced"), (0.25, "fairly priced"), (0.24, "cheap"), (0.30, "expensive")])
def test_options_near_the_stocks_own_moves_are_fairly_priced(iv, level):
    snap = OptionsSnapshot("X", iv_30d=iv, hv_30d=0.27, expected_move_30d=0.08)
    assert options.premium_regime(snap)[0] == level
    idea = options.build_strategy("Buy", 100.0, snap)
    assert f"options look {level}" in idea.rationale and ("cheap" in idea.rationale) == (level == "cheap")
    assert idea.structure == ("Bull put credit spread" if level == "expensive" else "Bull call debit spread")


def test_iv_rank_has_the_same_middle():
    assert [options.premium_regime(OptionsSnapshot("X", iv_rank=r))[0] for r in (20, 40, 50)] == ["cheap", "fairly priced", "expensive"]
    assert "cost more than" not in analysis.score_options(OptionsSnapshot("X", iv_30d=0.28, hv_30d=0.27)).note


def test_strikes_of_a_low_priced_stock_are_two_strikes():
    snap = OptionsSnapshot("X", iv_30d=0.27, hv_30d=0.27, expected_move_30d=0.08)
    assert options.build_strategy("Buy", 2.0, snap).legs == ["Buy call ~$2.04 (near spot)", "Sell call ~$2.24"]
    assert options.build_strategy("Buy", 500.0, snap).legs == ["Buy call ~$510 (near spot)", "Sell call ~$560"]


def test_the_expected_move_says_what_it_rests_on():
    class Bars:
        def price_history(self, t, days): return [type("B", (), {"close": 100 + i % 3})() for i in range(days)]
        def option_snapshots(self, t, spot): return {}
    p = providers.LiveProvider(Keys(), yahoo_info=lambda t: {})
    p.market = Bars()
    got = p.options("X")
    assert got.iv_30d is None and got.expected_move_30d > 0 and got.expected_move_basis == "realized"
    ranked = OptionsSnapshot("X", iv_rank=80, hv_30d=0.3, expected_move_30d=0.08, expected_move_basis="realized")
    assert "taken from the stock's past moves" in options.build_strategy("Buy", 100.0, ranked).rationale


def test_a_score_of_zero_is_a_score():
    zero = [Pillar("Fundamentals", 0.0), Pillar("Valuation", 0.0), Pillar("Supply / Demand", 0.0)]
    none = [Pillar("Fundamentals", None), Pillar("Valuation", None), Pillar("Supply / Demand", None)]
    ret = lambda ps: [h.expected_return for h in engine._horizons(50, ps, TaxProfile())]  # noqa: E731
    assert ret(zero) == [-0.06, -0.1] and ret(none) == [0.0, 0.0]
    risks = lambda ps: " ".join(engine._narrative("X", 1.0, 50, ps, None, MarketContext())[1])  # noqa: E731
    assert "Valuation is stretched" in risks(zero) and "Weak fundamentals" in risks(zero)
    assert risks(none).startswith("No standout red flags")


def test_the_price_carries_the_new_york_day_of_its_own_trade():
    assert engine.trade_day("2026-12-25T00:59:59.123456789Z") == date(2026, 12, 24)
    assert engine.trade_day("2026-12-24T14:30:00Z") == date(2026, 12, 24)
    assert [engine.trade_day(t) for t in (None, "", "soon", "2026-12-24")] == [None] * 4


def test_a_last_trade_older_than_about_a_week_of_trading_is_flagged():
    friday = date(2026, 12, 4)
    assert [engine.is_stale(friday, d) for d in (friday, date(2026, 12, 7), date(2026, 12, 11), date(2026, 12, 14), date(2027, 6, 1))] == [False, False, False, True, True]
    assert engine.is_stale(None, friday) is False


def test_the_report_gets_that_day_from_the_quote(monkeypatch):
    monkeypatch.setattr(market, "_get_json", lambda url, headers=None: {"trade": {"p": 0.08531, "t": "2026-12-05T00:30:00Z"}} if "latest" in url else {"bars": []})
    q = market.MarketAdapter(Keys(alpaca_key="k", alpaca_secret="s")).quote("x")
    assert (q.price, q.traded_at) == (0.0853, "2026-12-05T00:30:00Z")
    class Sample(providers.SampleProvider):
        def quote(self, t): return Quote(t, 90.0, traded_at=q.traded_at)
    r = engine.analyze("X", provider=Sample())
    assert (r.as_of, r.price_stale) == ("2026-12-04", True)
    assert engine.analyze("X", provider=providers.SampleProvider()).as_of == ""


def test_the_stage_of_a_deal_is_read_as_it_is_written():
    from alphadesk import catalyst as c
    assert c._status("Acme to be acquired by BigCo for $30 per share, subject to shareholder approval") == "regulatory_pending"
    assert c._status("Acme in talks to be acquired by BigCo for $30 per share") == "in_talks"
    assert c._status("Acme received shareholder approval of the merger") == "shareholder_approved"
    assert c._status("Acme to be acquired by BigCo for $30 per share") == "announced"
