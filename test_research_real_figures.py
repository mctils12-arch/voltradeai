"""The Research report and the trade planner never show an invented figure (2026-12-27).
Until then every gap was filled from SampleProvider and called live: 16 of the 23
scored lines on a real report."""
import dataclasses
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphadesk"))
from alphadesk import __main__ as cli, analysis, options, providers, yahoo  # noqa: E402
from alphadesk.config import Keys  # noqa: E402
from alphadesk.engine import NotEnoughData, analyze  # noqa: E402
from alphadesk.models import Filing, Fundamentals, OptionsSnapshot, Ownership, PriceBar, Quote  # noqa: E402

KEYS = Keys(alpaca_key="k", alpaca_secret="s", polygon_key="p", finnhub_key="f")
BASE_FIELDS = {"ticker"}

YAHOO = {"trailingPE": 38.4, "forwardPE": 32.7, "enterpriseToEbitda": 29.5, "totalRevenue": 478.8e9,
         "freeCashflow": 105.7e9, "totalDebt": 110e9, "totalCash": 60e9, "ebitda": 171.5e9,
         "shortPercentOfFloat": 0.01, "shortRatio": 3.5, "heldPercentInstitutions": 0.66, "floatShares": 14.5e9}


class Market:
    """The vendors' answers, in their own shapes."""

    def quote(self, t): return Quote(t, 345.42, 342.0)
    def finnhub_metric_response(self, t):
        return {"metric": {"peTTM": 38.4, "revenueGrowthTTMYoy": 15.1, "grossMarginTTM": 48.8, "operatingMarginTTM": 33.0,
                           "roiTTM": 70.1, "epsGrowthTTMYoy": 20.3, "epsTTM": 8.98},
                "series": {"annual": {"pe": [{"period": f"{y}-09-30", "v": v} for y, v in
                                             ((2026, 34.0), (2025, 33.0), (2024, 35.0), (2023, 27.0), (2022, 24.0), (2016, 11.0))]}}}
    def finnhub_insider_net(self, t): return -120000.0
    def finnhub_company_news(self, t, days): return []
    def polygon_reference(self, t): return {"share_class_shares_outstanding": 14.5e9}
    def polygon_index_value(self, t="I:VIX"): return None
    def price_history(self, t, days=365): return [PriceBar(str(i), 300 + i * 0.1 + (i % 3)) for i in range(days)]
    def price_histories(self, tickers, days): return {t: [b.close for b in self.price_history(t, 300)] for t in tickers}
    def option_snapshots(self, t, spot):
        out = {}
        for side, deltas in (("C", (0.5, 0.25)), ("P", (-0.5, -0.25))):
            for d in deltas:
                iv = {0.5: 0.20, 0.25: 0.19, -0.5: 0.20, -0.25: 0.24}[d]
                out[f"{t}270129{side}{int(abs(d) * 1e8):08d}"] = {"impliedVolatility": iv, "greeks": {"delta": d}}
        return out


class Down:
    def __getattr__(self, name):
        def fail(*a, **k): raise OSError("https://vendor.example/?token=SECRET")
        return fail


def live(monkeypatch, market, info=lambda t: dict(YAHOO), filings=True):
    # Any use of the sample figures by a live report fails the test.
    monkeypatch.setattr(providers.SampleProvider, "__getattribute__", lambda self, n: pytest.fail(f"sample {n} used"))
    from alphadesk import edgar
    def fetch(*a, **k):
        if not filings: raise OSError("down")
        return [Filing("AAPL", "10-Q", "2026-11-01", text="Record revenue and strong demand.")]
    monkeypatch.setattr(edgar, "fetch_filings", fetch)
    p = providers.LiveProvider(KEYS, yahoo_info=info)
    p.market = market
    return p


def lines(report): return {f.name: f.detail for p in report.pillars for f in p.factors}


def test_a_full_report_rests_on_the_sources_and_names_what_it_lacks(monkeypatch):
    r = analyze("AAPL", provider=live(monkeypatch, Market()))
    got = lines(r)
    assert got["Short interest (% float)"].startswith("1.0%")
    assert got["Days to cover"].startswith("3.5")
    assert got["EV/EBITDA"].startswith("29.5x")
    assert got["FCF margin"].startswith("22.1%")
    assert got["Leverage (net debt/EBITDA)"].startswith("0.3x")
    assert got["P/E vs 5y median"].startswith("38 vs 33 ")
    assert got["Insider net buying (6m)"].startswith("-120,000")
    for never in ("Borrow fee", "Institutional flow (QoQ)", "P/E vs sector", "Volatility (VIX)", "Credit spreads", "IV rank"):
        assert never not in got
    notes = " ".join(p.note for p in r.pillars)
    assert "Not available: borrow fee, institutional flow." in notes
    assert "Not available: VIX, credit spreads." in notes
    assert 0.7 < r.data_completeness < 0.9
    assert r.options.snapshot.iv_rank is None and r.options.snapshot.iv_30d == 0.2
    assert r.options.snapshot.put_call_skew == pytest.approx(0.05)


def test_with_every_source_down_there_is_no_report_and_no_figure(monkeypatch, capsys):
    p = live(monkeypatch, Down(), info=lambda t: 1 / 0, filings=False)
    for obj in (p.quote("X"), p.fundamentals("X"), p.ownership("X"), p.options("X"), p.market_context()):
        d = dataclasses.asdict(obj)
        assert {k: v for k, v in d.items() if v not in (None, "unknown") and k not in BASE_FIELDS} == {}
    assert p.filings("X") == [] and p.news("X") == [] and p.price_history("X") == []
    with pytest.raises(NotEnoughData, match="no price for X"):
        analyze("X", provider=p)
    assert "SECRET" not in capsys.readouterr().err


def test_a_price_alone_is_not_enough_for_a_verdict(monkeypatch):
    class PriceOnly(Down):
        def quote(self, t): return Quote(t, 10.0)
    with pytest.raises(NotEnoughData, match="isn't enough data on X for a verdict. Not available: fundamentals"):
        analyze("X", provider=live(monkeypatch, PriceOnly(), info=lambda t: {}, filings=False))


def test_unread_filings_are_no_reading_not_a_neutral_one():
    assert analysis.FilingReasoner().read([]) is None
    assert analysis.FilingReasoner().read([Filing("X", "10-K", "2026-01-01", text="")]) is None


def test_a_loss_maker_is_not_scored_as_cheap():
    p = analysis.score_valuation(Fundamentals("X", pe=-4.0, forward_pe=-9.0, ev_ebitda=-6.0, pe_5y_median=20, sector_pe=20))
    assert p.score is None and p.factors == [] and "losing money" in p.note


def test_a_thin_pillar_counts_only_for_what_it_has():
    p = analysis.score_supply_demand(Ownership("X", short_pct_float=0.25), Quote("X", 1.0))
    assert p.score == 100 and p.coverage == pytest.approx(1.0 / 4.8, abs=0.01)


def test_without_implied_volatility_there_is_no_options_idea():
    for v in ("Buy", "Sell", "Hold"):
        s = options.build_strategy(v, 100.0, OptionsSnapshot("X", hv_30d=0.3, expected_move_30d=0.08))
        assert s.structure == "No options idea" and s.legs == []
    rich = OptionsSnapshot("X", iv_30d=0.4, hv_30d=0.3, expected_move_30d=0.08)
    assert options.build_strategy("Buy", 100.0, rich).structure == "Bull put credit spread"


def test_yahoo_keeps_other_sources_and_leaves_gaps():
    f, o = Fundamentals("X", pe=12.0), Ownership("X")
    yahoo.map_info({"trailingPE": 99, "forwardPE": float("nan"), "enterpriseToEbitda": "n/a", "ebitda": -5, "totalDebt": 1, "totalCash": 0}, f, o)
    assert f.pe == 12.0 and f.forward_pe is None and f.ev_ebitda is None and f.net_debt_to_ebitda is None
    assert yahoo.yahoo_symbol("BRK.B") == "BRK-B" and yahoo.yahoo_symbol("AAPL") == "AAPL"


def test_the_planner_never_plans_on_an_invented_price(monkeypatch, capsys):
    import base64
    p = live(monkeypatch, Down(), info=lambda t: {})
    monkeypatch.setattr(cli, "make_provider", lambda force_sample=False: p)
    def run(**k):
        code = cli.main(["plan", "--payload", base64.b64encode(json.dumps({"ticker": "X", "account_value": 10000, **k}).encode()).decode()])
        return code, json.loads(capsys.readouterr().out)
    code, out = run()
    assert code == 1 and "no live price for X" in out["error"]
    code, out = run(entry=50)
    assert code == 0 and out["live_price"] is None and out["entry"] == 50 and "default 8% stop" in out["notes"][0]


def test_no_keys_still_means_live_not_sample(monkeypatch):
    for k in ("ALPACA_KEY", "ALPACA_SECRET", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "POLYGON_KEY", "POLYGON_API_KEY", "FINNHUB_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert providers.make_provider().name == "live"
    assert providers.make_provider(force_sample=True).name == "sample"


def test_the_options_note_agrees_with_the_options_idea():
    note = lambda iv: analysis.score_options(OptionsSnapshot("X", iv_30d=iv, hv_30d=0.20, put_call_skew=0.04)).note  # noqa: E731
    assert "cost more than" in note(0.232)  # AAPL 2026-12-28: "expensive" in the idea, "fairly-priced" in the note
    assert note(0.19).startswith("Calm options pricing.") and note(0.40).startswith("Options pricing in elevated risk.")


def test_the_sector_figure_is_its_funds_own_pe(monkeypatch):
    asked = []
    def info(t):
        asked.append(t)
        return {"trailingPE": 41.2} if t == "XLK" else {**YAHOO, "sector": "Technology"}
    assert lines(analyze("AAPL", provider=live(monkeypatch, Market(), info=info)))["P/E vs sector"] == "38 vs 41 for its sector's fund"
    assert sorted(asked) == ["AAPL", "XLK"]
    # No P/E of its own (a loss), or no answer for the fund: no line and no figure.
    class Loss(Market):
        def finnhub_metric_response(self, t): return {"metric": {"peTTM": -4.0}}
    assert live(monkeypatch, Loss(), info=info).fundamentals("X").sector_pe is None
    down = lambda t: {**YAHOO, "sector": "Technology"} if t == "AAPL" else 1 / 0  # noqa: E731
    assert live(monkeypatch, Market(), info=down).fundamentals("AAPL").sector_pe is None


def test_price_history_is_adjusted_for_splits(monkeypatch):
    from alphadesk import market
    seen = []
    monkeypatch.setattr(market, "_get_json", lambda url, headers=None: seen.append(url) or {"bars": [{"t": "2026-12-24T05:00:00Z", "c": 10}]})
    assert market.MarketAdapter(KEYS).price_history("NFLX", 60)[0].close == 10
    assert "adjustment=split" in seen[0]


def test_market_prices_take_one_request_and_a_count_of_11_needs_all_11(monkeypatch):
    from alphadesk import market, market_context as mc
    seen = []
    def answer(url, headers=None):
        seen.append(url)
        page = {"next_page_token": "2"} if len(seen) == 1 else {}
        return {"bars": {t: [{"c": 100 + i + 150 * (len(seen) - 1)} for i in range(150)] for t in ("SPY", *mc.SECTOR_ETFS)}, **page}
    monkeypatch.setattr(market, "_get_json", answer)
    p = live(monkeypatch, market.MarketAdapter(KEYS))
    p.keys = Keys(alpaca_key="k", alpaca_secret="s")
    got = p.market_context()
    assert got.spx_above_200dma is True and got.breadth_pct_above_50dma == 1.0 and got.trend_label == "risk_on"
    assert len(seen) == 2 and "adjustment=split" in seen[0]
    # The first live report (2026-12-28) had read one fund and said "0% of the 11".
    class OneFund(Market):
        def price_histories(self, tickers, days): return {"XLK": [200.0 - i for i in range(60)]}
    assert live(monkeypatch, OneFund()).market_context().breadth_pct_above_50dma is None


def test_a_source_that_fails_says_which_and_why_without_its_address(monkeypatch, capsys):
    import urllib.error
    class Refused(Market):
        def option_snapshots(self, t, spot): raise urllib.error.HTTPError("https://v.example/?k=SECRET", 429, "SECRET", None, None)
    assert live(monkeypatch, Refused()).options("X").iv_30d is None
    err = capsys.readouterr().err
    assert "[alphadesk] option quotes: HTTPError 429" in err and "0 contracts, no volatility" in err and "SECRET" not in err


FOLDER = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000105/"
TOC = "Item 1. Financial Statements 1 Item 2. Management&#8217;s Discussion and Analysis of Financial Condition 17 Item 3. Quantitative 25 "
TEN_Q = ("<html><ix:header><p>us-gaap:UnfavorableInvestigationOutcomeEUStateAidRulesMember</p></ix:header>" + TOC + "Cover page. " * 400
         + "<b>Item 2.</b> <b>Management's Discussion and Analysis</b> Total net sales rose 8% to $102.5 billion. " + "Detail. " * 900
         + "Item 3. Quantitative and Qualitative Disclosures")
EIGHT_K = ("<p>Item 2.02 Results.</p><table><tr><td>3.1</td><td><a href='bylaws.htm'>Bylaws</a></td></tr>"
           "<tr><td>99.1</td><td><a href='{}'>Press release dated October 30</a></td></tr>"
           "<tr><td>104</td><td><a href='cover.htm'>Cover page</a></td></tr></table>")


def test_a_periodic_report_is_read_from_managements_own_account(monkeypatch):
    from alphadesk import edgar
    monkeypatch.setattr(edgar, "_http_get", lambda url, ua, timeout=20: TEN_Q.encode())
    text = edgar._filing_text(Filing("AAPL", "10-Q", "2026-10-30", url=FOLDER + "q.htm"), "ua", 5)
    assert text.startswith("Item 2. Management's Discussion and Analysis Total net sales rose 8%")
    assert "UnfavorableInvestigation" not in edgar.html_to_text(TEN_Q)  # shown on the site as a red flag, from a tag name
    early = "Item 7. Management's Discussion and Analysis 20 Item 8. Statements 30 " + "Risk. " * 500 + "Item 7. Management's Discussion and Analysis " + "Read this with Item 1. " * 20 + "See Item 8. Sales rose."
    assert edgar.report_section(early).endswith("See Item 8. Sales rose.") and edgar.report_section(early).startswith("Item 7. Management's Discussion and Analysis Read")
    late = "Item 2. Management's Discussion and Analysis " + "About our trucks. " * 1200 + "Results of Operations The following table shows revenue of $1.6 billion."
    assert edgar.report_section(late).endswith("[...] Results of Operations The following table shows revenue of $1.6 billion.") and len(edgar.report_section(late)) < 5200
    assert edgar.report_section("No such heading here.") == "No such heading here."


def test_an_8k_is_read_with_its_press_release(monkeypatch, capsys):
    from alphadesk import edgar
    pages = {"8k.htm": EIGHT_K.format("q4pr.htm"), "q4pr.htm": "<p>Record revenue of $102.5 billion.</p>"}
    monkeypatch.setattr(edgar, "_http_get", lambda url, ua, timeout=20: pages[url[len(FOLDER):]].encode())
    f = Filing("AAPL", "8-K", "2026-10-30", url=FOLDER + "8k.htm")
    text = edgar._filing_text(f, "ua", 5)
    assert text.startswith("Press release (Exhibit 99): Record revenue of $102.5 billion.") and "Item 2.02 Results." in text
    del pages["q4pr.htm"]  # the release cannot be read: the 8-K itself still is
    assert edgar._filing_text(f, "ua", 5).startswith("Item 2.02 Results.") and "edgar exhibit: KeyError" in capsys.readouterr().err
    assert edgar.press_release_url(EIGHT_K.format("https://other.example/x.htm"), f.url) is None
    assert edgar.press_release_url("<p>Item 5.02</p><a href='bylaws.htm'>3.1 Bylaws</a>", f.url) is None


def test_a_word_count_does_not_pass_for_a_reading(capsys):
    class Broken:
        def read(self, filings): raise RuntimeError("SECRET")
    r = analysis.FilingReasoner(llm=Broken()).read([Filing("X", "10-K", "2026-01-01", text="record revenue, litigation")])
    assert r.source == "heuristic" and r.summary.startswith("The filings could not be read in full just now.")
    assert "RuntimeError" in capsys.readouterr().err
