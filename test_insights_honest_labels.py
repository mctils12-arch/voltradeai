"""insights.py says what its sources support and nothing more (2026-12-27).

Four things the Smart Money and Structure panels got wrong:
  - insider SHARE totals were described as transactions, and "bought net
    -5,000 shares" could be printed when the signal and the total disagreed;
  - 13F results showed a fixed holder list for large companies, also when the
    SEC search had failed;
  - a missing float or short figure came back as 0.00%;
  - an unknown short interest was graded a "low" squeeze setup.
"""
import sys
import types

import insights


def _finnhub(monkeypatch, payload):
    mod = types.ModuleType("finnhub_data")
    mod.get_insider_sentiment = lambda t: payload
    monkeypatch.setitem(sys.modules, "finnhub_data", mod)


def _filings(monkeypatch, payload):
    mod = types.ModuleType("institutional_data")

    def get(ticker):
        if isinstance(payload, Exception):
            raise payload
        return payload

    mod.get_institutional_signal = get
    monkeypatch.setitem(sys.modules, "institutional_data", mod)


def _yahoo(monkeypatch, info):
    monkeypatch.setattr(insights, "yf", types.SimpleNamespace(
        Ticker=lambda t: types.SimpleNamespace(info=info)))


# ── Insider ──────────────────────────────────────────────────────────────────

def test_insider_sentence_follows_the_share_total_not_the_latest_month(monkeypatch):
    _finnhub(monkeypatch, {"mspr": 40.0, "change": 900, "signal": "bullish",
                           "total_buys": 1000, "total_sells": 6000})
    text = insights._insider_section("AAPL")["plain_english"]
    assert "Insiders sold 5,000 more shares than they bought" in text
    assert "+40.0" in text
    assert "transaction" not in text


def test_insider_sentence_when_net_buyers(monkeypatch):
    _finnhub(monkeypatch, {"mspr": -30.0, "change": -5, "signal": "bearish",
                           "total_buys": 7000, "total_sells": 1000})
    assert "bought 6,000 more shares than they sold" in insights._insider_section("AAPL")["plain_english"]


def test_insider_failure_shows_a_plain_sentence_and_logs_the_cause(monkeypatch, capsys):
    _finnhub(monkeypatch, {"error": "FINNHUB_KEY environment variable not set."})
    out = insights._insider_section("AAPL")
    assert out == {"available": False, "reason": insights.INSIDER_UNAVAILABLE}
    captured = capsys.readouterr()
    assert "FINNHUB_KEY" in captured.err
    assert captured.out == "", "stdout is the route's JSON, nothing else may land there"


# ── 13F text search ──────────────────────────────────────────────────────────

CANNED = ["BlackRock", "Vanguard", "State Street", "Fidelity", "Capital Group", "T. Rowe Price"]


def test_fixed_holder_list_is_never_shown_when_the_search_failed(monkeypatch):
    _filings(monkeypatch, {"institutional_interest": "stable", "signal_strength": 75,
                           "top_holders": CANNED, "sec_error_silent": "HTTP 429"})
    out = insights._institutional_section("NVDA")
    assert out == {"available": False, "reason": insights.FILINGS_UNAVAILABLE}


def test_search_error_or_exception_is_unavailable(monkeypatch):
    _filings(monkeypatch, {"error": "HTTP 403"})
    assert insights._institutional_section("ABCD")["available"] is False
    _filings(monkeypatch, RuntimeError("down"))
    assert insights._institutional_section("ABCD") == {"available": False, "reason": insights.FILINGS_UNAVAILABLE}


def test_no_holder_names_and_no_score_even_when_the_search_worked(monkeypatch):
    _filings(monkeypatch, {"institutional_interest": "stable", "signal_strength": 75,
                           "top_holders": CANNED, "major_holders_added": 0, "major_holders_reduced": 0})
    out = insights._institutional_section("NVDA")
    assert out["available"] is True
    assert "signal_strength" not in out
    for name in CANNED:
        assert name not in str(out)
    assert "count of filings, not of shares held" in out["plain_english"]


def test_filing_counts_are_called_filings(monkeypatch):
    _filings(monkeypatch, {"institutional_interest": "increasing", "signal_strength": 40, "major_holders_added": 12})
    up = insights._institutional_section("ABCD")
    assert up["filings_more"] == 12 and up["filings_fewer"] == 0
    assert "12 more filings that mention ABCD" in up["plain_english"]
    _filings(monkeypatch, {"institutional_interest": "decreasing", "signal_strength": 0, "major_holders_reduced": 7})
    assert "7 fewer filings that mention ABCD" in insights._institutional_section("ABCD")["plain_english"]


def test_nothing_found_is_no_data(monkeypatch):
    _filings(monkeypatch, {"institutional_interest": "stable", "signal_strength": 0, "top_holders": []})
    out = insights._institutional_section("ABCD")
    assert out["available"] is True and out["no_data"] is True


# ── Float and short interest ─────────────────────────────────────────────────

def test_missing_figures_stay_missing(monkeypatch):
    _yahoo(monkeypatch, {"sharesOutstanding": 1_000_000})
    out = insights._float_section("ABCD")
    for key in ("held_insiders_pct", "held_institutions_pct", "short_pct_float", "squeeze_setup", "float_shares"):
        assert out[key] is None, key
    assert "short interest for this stock is not available" in out["plain_english"]


def test_a_real_zero_stays_zero_and_levels_still_grade(monkeypatch):
    _yahoo(monkeypatch, {"heldPercentInsiders": 0.0, "shortPercentOfFloat": 0.0})
    out = insights._float_section("ABCD")
    assert out["held_insiders_pct"] == 0.0 and out["short_pct_float"] == 0.0
    assert out["squeeze_setup"] == "low"
    _yahoo(monkeypatch, {"floatShares": 50_000_000, "shortPercentOfFloat": 0.25})
    assert insights._float_section("ABCD")["squeeze_setup"] == "high"
    _yahoo(monkeypatch, {"floatShares": 500_000_000, "shortPercentOfFloat": 0.12})
    assert insights._float_section("ABCD")["squeeze_setup"] == "moderate"
