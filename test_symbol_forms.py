"""BRK-B, BRK.B: a page's look-up spells share classes the way each source does (2026-12-27)."""
import types

from symbol_forms import page_yahoo_symbols, yahoo_symbol

SRC = open("analyze.py", encoding="utf-8").read()


def test_only_a_single_class_letter_is_respelled():
    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert yahoo_symbol("BF.B") == "BF-B"
    for same in ("AAPL", "BRK-B", "VOD.LON", "SPY", "^GSPC"):
        assert yahoo_symbol(same) == same


def test_the_hook_wraps_ticker_once():
    seen = []
    yf = types.SimpleNamespace(Ticker=lambda s, **k: seen.append((s, k)))
    page_yahoo_symbols(yf)
    page_yahoo_symbols(yf)
    yf.Ticker("BRK.B", session=1)
    yf.Ticker("AAPL")
    assert seen == [("BRK-B", {"session": 1}), ("AAPL", {})]


def test_the_bot_scan_and_the_daemon_never_use_it():
    main = SRC[SRC.index('if __name__ == "__main__":'):]
    assert "page_yahoo_symbols" not in SRC[: SRC.index('if __name__ == "__main__":')]
    guard = main.index('if "--mode=scan" not in sys.argv')
    assert guard < main.index("page_yahoo_symbols(yfinance)") < main.index("analyze_ticker_rpc(cmd)")
    for bot_file in ("voltrade_daemon.py", "bot_engine.py", "instrument_selector.py"):
        assert "symbol_forms" not in open(bot_file, encoding="utf-8").read()
