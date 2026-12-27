"""The page's sentiment score counts only the sources that answered (2026-12-27).
With none, the old stand-ins scored 60 and the page said "Bullish"."""
import re

SRC = open("analyze.py", encoding="utf-8").read()


def _rescore():
    ns = {}
    body = SRC[SRC.index("def rescore_sentiment("):]
    exec(body[: body.index("\ndef ", 5)], ns)
    return ns["rescore_sentiment"]


BASE = {"score": 60.0, "signal": "Bullish", "bull_pct": 50.0, "reddit_buzz": 0.5, "trend_spike": 1.0, "contrarian_flag": None}
NONE = {"stocktwits": False, "reddit": False, "trends": False}


def test_no_source_is_no_reading():
    r = _rescore()({**BASE, "sources": NONE})
    assert (r["score"], r["signal"]) == (50, "No reading")


def test_attention_alone_is_not_bullish():
    r = _rescore()({**BASE, "reddit_buzz": 1.0, "sources": {**NONE, "reddit": True}})
    assert (r["score"], r["signal"]) == (50, "Neutral")


def test_all_sources_keep_the_original_weights():
    r = _rescore()({**BASE, "bull_pct": 80.0, "reddit_buzz": 0.25, "trend_spike": 1.5, "sources": dict.fromkeys(NONE, True)})
    assert r["score"] == round(80 * 0.4 + 50 * 0.3 + 50 * 0.3, 1)


def test_the_scan_the_bot_reads_is_unchanged():
    # analyze.py <SYMBOL> --mode=scan (bot_engine.py, server/bot.ts) and the daemon
    # share analyze_ticker with the page: only the page's own run may rescore.
    assert SRC.count("rescore_sentiment(") == 2  # the definition and one call
    assert "if PAGE_READ:\n            sentiment_data = rescore_sentiment(sentiment_data)" in SRC
    assert re.findall(r"^\s*PAGE_READ = (.*)$", SRC, re.M) == ["False", '"--mode=scan" not in sys.argv']
    assert SRC.index('"--mode=scan" not in sys.argv') > SRC.index('if __name__ == "__main__":')
    for bot_file in ("voltrade_daemon.py", "bot_engine.py", "instrument_selector.py"):
        assert "PAGE_READ" not in open(bot_file, encoding="utf-8").read()


def test_imported_by_the_daemon_it_is_not_a_page_read():
    import analyze
    assert analyze.PAGE_READ is False
