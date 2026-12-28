"""
AlphaDesk CLI.

  python -m alphadesk AAPL
  python -m alphadesk AAPL --json
  python -m alphadesk AAPL --bracket 0.37 --state 0.093 --ltcg 0.20
  python -m alphadesk selftest
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys

from . import analyze, TaxProfile, SampleProvider
from .engine import NotEnoughData, trade_day
from .providers import make_provider
from .report import render_text


def _build_tax(args) -> TaxProfile:
    p = TaxProfile()
    if args.bracket is not None:
        p.ordinary_marginal_rate = args.bracket
    if args.ltcg is not None:
        p.ltcg_rate = args.ltcg
    if args.state is not None:
        p.state_rate = args.state
    if args.no_niit:
        p.niit_applies = False
    return p


def _selftest() -> int:
    checks = []

    def ok(name, cond):
        checks.append((name, bool(cond)))

    r = analyze("AAPL", provider=SampleProvider())
    ok("verdict assigned", r.verdict in
       {"Strong Buy", "Buy", "Hold", "Sell", "Strong Sell"})
    ok("composite 0-100", 0 <= r.composite_score <= 100)
    ok("conviction 0-100", 0 <= r.conviction <= 100)
    ok("two horizons", len(r.horizons) == 2)
    ok("after-tax <= pre-tax on gains",
       all(h.after_tax_return <= h.expected_return + 1e-9 or h.expected_return <= 0
           for h in r.horizons))
    ok("deterministic", analyze("AAPL").composite_score == analyze("AAPL").composite_score)
    ok("best horizon is one of the two",
       r.best_horizon in {h.label for h in r.horizons})
    ok("never asserts certainty", "Not investment advice" in r.disclaimer)

    # Live field-mapping is verifiable offline: feed a Finnhub-shaped metric
    # object through the same pure mapper LiveProvider uses and confirm fields
    # land in the right place with the right scaling (percent -> fraction for
    # margins/growth/returns; raw for ratios). No network or keys required.
    from .providers import _map_finnhub_metrics
    fm = _map_finnhub_metrics(
        {"peTTM": 31.2, "psTTM": 8.1, "epsTTM": 6.13,
         "currentRatioQuarterly": 0.92, "revenueGrowthTTMYoy": 7.8,
         "grossMarginTTM": 43.3, "netProfitMarginTTM": 25.0, "roeTTM": 147.4,
         # mislabeled keys that must NOT be consumed as forward P/E or EV/EBITDA
         "peExclExtraTTM": 30.9, "currentEv/freeCashFlowTTM": 29.7},
        SampleProvider().fundamentals("AAPL"))
    ok("finnhub P/E mapped raw", abs(fm.pe - 31.2) < 1e-9)
    ok("finnhub P/S mapped raw", abs(fm.price_sales - 8.1) < 1e-9)
    ok("finnhub margin -> fraction", abs(fm.gross_margin - 0.433) < 1e-9)
    ok("finnhub growth -> fraction", abs(fm.revenue_growth_yoy - 0.078) < 1e-9)
    ok("finnhub ROE -> fraction", abs(fm.roe - 1.474) < 1e-9)
    ok("EV/EBITDA not fed EV/FCF", fm.ev_ebitda != 29.7)
    ok("forward P/E not fed trailing", fm.forward_pe != 30.9)

    # SEC EDGAR parsing is verifiable offline: feed EDGAR-shaped payloads
    # through the same pure functions LiveProvider.filings uses and confirm CIK
    # resolution, form filtering + URL construction, and HTML->text extraction.
    from . import edgar
    tickers_json = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    }
    ok("EDGAR resolves CIK (zero-padded)", edgar.resolve_cik("aapl", tickers_json) == "0000320193")
    ok("EDGAR unknown ticker -> None", edgar.resolve_cik("ZZZZ", tickers_json) is None)

    submissions = {"filings": {"recent": {
        "form": ["4", "10-Q", "8-K", "10-K"],
        "filingDate": ["2026-06-17", "2026-05-01", "2026-04-10", "2026-02-01"],
        "accessionNumber": ["0000320193-26-000001", "0000320193-26-000050",
                            "0000320193-26-000040", "0000320193-26-000010"],
        "primaryDocument": ["x/f4.xml", "q.htm", "ev.htm", "k.htm"],
        "primaryDocDescription": ["FORM 4", "10-Q", "8-K", "10-K"],
    }}}
    fil = edgar.parse_recent_filings("AAPL", "0000320193", submissions, limit=5)
    ok("EDGAR keeps only material forms", [f.form for f in fil] == ["10-Q", "8-K", "10-K"])
    ok("EDGAR builds archive URL",
       fil[0].url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000050/q.htm")
    ok("EDGAR respects limit",
       len(edgar.parse_recent_filings("AAPL", "0000320193", submissions, limit=1)) == 1)
    txt = edgar.html_to_text("<html><style>x{}</style><body><p>Going&nbsp;concern  &amp;   risk</p></body></html>")
    ok("EDGAR strips HTML to text", txt == "Going concern & risk")
    ok("EDGAR caps text length", len(edgar.html_to_text("<p>" + "a" * 100000 + "</p>", cap=100)) == 100)

    # The Claude filing reader is verifiable offline by injecting a fake client
    # shaped like the SDK response (a thinking block then a JSON text block) and
    # confirming the reader parses structured output, clamps sentiment, and tags
    # its source — no API key or network required.
    from .llm_reader import ClaudeFilingReader, make_filing_reader
    from .models import Filing
    from .config import Keys

    class _FakeBlock:
        def __init__(self, type, text=""):
            self.type = type
            self.text = text

    class _FakeResp:
        def __init__(self, content):
            self.content = content

    class _FakeMessages:
        def __init__(self, payload):
            self._payload = payload

        def create(self, **_):
            return _FakeResp([_FakeBlock("thinking"), _FakeBlock("text", json.dumps(self._payload))])

    class _FakeClient:
        def __init__(self, payload):
            self.messages = _FakeMessages(payload)

    reader = ClaudeFilingReader(client=_FakeClient(
        {"summary": "Steady quarter.", "sentiment": 2.5,
         "red_flags": ["Litigation disclosed"], "catalysts": []}))
    fr = reader.read([Filing(ticker="AAPL", form="10-Q", filed_at="2026-05-01", text="body")])
    ok("LLM reader parses structured output",
       fr.summary == "Steady quarter." and fr.red_flags == ["Litigation disclosed"] and fr.catalysts == [])
    ok("LLM reader clamps sentiment to [-1,1]", fr.sentiment == 1.0)
    ok("LLM reader tags its source", fr.source.startswith("llm:"))
    ok("LLM reader disabled without ANTHROPIC key", make_filing_reader(Keys()) is None)

    # Market context math is verifiable offline: feed close-series through the
    # same pure helpers LiveProvider.market_context uses and confirm the SMA
    # cross, the breadth fraction, and the risk-on/off trend logic.
    from . import market_context as mc
    rising = list(range(1, 61))          # strictly increasing -> last close > SMA
    falling = list(range(60, 0, -1))     # strictly decreasing -> last close < SMA
    ok("MC above_sma detects uptrend", mc.above_sma(rising, 50) is True)
    ok("MC above_sma detects downtrend", mc.above_sma(falling, 50) is False)
    ok("MC above_sma None when too few bars", mc.above_sma(rising, 200) is None)
    ok("MC breadth fraction", abs(mc.breadth_fraction([rising, rising, falling], 50) - (2 / 3)) < 1e-9)
    ok("MC trend risk_on", mc.derive_trend(True, 0.7, 13) == "risk_on")
    ok("MC trend risk_off", mc.derive_trend(False, 0.3, 28) == "risk_off")
    ok("MC trend neutral with no signals", mc.derive_trend(None, None, None) == "neutral")

    # Options analytics are verifiable offline: realized vol on a flat series is
    # ~0, expected move scales with vol, and the defined-risk strategy builder
    # maps verdict + IV regime to the right structure.
    from . import options as opt
    from . import analysis
    from .models import OptionsSnapshot
    ok("OPT realized_vol ~0 on flat series", opt.realized_vol([100.0] * 40, 30) == 0.0)
    ok("OPT realized_vol None when too few bars", opt.realized_vol([100.0, 101.0], 30) is None)
    ok("OPT expected move scales with vol",
       opt.expected_move(0.40, 30) > opt.expected_move(0.20, 30) > 0)
    rich = OptionsSnapshot("X", iv_rank=80.0, expected_move_30d=0.06)
    cheap = OptionsSnapshot("X", iv_rank=20.0, expected_move_30d=0.06)
    ok("OPT bullish + rich IV -> sell premium (credit)",
       opt.build_strategy("Buy", 100.0, rich).structure == "Bull put credit spread")
    ok("OPT bullish + cheap IV -> buy premium (debit)",
       opt.build_strategy("Strong Buy", 100.0, cheap).structure == "Bull call debit spread")
    ok("OPT bearish + rich IV -> bear call credit",
       opt.build_strategy("Sell", 100.0, rich).structure == "Bear call credit spread")
    ok("OPT neutral + rich IV -> iron condor",
       opt.build_strategy("Hold", 100.0, rich).structure == "Iron condor")
    ok("OPT neutral + cheap IV -> stand aside",
       opt.build_strategy("Hold", 100.0, cheap).structure == "No options trade")
    op = analysis.score_options(OptionsSnapshot("X", iv_rank=85.0, put_call_skew=0.07,
                                                iv_30d=0.5, hv_30d=0.3))
    op2 = analysis.score_options(OptionsSnapshot("X", iv_rank=15.0, put_call_skew=0.0,
                                                 iv_30d=0.25, hv_30d=0.25))
    ok("OPT score: calm options score above stressed", op2.score > op.score)

    # Catalyst detection + merger-arb math, verifiable offline on canned news.
    from . import catalyst as cat
    from .models import NewsItem
    deal_news = [
        NewsItem(headline="Acme to be acquired by BigCo for $35.00 per share in cash",
                 summary="Shareholders approved the all-cash merger; regulatory approval pending."),
        NewsItem(headline="Acme posts quarterly results"),
    ]
    c = cat.detect_deal(deal_news)
    ok("CAT detects pending acquisition", c.kind == "pending_acquisition")
    ok("CAT extracts deal price", c.deal_price == 35.0)
    ok("CAT classifies status (approved)", c.status == "shareholder_approved")
    ok("CAT no false positive on routine news",
       cat.detect_deal([NewsItem(headline="Acme posts quarterly results")]).kind == "none")
    ok("CAT implied prob in (0,1) between break and deal",
       0.0 < (cat.implied_probability(24.36, 35.0, 17.05) or -1) < 1.0)
    ok("CAT implied prob clamps at 1 when price>=deal",
       cat.implied_probability(36.0, 35.0, 17.05) == 1.0)
    v = cat.build_view(c, 24.36, deal_news)
    ok("CAT view: positive upside to deal", v.upside_pct is not None and v.upside_pct > 0)
    ok("CAT view: assessment mentions the deal price", "$35.00" in v.assessment)
    # Real-world headline phrasing: a "$37.50 bid" amid "acquisition interest".
    bid = cat.detect_deal([NewsItem(headline="Co: $4.5B Rival Offer Provides Support",
                                    summary="acquisition interest; a rival $37.50 bid")])
    ok("CAT detects '$37.50 bid' headline", bid.kind == "pending_acquisition" and bid.deal_price == 37.5)
    ok("CAT marks talk-stage as in_talks", bid.status == "in_talks")
    ok("CAT ignores deal SIZE ($4.5B), not per-share", bid.deal_price != 4.5)
    ok("CAT no false positive on a per-share dividend",
       cat.detect_deal([NewsItem(headline="Co declares dividend of $0.50 per share")]).kind == "none")

    # Standalone tax engine — verifiable offline against a hand-computed scenario.
    from . import tax_engine as tx
    prof = tx.TaxProfile(filing_status="single", w2_income=100000, state_rate=0.05)
    trades = [
        tx.Trade("AAA", proceeds=60000, cost_basis=50000, buy_date="2026-01-02", sell_date="2026-04-12"),  # +10k ST
        tx.Trade("BBB", proceeds=70000, cost_basis=50000, buy_date="2024-01-02", sell_date="2026-06-01"),  # +20k LT
        tx.Trade("CCC", proceeds=15000, cost_basis=10000, buy_date="2024-01-02", sell_date="2026-06-01", account="roth_ira"),  # sheltered
    ]
    res = tx.estimate(prof, trades)
    ok("TAX marginal rate (85k single -> 22%)", abs(res.marginal_rate - 0.22) < 1e-9)
    ok("TAX short-term gain classified", res.short_term_gain == 10000)
    ok("TAX long-term gain classified", res.long_term_gain == 20000)
    ok("TAX Roth gain sheltered (untaxed)", res.sheltered_gain == 5000)
    ok("TAX fed tax on ST = ordinary incremental (22% * 10k)", res.federal_st_tax == 2200)
    ok("TAX fed tax on LT = 15% band (3000)", res.federal_lt_tax == 3000)
    ok("TAX state = flat rate on gains (5% * 30k)", res.state_tax == 1500)
    ok("TAX NIIT zero below MAGI threshold", res.niit == 0)
    ok("TAX total tax on gains (6700)", res.total_tax == 6700)
    ok("TAX after-tax gain (30k - 6700)", res.after_tax_gain == 23300)
    # NIIT kicks in for a high earner.
    hi = tx.estimate(tx.TaxProfile(filing_status="single", w2_income=300000),
                     [tx.Trade("D", proceeds=110000, cost_basis=100000, buy_date="2024-01-01", sell_date="2026-06-01")])
    ok("TAX NIIT applies above threshold", hi.niit == round(0.038 * 10000, 2))
    # Wash sale: loss with a repurchase within 30 days is flagged + disallowed.
    wash = [tx.Trade("Z", proceeds=8000, cost_basis=10000, buy_date="2026-01-01", sell_date="2026-03-01"),
            tx.Trade("Z", proceeds=0, cost_basis=9000, buy_date="2026-03-20", sell_date="")]
    wres = tx.estimate(tx.TaxProfile(filing_status="single", w2_income=50000), wash)
    ok("TAX flags wash sale", len(wres.flags) >= 1 and "wash" in wres.flags[0].lower())
    ok("TAX disallows wash-sale loss", wres.short_term_gain == 0 and wres.wash_sale_disallowed == -2000)
    # Pre-trade planner — verifiable offline against hand-computed sizing.
    from . import planner as pl
    p = pl.build_plan("AAA", entry=100.0, account_value=10000.0, risk_pct=0.01, stop=90.0)
    ok("PLAN per-share risk = entry - stop", p.per_share_risk == 10.0)
    ok("PLAN shares = risk budget / per-share risk", p.shares == 10)   # $100 / $10
    ok("PLAN position value", p.position_value == 1000.0)
    ok("PLAN account exposure pct", p.account_pct == 0.10)
    ok("PLAN 1R target price", p.targets[0].price == 110.0)
    ok("PLAN 2R total gain over shares", next(t for t in p.targets if t.r == 2.0).total_gain == 200.0)
    ok("PLAN volatility stop = entry - mult*dailyvol",
       pl.suggest_stop(100.0, 0.02, 2.0) == 96.0)
    ok("PLAN daily vol from annual (sqrt 252)",
       abs((pl.daily_vol_from_annual(0.40) or 0) - 0.40 / (252 ** 0.5)) < 1e-9)
    over = pl.build_plan("B", entry=100.0, account_value=1000.0, risk_pct=0.5, stop=99.0)
    ok("PLAN warns when position needs margin", any("margin" in w for w in over.warnings))
    bad = pl.build_plan("C", entry=100.0, account_value=10000.0, risk_pct=0.01, stop=110.0)  # long stop above entry
    ok("PLAN warns on wrong-side stop", any("wrong side" in w for w in bad.warnings))
    manual = pl.build_plan("D", entry=50.0, account_value=10000.0, risk_pct=0.02, stop=45.0, target_price=65.0)
    ok("PLAN manual target computes reward:risk", manual.reward_risk == 3.0)  # (65-50)/(50-45)

    ok("TAX payload bridge round-trips",
       tx.estimate_from_payload({"profile": {"filing_status": "single", "w2_income": 100000, "state_rate": 0.05},
                                 "trades": [{"symbol": "AAA", "proceeds": 60000, "cost_basis": 50000,
                                             "buy_date": "2025-01-02", "sell_date": "2025-04-12"}]})["short_term_gain"] == 10000)

    # Long-term should be taxed at a lower rate than short-term for same profile.
    st = next(h for h in r.horizons if "<1y" in h.label)
    lt = next(h for h in r.horizons if ">1y" in h.label)
    ok("LTCG rate < STCG rate", lt.tax_rate < st.tax_rate)

    passed = sum(1 for _, c in checks if c)
    print(json.dumps({
        "passed": passed, "total": len(checks),
        "all_pass": passed == len(checks),
        "checks": [{"name": n, "pass": c} for n, c in checks],
    }, indent=2))
    return 0 if passed == len(checks) else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].lower() == "selftest":
        return _selftest()
    if argv and argv[0].lower() == "keys":
        from .config import status
        print(json.dumps(status(), indent=2))
        return 0
    if argv and argv[0].lower() == "plan":
        # Pre-trade planner: fetch live price + realized vol, then size the trade.
        import base64
        from . import planner as plan_mod
        b64 = argv[argv.index("--payload") + 1] if "--payload" in argv else ""
        try:
            payload = json.loads(base64.b64decode(b64).decode("utf-8")) if b64 else {}
        except Exception:
            print(json.dumps({"error": "invalid payload"}))
            return 1
        ticker = str(payload.get("ticker", "")).upper()
        if not ticker:
            print(json.dumps({"error": "ticker required"}))
            return 1
        problem = plan_mod.input_problem(payload)
        if problem:
            print(json.dumps({"error": problem}))
            return 1
        provider = make_provider(force_sample=bool(payload.get("sample")))
        live = provider.quote(ticker)
        live_price = live.price
        entry = plan_mod.number(payload.get("entry")) or live_price
        if not entry:
            print(json.dumps({"error": f"There is no live price for {ticker} right now. Type an entry price to plan with."}))
            return 1
        daily_vol = None
        if not payload.get("stop"):
            try:
                snap = provider.options(ticker)
                daily_vol = plan_mod.daily_vol_from_annual(getattr(snap, "hv_30d", None))
            except Exception:
                daily_vol = None
        account_value = float(payload["account_value"])
        risk_pct = float(payload.get("risk_pct", 0.01))
        plan = plan_mod.build_plan(
            ticker, entry, account_value, risk_pct,
            stop=plan_mod.number(payload.get("stop")),
            stop_atr_mult=plan_mod.number(payload.get("stop_atr_mult")) or 2.0,
            daily_vol_pct=daily_vol,
            direction=str(payload.get("direction") or "long"),
            target_price=plan_mod.number(payload.get("target_price")),
        )
        problem = (plan_mod.stop_problem(plan.entry, plan.stop, plan.direction)
                   or plan_mod.size_problem(plan, account_value, risk_pct))
        if problem:
            print(json.dumps({"error": problem}))
            return 1
        out = plan_mod.plan_to_dict(plan)
        out["live_price"] = None if live_price is None else plan_mod.tick(live_price)
        day = trade_day(live.traded_at)
        out["live_price_day"] = None if day is None else day.isoformat()
        print(json.dumps(out))
        return 0
    if argv and argv[0].lower() == "taxes":
        # Standalone tax estimator. Payload (profile + trades) arrives base64-
        # encoded so a trade list passes safely through argv with no shell risk.
        import base64
        from .tax_engine import estimate_from_payload
        b64 = argv[argv.index("--payload") + 1] if "--payload" in argv else ""
        try:
            payload = json.loads(base64.b64decode(b64).decode("utf-8")) if b64 else {}
        except Exception:
            print(json.dumps({"error": "invalid payload"}))
            return 1
        print(json.dumps(estimate_from_payload(payload)))
        return 0

    ap = argparse.ArgumentParser(prog="alphadesk")
    ap.add_argument("ticker")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--sample", action="store_true", help="force offline sample data")
    ap.add_argument("--bracket", type=float, help="ordinary marginal rate, e.g. 0.32")
    ap.add_argument("--ltcg", type=float, help="long-term cap-gains rate, e.g. 0.15")
    ap.add_argument("--state", type=float, help="flat state rate, e.g. 0.05")
    ap.add_argument("--no-niit", action="store_true", help="disable 3.8%% NIIT surtax")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the Claude filing reader even if ANTHROPIC_API_KEY is set")
    args = ap.parse_args(argv)

    provider = make_provider(force_sample=args.sample)
    # Use the Claude filing reader when an Anthropic key is configured (and the
    # SDK is installed); otherwise the engine falls back to the heuristic scan.
    filing_llm = None
    if not args.no_llm and not args.sample:
        from .llm_reader import make_filing_reader
        filing_llm = make_filing_reader()
    try:
        # stdout is the JSON the site parses: a library that prints goes to stderr.
        with contextlib.redirect_stdout(sys.stderr):
            report = analyze(args.ticker, provider=provider, tax=_build_tax(args), filing_llm=filing_llm)
    except NotEnoughData as e:
        print(json.dumps({"error": str(e), "ticker": args.ticker.upper()}))
        return 1
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
