"""Small wrong figures on the Trade page's fund and tax panels (2026-12-27)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphadesk"))

import etf_analyzer
import etf_data_sources as src
from alphadesk.tax_engine import Trade


@pytest.mark.parametrize("bought,sold,long_term", [
    ("2025-01-10", "2026-01-10", False), ("2025-01-10", "2026-01-11", True),
    ("2023-06-01", "2024-06-01", False),  # 366 days across a leap day, still one year
    ("2023-06-01", "2024-06-02", True),
    ("2024-02-28", "2025-02-28", False), ("2024-02-28", "2025-03-01", True),
    ("2024-02-29", "2025-02-28", False), ("2024-02-29", "2025-03-01", True),
    ("2025-01-10", "", False),
])
def test_long_term_means_more_than_a_year_not_365_days(bought, sold, long_term):
    fields = Trade.__dataclass_fields__
    needed = {k: 1.0 for k in ("proceeds", "cost_basis") if k in fields}
    if "symbol" in fields:
        needed["symbol"] = "X"
    if "ticker" in fields:
        needed["ticker"] = "X"
    assert Trade(**needed, buy_date=bought, sell_date=sold).is_long_term is long_term


@pytest.mark.parametrize("name,description,kind", [
    ("Realty Income Corporation", "Realty Income owns more than 15,000 properties leased to retailers.", "reit"),
    ("AGNC Investment Corp", "AGNC invests in agency residential mortgage-backed securities.", "mreit"),
    ("Franklin BSP Realty Trust", "It originates commercial mortgage loans.", "mreit"),
    ("Example Mortgage Trust", None, "mreit"),
])
@pytest.mark.parametrize("vendor_type", ["REIT", "CS"])
def test_a_reit_is_a_mortgage_reit_only_when_it_owns_mortgages(monkeypatch, name, description, kind, vendor_type):
    monkeypatch.setattr(src, "fetch_ticker_details_polygon", lambda _s: {
        "type": vendor_type, "name": name, "description": description,
        "sic_code": "6798", "sic_description": "REAL ESTATE INVESTMENT TRUSTS"})
    assert src.classify_ticker("X")[0] == kind


@pytest.mark.parametrize("ticker,family,says", [
    ("VOO", "Vanguard", "S&P"), ("VTI", "Vanguard", "CRSP"), ("VWO", "Vanguard", "FTSE"), ("BND", "Vanguard", "Monthly"),
    ("GLD", "SPDR State Street", "bullion"), ("IWM", "iShares", "June and December"), ("ARKK", "ARK ETF Trust", "Active"),
    ("VGK", "Vanguard", "prospectus"), ("SPYX", "SPDR State Street", "prospectus"),
])
def test_rebalance_dates_follow_the_index_not_the_fund_company(ticker, family, says):
    assert says in etf_analyzer._rebalance_for(family, ticker)
