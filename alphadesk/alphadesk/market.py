"""
AlphaDesk — live market adapter (Alpaca + Polygon + Finnhub).

Uses your existing keys (see config.py). Standard-library HTTP only, no extra
dependencies. On any failure a method raises, and the LiveProvider that wraps
this leaves that field empty, so a single flaky endpoint never takes down a
report and never becomes an invented number.

  Alpaca   — daily bars (history) + latest trade (price)
  Polygon  — /v3/reference/tickers/{T}: market cap, shares, SIC, list date
  Finnhub  — /stock/metric: P/E, beta, margins, 52w range, dividend yield

VERIFY-FIRST: these are implemented against the vendors' documented response
shapes, but field names can drift and free tiers vary. The first handoff task
is to run `python -m alphadesk <TICKER>` with your keys set and confirm the
mappings; adjust the `_map_*` helpers if a field comes back under a different
name. Until verified, treat live numbers as provisional.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from .config import Keys
from .models import Quote, PriceBar


def _get_json(url: str, headers: dict | None = None, timeout: int = 20):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


class MarketAdapter:
    def __init__(self, keys: Keys):
        self.k = keys

    # ---- Alpaca ----------------------------------------------------------- #
    def _alpaca_headers(self) -> dict:
        return {
            "APCA-API-KEY-ID": self.k.alpaca_key or "",
            "APCA-API-SECRET-KEY": self.k.alpaca_secret or "",
        }

    def quote(self, ticker: str) -> Quote:
        t = ticker.upper()
        base = self.k.alpaca_data_url.rstrip("/")
        latest = _get_json(f"{base}/v2/stocks/{t}/trades/latest",
                           headers=self._alpaca_headers())
        price = float(latest["trade"]["p"])
        # Previous close from the latest daily bar.
        prev = None
        try:
            bars = _get_json(f"{base}/v2/stocks/{t}/bars?timeframe=1Day&limit=2&feed=iex",
                            headers=self._alpaca_headers())
            blist = bars.get("bars", [])
            if blist:
                prev = float(blist[-1]["c"])
        except Exception:
            pass
        # A price under $1 is quoted to four decimals: two would read $0.0853 as $0.09.
        return Quote(ticker=t, price=round(price, 4 if price < 1 else 2), prev_close=prev,
                     traded_at=latest["trade"].get("t"))

    def price_history(self, ticker: str, days: int = 365) -> List[PriceBar]:
        t = ticker.upper()
        base = self.k.alpaca_data_url.rstrip("/")
        start = (datetime.now(timezone.utc) - timedelta(days=int(days * 1.5))).strftime("%Y-%m-%d")
        out: List[PriceBar] = []
        page_token = None
        for _ in range(6):  # paginate, capped
            # Split-adjusted: a raw 10-for-1 split reads as a 90% one-day fall in the
            # realized volatility, the 50- and 200-day averages and the breadth.
            q = {"timeframe": "1Day", "start": start, "limit": "1000", "feed": "iex", "adjustment": "split"}
            if page_token:
                q["page_token"] = page_token
            url = f"{base}/v2/stocks/{t}/bars?{urllib.parse.urlencode(q)}"
            data = _get_json(url, headers=self._alpaca_headers())
            for b in data.get("bars") or []:
                out.append(PriceBar(date=b["t"][:10], close=float(b["c"])))
            page_token = data.get("next_page_token")
            if not page_token:
                break
        return out[-days:] if out else out

    def price_histories(self, tickers: List[str], days: int) -> Dict[str, List[float]]:
        """Daily closes of several symbols in one request. The bot trades on the same
        key and the same requests-a-minute limit, so a report must not spend one each."""
        base = self.k.alpaca_data_url.rstrip("/")
        start = (datetime.now(timezone.utc) - timedelta(days=int(days * 1.5))).strftime("%Y-%m-%d")
        out: Dict[str, List[float]] = {}
        page_token = None
        for _ in range(4):  # paginate, capped
            q = {"symbols": ",".join(tickers), "timeframe": "1Day", "start": start,
                 "limit": "10000", "feed": "iex", "adjustment": "split"}
            if page_token:
                q["page_token"] = page_token
            data = _get_json(f"{base}/v2/stocks/bars?{urllib.parse.urlencode(q)}", headers=self._alpaca_headers())
            for symbol, bars in (data.get("bars") or {}).items():
                out.setdefault(symbol, []).extend(float(b["c"]) for b in bars)
            page_token = data.get("next_page_token")
            if not page_token:
                break
        return out

    # ---- Polygon ---------------------------------------------------------- #
    def polygon_reference(self, ticker: str) -> dict:
        t = ticker.upper()
        url = f"https://api.polygon.io/v3/reference/tickers/{t}?apiKey={self.k.polygon_key}"
        data = _get_json(url)
        return data.get("results", {}) or {}

    def polygon_index_value(self, index_ticker: str = "I:VIX") -> Optional[float]:
        """Latest value of a Polygon index (e.g. I:VIX) via the previous-close
        aggregate. Returns None if unavailable / not on this Polygon plan."""
        url = f"https://api.polygon.io/v2/aggs/ticker/{index_ticker}/prev?apiKey={self.k.polygon_key}"
        data = _get_json(url)
        results = data.get("results") or []
        return float(results[0]["c"]) if results else None

    def finnhub_company_news(self, ticker: str, days: int = 30) -> list:
        """Recent company news/press releases from Finnhub (list of dicts)."""
        from datetime import datetime, timedelta, timezone
        t = ticker.upper()
        to = datetime.now(timezone.utc).date()
        frm = to - timedelta(days=days)
        url = (f"https://finnhub.io/api/v1/company-news?symbol={t}"
               f"&from={frm}&to={to}&token={self.k.finnhub_key}")
        data = _get_json(url)
        return data if isinstance(data, list) else []

    # ---- Alpaca options --------------------------------------------------- #
    def option_snapshots(self, ticker: str, spot: float) -> dict:
        """Free (indicative) option quotes with implied vol and greeks, for
        strikes within 15% of spot expiring in 20 to 45 days."""
        t = ticker.upper()
        base = self.k.alpaca_data_url.rstrip("/")
        today = datetime.now(timezone.utc).date()
        out: dict = {}
        page_token = None
        for _ in range(4):  # paginate, capped
            q = {"feed": "indicative", "limit": "1000",
                 "strike_price_gte": f"{spot * 0.85:.2f}", "strike_price_lte": f"{spot * 1.15:.2f}",
                 "expiration_date_gte": str(today + timedelta(days=20)),
                 "expiration_date_lte": str(today + timedelta(days=45))}
            if page_token:
                q["page_token"] = page_token
            data = _get_json(f"{base}/v1beta1/options/snapshots/{t}?{urllib.parse.urlencode(q)}",
                             headers=self._alpaca_headers())
            out.update(data.get("snapshots") or {})
            page_token = data.get("next_page_token")
            if not page_token:
                break
        return out

    # ---- Finnhub ---------------------------------------------------------- #
    def finnhub_metric_response(self, ticker: str) -> dict:
        """The whole /stock/metric answer: `metric` (now) and `series` (history)."""
        t = ticker.upper()
        url = (f"https://finnhub.io/api/v1/stock/metric?symbol={t}"
               f"&metric=all&token={self.k.finnhub_key}")
        data = _get_json(url)
        return data if isinstance(data, dict) else {}

    def finnhub_insider_net(self, ticker: str, months: int = 6) -> Optional[float]:
        """Net shares insiders bought (+) or sold (-) over the last `months`
        calendar months. None when Finnhub reports no insider month at all."""
        t = ticker.upper()
        today = datetime.now(timezone.utc).date()
        url = (f"https://finnhub.io/api/v1/stock/insider-sentiment?symbol={t}"
               f"&from={today - timedelta(days=31 * months)}&to={today}&token={self.k.finnhub_key}")
        rows = (_get_json(url) or {}).get("data") or []
        changes = [float(r["change"]) for r in rows if isinstance(r.get("change"), (int, float))]
        return sum(changes) if changes else None
