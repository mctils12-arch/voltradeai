"""
AlphaDesk — options analytics + defined-risk strategy expression.

Pure functions (no network): realized volatility from a close series, the
implied ~1-sigma expected move over a horizon, and `build_strategy`, which turns
the equity verdict + an options snapshot into a single defined-risk structure
(credit/debit spread or iron condor) with strikes anchored to the expected move.

Education only — this never sizes positions or places orders, and every
structure is risk-defined by construction.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from .models import OptionsSnapshot, OptionsStrategy

_TRADING_DAYS = 252


def realized_vol(closes: List[float], window: int = 30) -> Optional[float]:
    """Annualized realized volatility from daily closes (stdev of daily log
    returns over the last `window` days, scaled by sqrt(252)). None if there
    aren't enough bars."""
    if len(closes) < window + 1:
        return None
    rets = [math.log(closes[i] / closes[i - 1])
            for i in range(len(closes) - window, len(closes))
            if closes[i - 1] > 0 and closes[i] > 0]
    if len(rets) < 2:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return round(math.sqrt(var) * math.sqrt(_TRADING_DAYS), 4)


def expected_move(vol_annual: float, days: int = 30) -> float:
    """~1-sigma move over `days`, as a fraction of spot, from an annualized vol."""
    return round(vol_annual * math.sqrt(days / 365.0), 4)


_OCC = re.compile(r"^[A-Z.]{1,6}\d{6}([CP])\d{8}$")


def implied_from_snapshots(snaps: dict) -> Tuple[Optional[float], Optional[float]]:
    """(at-the-money implied vol, 25-delta put IV minus call IV) from Alpaca
    option snapshots. Either is None when the quotes don't support it."""
    quotes = {"C": [], "P": []}
    for occ, s in (snaps or {}).items():
        m = _OCC.match(str(occ))
        iv, delta = (s or {}).get("impliedVolatility"), ((s or {}).get("greeks") or {}).get("delta")
        if m and isinstance(iv, (int, float)) and isinstance(delta, (int, float)) and 0.03 < iv < 4:
            quotes[m.group(1)].append((abs(float(delta)), float(iv)))

    def near(side: str, target: float) -> Optional[float]:
        # The mean of the closest few contracts, none further than 0.1 of delta.
        close = sorted((abs(d - target), iv) for d, iv in quotes[side])[:3]
        ivs = [iv for gap, iv in close if gap <= 0.1]
        return sum(ivs) / len(ivs) if ivs else None

    atm = [v for v in (near("C", 0.5), near("P", 0.5)) if v is not None]
    put, call = near("P", 0.25), near("C", 0.25)
    return (round(sum(atm) / len(atm), 4) if atm else None,
            round(put - call, 4) if put is not None and call is not None else None)


def premium_regime(snap: OptionsSnapshot) -> Tuple[Optional[str], str]:
    """Is option premium "expensive", "fairly priced" or "cheap"? By IV rank where
    there is one, else implied against realized vol: within 10% of each other is
    fairly priced. (None, "") when neither can be read."""
    if snap.iv_rank is not None:
        level = "expensive" if snap.iv_rank >= 50 else "cheap" if snap.iv_rank <= 30 else "fairly priced"
        return level, f"IV rank {snap.iv_rank:.0f}"
    if snap.iv_30d is not None and snap.hv_30d:
        level = ("expensive" if snap.iv_30d >= snap.hv_30d * 1.1
                 else "cheap" if snap.iv_30d <= snap.hv_30d * 0.9 else "fairly priced")
        return level, f"implied volatility {snap.iv_30d:.0%} against {snap.hv_30d:.0%} realized"
    return None, ""


def _direction(verdict: str) -> str:
    v = verdict.lower()
    if "buy" in v:
        return "bullish"
    if "sell" in v:
        return "bearish"
    return "neutral"


def build_strategy(verdict: str, price: Optional[float], snap: OptionsSnapshot) -> OptionsStrategy:
    """Map verdict + IV regime + expected move to one defined-risk structure.

    Premium-rich regimes (premium_regime) favor *selling* premium (credit
    spreads); cheap and fairly priced ones favor *buying* it (debit spreads). Strikes are placed
    ~1 expected move out of the money. Neutral verdicts get an iron condor when
    premium is rich, otherwise a stand-aside.
    """
    direction = _direction(verdict)
    em = snap.expected_move_30d
    level, basis = premium_regime(snap)
    rich = level == "expensive"  # rich → sell premium
    if level is None or not em:
        return OptionsStrategy(
            structure="No options idea",
            direction=direction,
            rationale=("Implied volatility isn't available right now, so there is no way to "
                       "tell whether its options are cheap or expensive."),
        )

    def strike(mult: float) -> str:
        if not price:
            return f"~{mult:+.0%} from spot"
        # Whole dollars would put both strikes of a $2 stock at "$2".
        return f"~${price * (1 + mult * em):.{0 if price >= 100 else 2}f}"

    if direction == "neutral":
        if rich:
            return OptionsStrategy(
                structure="Iron condor",
                direction="neutral",
                rationale=(f"No directional edge and options are expensive ({basis}); "
                           "sell a range-bound, defined-risk condor to harvest premium."),
                legs=[
                    f"Sell call {strike(+1)}, buy call {strike(+2)} (upper wing)",
                    f"Sell put {strike(-1)}, buy put {strike(-2)} (lower wing)",
                ],
                max_risk_note="Max loss = wing width − net credit. Profits if price stays within ~1 expected move.",
            )
        return OptionsStrategy(
            structure="No options trade",
            direction="neutral",
            rationale=(f"Directional edge is unclear and options are not expensive ({basis}); neither "
                       "buying nor selling premium is attractive. Stand aside."),
            legs=[],
            max_risk_note="No position.",
        )

    def buying(side: str) -> str:
        return f"buy cheap {side}" if level == "cheap" else f"buy {side} for a set cost"

    bullish = direction == "bullish"
    if bullish and rich:
        structure, verb = "Bull put credit spread", "sell premium below spot"
        legs = [f"Sell put {strike(-1)}", f"Buy put {strike(-2)} (protection)"]
        risk = "Max loss = strike width − net credit; max gain = net credit if price holds above the short put."
    elif bullish and not rich:
        structure, verb = "Bull call debit spread", buying("upside")
        legs = [f"Buy call {strike(+0.25)} (near spot)", f"Sell call {strike(+1.5)}"]
        risk = "Max loss = net debit paid; max gain = strike width − net debit."
    elif not bullish and rich:
        structure, verb = "Bear call credit spread", "sell premium above spot"
        legs = [f"Sell call {strike(+1)}", f"Buy call {strike(+2)} (protection)"]
        risk = "Max loss = strike width − net credit; max gain = net credit if price stays below the short call."
    else:
        structure, verb = "Bear put debit spread", buying("downside")
        legs = [f"Buy put {strike(-0.25)} (near spot)", f"Sell put {strike(-1.5)}"]
        risk = "Max loss = net debit paid; max gain = strike width − net debit."

    return OptionsStrategy(
        structure=structure,
        direction=direction,
        rationale=(f"Verdict is {direction}; options look {level} ({basis}), so "
                   f"{verb}. Strikes anchored to a ~{em:.0%} expected move"
                   + (", taken from the stock's past moves" if snap.expected_move_basis == "realized" else "") + "."),
        legs=legs,
        max_risk_note=risk + " Defined-risk; education only.",
    )
