"""
AlphaDesk — pre-trade planner (position sizing + risk management).

Pure functions (no network). Turns an entry idea into a disciplined plan:
  - a volatility-based stop-loss suggestion (ATR-style, from realized vol),
  - position size from your account value and risk-per-trade,
  - price targets at R-multiples (1R/2R/3R) plus an optional manual target,
  - reward:risk and account-exposure checks.

This is the "before you buy" workflow: it PLANS the trade — stop, size, targets —
so you can place it yourself in your broker. It does not execute anything and is
not personalized investment advice; it's a risk-management calculator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import floor, isfinite, sqrt
from typing import List, Optional, Sequence

TRADING_DAYS = 252


@dataclass
class Target:
    r: float                # R-multiple (reward/risk)
    price: float
    gain_per_share: float
    total_gain: float       # over the planned share count
    gain_pct: float
    own: bool = False       # the price the visitor typed, not a multiple of the risk


@dataclass
class TradePlan:
    ticker: str
    direction: str          # "long" | "short"
    entry: float
    stop: float
    stop_pct: float         # signed, vs entry
    per_share_risk: float
    risk_amount: float      # dollars lost if stopped out: shares x per_share_risk, never more than the budget
    risk_pct: float
    shares: int
    position_value: float
    account_pct: float      # position value / account value
    reward_risk: Optional[float]   # at the primary (2R or manual) target
    targets: List[Target] = field(default_factory=list)
    daily_vol_pct: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def tick(price: float) -> float:
    """A price as it is quoted: to the cent, and to four decimals under $1."""
    return round(price, 4 if abs(price) < 1 else 2)


def money(price: float) -> str:
    return f"${price:,.4f}" if 0 < price < 1 and round(price, 2) != price else f"${price:,.2f}"


def number(value) -> Optional[float]:
    """What was typed, as a number; None when it is not one."""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if isfinite(n) else None


def input_problem(payload: dict) -> Optional[str]:
    """The first thing that makes these inputs unusable, in one line, or None.
    Needs no price, so it is checked before one is fetched."""
    account = number(payload.get("account_value"))
    if account is None or account <= 0:
        return "Enter your account value, above $0."
    risk = number(payload.get("risk_pct", 0.01))
    if risk is None or not 0 < risk <= 1:
        return "Risk per trade must be more than 0% and no more than 100%."
    for key, name in (("entry", "entry price"), ("stop", "stop"), ("target_price", "target")):
        value = payload.get(key)
        if value not in (None, "") and (number(value) or 0) <= 0:
            return f"The {name} must be a price above $0."
    moves = payload.get("stop_atr_mult")
    if payload.get("stop") in (None, "") and moves not in (None, "") and (number(moves) or 0) <= 0:
        return "The auto stop must be more than 0 daily moves."
    return None


def stop_problem(entry: float, stop: float, direction: str) -> Optional[str]:
    """Why this stop can't protect this entry, or None."""
    short = str(direction).lower() == "short"
    if stop <= 0:
        return f"{money(entry)} is too close to $0 for this automatic stop. Type a stop, or use fewer daily moves."
    if stop == entry:
        return f"The stop is too close to the entry price of {money(entry)}. Set it further away."
    if (stop <= entry) if short else (stop >= entry):
        return (f"A {'short' if short else 'long'} trade needs its stop {'above' if short else 'below'} "
                f"the entry price of {money(entry)}. Yours is {money(stop)}.")
    return None


def size_problem(plan: "TradePlan", account_value: float, risk_pct: float) -> Optional[str]:
    """Why the plan holds no share, or None."""
    if plan.shares > 0:
        return None
    return (f"{plan.ticker} is too expensive for that risk. One share could lose {money(plan.per_share_risk)} at the stop, "
            f"and {round(risk_pct * 100, 4):g}% of your account is {money(round(account_value * risk_pct, 2))}. "
            "It takes a closer stop or a higher risk to fit one share.")


def daily_vol_from_annual(hv_annual: Optional[float]) -> Optional[float]:
    """Annualized realized vol (e.g. 0.40) -> ~daily move (e.g. 0.025)."""
    if not hv_annual or hv_annual <= 0:
        return None
    return hv_annual / sqrt(TRADING_DAYS)


def suggest_stop(entry: float, daily_vol_pct: float, atr_mult: float = 2.0,
                 direction: str = "long") -> float:
    """Volatility-based stop: `atr_mult` daily moves away from entry."""
    dist = entry * daily_vol_pct * atr_mult
    return tick(entry - dist if direction == "long" else entry + dist)


def build_plan(ticker: str, entry: float, account_value: float, risk_pct: float, *,
               stop: Optional[float] = None, stop_atr_mult: float = 2.0,
               daily_vol_pct: Optional[float] = None, direction: str = "long",
               r_multiples: Sequence[float] = (1.0, 2.0, 3.0),
               target_price: Optional[float] = None) -> TradePlan:
    direction = "short" if str(direction).lower() == "short" else "long"
    notes: List[str] = []
    warnings: List[str] = []

    # 1) Stop — manual if given, else volatility-based, else a default %.
    if stop is None:
        if daily_vol_pct:
            stop = suggest_stop(entry, daily_vol_pct, stop_atr_mult, direction)
            notes.append(f"Stop suggested at {stop_atr_mult:.1f}x the ~{daily_vol_pct*100:.1f}% "
                         f"daily move (volatility-based). Adjust to your own plan.")
        else:
            stop = tick(entry * (0.92 if direction == "long" else 1.08))
            notes.append("No volatility data available — used a default 8% stop. Set your own.")

    per_share_risk = round(abs(entry - stop), 4)
    valid_stop = per_share_risk > 0 and (
        (direction == "long" and stop < entry) or (direction == "short" and stop > entry))
    if not valid_stop:
        warnings.append("Stop is on the wrong side of entry (or equal) — fix the stop to size the trade.")

    # 2) Position size from risk budget.
    budget = round(account_value * risk_pct, 2)
    shares = int(floor(round(budget / per_share_risk, 6))) if per_share_risk > 0 else 0
    # Whole shares rarely use the whole budget: this is what the stop would really cost.
    risk_amount = round(shares * per_share_risk, 2)
    position_value = round(shares * entry, 2)
    account_pct = round(position_value / account_value, 4) if account_value > 0 else 0.0
    if account_value > 0 and position_value > account_value:
        warnings.append("Position exceeds account value — needs margin. Lower risk %, or use a wider stop.")
    stop_pct = round((stop - entry) / entry, 4) if entry else 0.0

    # 3) Targets at R-multiples (+ optional manual target).
    targets: List[Target] = []

    def make_target(r: float) -> Target:
        price = tick(entry + (per_share_risk * r if direction == "long" else -per_share_risk * r))
        gps = round(abs(price - entry), 4)
        return Target(r=round(r, 2), price=price, gain_per_share=gps,
                      total_gain=round(gps * shares, 2),
                      gain_pct=round((price - entry) / entry, 4) if entry else 0.0)

    left_out = []
    for r in r_multiples:
        t = make_target(r)
        if t.price > 0:
            targets.append(t)
        else:
            left_out.append(f"{r:g}R")
    if left_out:
        notes.append(f"Left out {', '.join(left_out)}: the price would have to fall to $0 or below.")

    reward_risk: Optional[float] = None
    # A target on the losing side is not a target: it used to be shown as a gain.
    if target_price is not None and (target_price - entry) * (1 if direction == "long" else -1) <= 0:
        warnings.append(f"Your target is {'below' if direction == 'long' else 'above'} the entry price, "
                        "so it would be a loss. It was left out of the plan.")
        target_price = None
    if target_price is not None and per_share_risk > 0:
        r = round(abs(target_price - entry) / per_share_risk, 2)
        gps = round(abs(target_price - entry), 4)
        targets.append(Target(own=True, r=r, price=tick(target_price), gain_per_share=gps,
                              total_gain=round(gps * shares, 2),
                              gain_pct=round((target_price - entry) / entry, 4) if entry else 0.0))
        reward_risk = r
    else:
        # default "primary" target is the 2R level if present.
        twoR = next((t for t in targets if abs(t.r - 2.0) < 1e-9), None)
        reward_risk = twoR.r if twoR else (targets[0].r if targets else None)

    return TradePlan(
        ticker=ticker.upper(), direction=direction, entry=tick(entry),
        stop=tick(stop), stop_pct=stop_pct, per_share_risk=per_share_risk,
        risk_amount=risk_amount, risk_pct=round(risk_pct, 4), shares=shares,
        position_value=position_value, account_pct=account_pct, reward_risk=reward_risk,
        targets=targets, daily_vol_pct=round(daily_vol_pct, 4) if daily_vol_pct else None,
        notes=notes, warnings=warnings,
    )


def plan_to_dict(p: TradePlan) -> dict:
    return {
        "ticker": p.ticker, "direction": p.direction, "entry": p.entry,
        "stop": p.stop, "stop_pct": p.stop_pct, "per_share_risk": p.per_share_risk,
        "risk_amount": p.risk_amount, "risk_pct": p.risk_pct, "shares": p.shares,
        "position_value": p.position_value, "account_pct": p.account_pct,
        "reward_risk": p.reward_risk, "daily_vol_pct": p.daily_vol_pct,
        "targets": [{"r": t.r, "price": t.price, "gain_per_share": t.gain_per_share,
                     "total_gain": t.total_gain, "gain_pct": t.gain_pct, "own": t.own} for t in p.targets],
        "notes": p.notes, "warnings": p.warnings,
    }
