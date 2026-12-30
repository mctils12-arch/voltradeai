"""The trade planner refuses inputs it can't plan with, in one line, and its figures are the plan's own (2026-12-28)."""
import base64
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphadesk"))
from alphadesk import __main__ as cli, planner  # noqa: E402
from alphadesk.models import OptionsSnapshot, Quote  # noqa: E402


class Prices:
    price, hv, at = 100.0, 0.32, None
    def quote(self, t): return Quote(t, self.price, traded_at=self.at)
    def options(self, t): return OptionsSnapshot(t, hv_30d=self.hv)


@pytest.fixture
def plan(monkeypatch, capsys):
    provider = Prices()
    monkeypatch.setattr(cli, "make_provider", lambda force_sample=False: provider)
    def run(price=100.0, hv=0.32, **typed):
        provider.price, provider.hv = price, hv
        payload = {"ticker": "X", "account_value": 10000, "risk_pct": 0.01, **typed}
        code = cli.main(["plan", "--payload", base64.b64encode(json.dumps(payload).encode()).decode()])
        out = json.loads(capsys.readouterr().out)
        assert (code == 1) == ("error" in out)
        return out
    return run


@pytest.mark.parametrize("typed,says", [
    ({"risk_pct": 0}, "more than 0% and no more than 100%"), ({"risk_pct": None}, "more than 0%"), ({"risk_pct": ""}, "more than 0%"),
    ({"risk_pct": -0.01}, "more than 0%"), ({"risk_pct": 1.2}, "no more than 100%"), ({"risk_pct": "nan"}, "more than 0%"),
    ({"account_value": 0}, "Enter your account value"), ({"account_value": None}, "Enter your account value"),
    ({"entry": -5}, "entry price must be a price above $0"), ({"stop": 0}, "stop must be a price above $0"),
    ({"target_price": -1}, "target must be a price above $0"), ({"stop_atr_mult": -2}, "more than 0 daily moves"),
    ({"stop": 110}, "A long trade needs its stop below the entry price of $100.00. Yours is $110.00."),
    ({"stop": 90, "direction": "short"}, "A short trade needs its stop above the entry price of $100.00."),
    ({"stop": 100}, "too close to the entry price"),
])
def test_inputs_that_cannot_be_planned_are_refused_in_one_line(plan, typed, says):
    out = plan(**typed)
    assert set(out) == {"error"} and says in out["error"] and "\n" not in out["error"]


def test_no_whole_share_is_said_plainly(plan):
    out = plan(price=500.0, account_value=100, stop=450)
    assert out["error"].startswith("X is too expensive for that risk. One share could lose $50.00 at the stop, and 1% of your account is $1.00.")


def test_the_visitors_own_target_is_marked_and_the_rest_are_not(plan):
    out = plan(stop=90, target_price=137)
    assert [t["price"] for t in out["targets"] if t["own"]] == [137.0] and out["reward_risk"] == 3.7
    assert len(out["targets"]) == 4 and not any(t["own"] for t in plan(stop=90)["targets"])


def test_a_short_never_has_a_target_at_or_below_zero(plan):
    out = plan(price=10.0, stop=14, direction="short")
    assert [t["price"] for t in out["targets"]] == [6.0, 2.0] and any("Left out 3R" in n for n in out["notes"])
    exact = plan(price=10.0, stop=15, direction="short")
    assert [t["price"] for t in exact["targets"]] == [5.0]
    none = plan(price=10.0, stop=25, direction="short")
    assert none["targets"] == [] and none["reward_risk"] is None and none["shares"] > 0


def test_the_loss_at_the_stop_is_the_shares_times_the_distance(plan):
    out = plan(stop=93)  # $100 budget, $7 a share: 14 shares
    assert (out["shares"], out["risk_amount"]) == (14, 98.0)
    assert plan(stop=99.9)["shares"] == 1000  # 100 / 0.1 is 999.99... in floating point


def test_a_low_priced_stock_keeps_a_stop_apart_from_its_entry(plan):
    out = plan(price=0.08, hv=0.32)
    assert out["entry"] == 0.08 and out["stop"] == 0.0768 and out["per_share_risk"] == 0.0032 and out["live_price"] == 0.08
    assert planner.suggest_stop(0.08, 0.02) == 0.0768 and planner.suggest_stop(100.0, 0.02) == 96.0
    assert "too close to $0 for this automatic stop" in plan(price=0.08, hv=9.0)["error"]


def test_money_shows_the_decimals_a_price_has():
    assert [planner.money(x) for x in (0.0768, 0.08, 1234.5)] == ["$0.0768", "$0.08", "$1,234.50"]


def test_the_last_price_carries_the_day_it_traded_in_new_york(plan, monkeypatch):
    assert plan()["live_price_day"] is None
    monkeypatch.setattr(Prices, "at", "2026-12-25T00:59:59.123456789Z")
    assert plan()["live_price_day"] == "2026-12-24"
