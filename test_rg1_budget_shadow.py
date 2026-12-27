"""
rg1 (2026-12-24, research/rg1_budget_shadow_2026-12-24.md; [RULE-REVIEW] counterfactual
logging): the stock sizer's counterfactual row records what min(1, risk_budget) would have
sized in place of the engine's exposure_multiplier, and scripts/rg1_budget_shadow_judge.py
judges those entries by the pre-registered rule. Logging only: no sizing decision changes.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import regime_engine as re_

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import rg1_budget_shadow_judge as j  # noqa: E402

TODAY = "2026-12-24"
ON = {"VOLTRADE_REGIME_ENGINE": "1", "VOLTRADE_REGIME_BUDGET": "1"}
CRISIS = {"as_of": "2026-12-23", "composite_regime": "CRISIS", "legacy_label": "PANIC", "exposure_multiplier": 0.0,
          "allowed_strategies": [], "params_version": re_.PARAMS_VERSION, "risk_budget": 0.8125,
          "risk_budget_detail": {"budget": 0.8125, "band": "normal"}}
BLOCKED = {"multiplier": 0.0, "source": "engine", "stale": False, "applied": True}


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "cf.jsonl")
        re_._CF.update(day=None, keys=set(), rows=0, dropped=0)
        re_._STATE_CACHE.update(at=0.0, state=None)
        self._p = patch("regime_engine._cf_path", return_value=self.path)
        self._p.start()

    def tearDown(self):
        self._p.stop()
        self.tmp.cleanup()
        re_._CF.update(day=None, keys=set(), rows=0, dropped=0)
        re_._STATE_CACHE.update(at=0.0, state=None)
        re_.COUNTERFACTUAL_PARAMS["budget_shadow"] = True


class TestBlock(unittest.TestCase):
    def test_disagrees_only_when_engine_blocks_and_fresh_budget_would_not(self):
        b = re_.budget_shadow_block(CRISIS, BLOCKED, ON, TODAY)
        self.assertEqual((b["multiplier"], b["engine_blocks"], b["would_block"], b["stale"], b["disagrees"]),
                         (0.8125, True, False, False, True))
        # the engine did not block: nothing to disagree with
        b = re_.budget_shadow_block(CRISIS, {"multiplier": 0.5, "applied": True}, ON, TODAY)
        self.assertFalse(b["engine_blocks"] or b["disagrees"])
        # the sleeve's flag off (applied False): the live rule did not block, so no rg1 entry
        self.assertFalse(re_.budget_shadow_block(CRISIS, {"multiplier": 0.0, "applied": False}, ON, TODAY)["disagrees"])
        # a zero budget blocks too: both rules agree
        b = re_.budget_shadow_block({**CRISIS, "risk_budget": 0.0}, BLOCKED, ON, TODAY)
        self.assertTrue(b["would_block"] and not b["disagrees"])
        # a budget above 1 is clamped
        self.assertEqual(re_.budget_shadow_block({**CRISIS, "risk_budget": 1.4}, BLOCKED, ON, TODAY)["multiplier"], 1.0)

    def test_stale_budget_never_counts(self):
        b = re_.budget_shadow_block(CRISIS, BLOCKED, ON, "2027-01-29")
        self.assertTrue(b["stale"])
        self.assertFalse(b["disagrees"])
        self.assertFalse(re_.budget_shadow_block({**CRISIS, "stale": True}, BLOCKED, ON, TODAY)["disagrees"])

    def test_no_budget_no_block(self):
        st = {k: v for k, v in CRISIS.items() if k != "risk_budget"}
        self.assertIsNone(re_.budget_shadow_block(st, BLOCKED, ON, TODAY))


class TestRow(Base):
    def test_stock_row_carries_the_column_and_names_the_shadow_bucket(self):
        self.assertTrue(re_.counterfactual_sizing("stock", "AMD", {"multiplier": 0.6}, dict(BLOCKED), "s",
                                                  ticker="AMD", env=ON, loader=lambda: CRISIS, today=TODAY))
        (r,) = rows(self.path)
        self.assertEqual(r["budget_shadow"]["disagrees"], True)
        self.assertEqual(r["budget_shadow"]["multiplier"], 0.8125)
        self.assertEqual(r["shadow_decision"], "rejected_sizing")
        self.assertEqual(r["engine"]["multiplier"], 0.0)   # the live block is what was logged as engine

    def test_engine_not_blocking_has_no_shadow_bucket(self):
        st = {**CRISIS, "composite_regime": "STRESSED", "exposure_multiplier": 0.5}
        re_.counterfactual_sizing("stock", "AMD", {"multiplier": 0.6},
                                  {"multiplier": 0.5, "source": "engine", "stale": False}, "s",
                                  ticker="AMD", env=ON, loader=lambda: st, today=TODAY)
        (r,) = rows(self.path)
        self.assertIsNone(r["shadow_decision"])
        self.assertFalse(r["budget_shadow"]["disagrees"])

    def test_other_sleeves_and_the_off_switch_keep_the_old_row(self):
        re_.counterfactual_sizing("tier1", "tier1", {"multiplier": 0.85}, None, "s", env=ON, loader=lambda: CRISIS, today=TODAY)
        re_.COUNTERFACTUAL_PARAMS["budget_shadow"] = False
        re_._STATE_CACHE.update(at=0.0, state=None)
        re_.counterfactual_sizing("stock", "AMD", {"multiplier": 0.6}, dict(BLOCKED), "s",
                                  ticker="AMD", env=ON, loader=lambda: CRISIS, today=TODAY)
        a, b = rows(self.path)
        for r in (a, b):
            self.assertNotIn("budget_shadow", r)
            self.assertIsNone(r["shadow_decision"])

    def test_sizer_output_unchanged_by_the_column(self):
        # the column is written inside counterfactual_sizing, which returns only whether it wrote:
        # the stock sizer's call site discards it, so its result cannot depend on the column.
        src = open(os.path.join(ROOT, "position_sizing.py")).read()
        i = src.index("_re_sz.counterfactual_sizing(")
        self.assertNotIn("=", src[src.rfind("\n", 0, i):i])


SHADOW = [
    {"ticker": "AMD", "timestamp": "2026-12-28T15:00:00+00:00", "decision": "rejected_sizing",
     "decision_reason": "sizing: regime engine: exposure 0 in CRISIS (as_of 2026-12-24) — no new discretionary risk",
     "outcomes": {"+5d": {"return_pct": 1.0}, "+20d": {"return_pct": 4.0}}},
    {"ticker": "NVDA", "timestamp": "2026-12-28T15:01:00+00:00", "decision": "rejected_sizing",
     "decision_reason": "sizing: regime engine: exposure 0 in CRISIS", "outcomes": {"+20d": {"return_pct": -2.0}}},
    # a different refusal reason on the same name and day does not join
    {"ticker": "MSFT", "timestamp": "2026-12-28T15:00:00+00:00", "decision": "rejected_sizing",
     "decision_reason": "sizing: Negative expectancy", "outcomes": {"+20d": {"return_pct": 9.0}}},
    {"ticker": "TSLA", "timestamp": "2026-12-29T15:00:00+00:00", "decision": "rejected_sizing",
     "decision_reason": "sizing: regime engine: exposure 0", "outcomes": {"+20d": None}},
]


def cf_row(t, d, disagrees=True, sleeve="stock"):
    return {"kind": "sizing", "sleeve": sleeve, "ticker": t, "key": t, "date": d,
            "budget_shadow": {"disagrees": disagrees, "budget": 0.8}}


class TestJudge(unittest.TestCase):
    def test_entries_and_join(self):
        cf = [cf_row("AMD", "2026-12-28"), cf_row("AMD", "2026-12-28"), cf_row("NVDA", "2026-12-28"),
              cf_row("MSFT", "2026-12-28"), cf_row("TSLA", "2026-12-29"), cf_row("IBM", "2026-12-29"),
              cf_row("ORCL", "2026-12-29", disagrees=False), cf_row("tier1", "2026-12-29", sleeve="tier1")]
        e = j.rg1_entries(cf)
        self.assertEqual(sorted(e), [("AMD", "2026-12-28"), ("IBM", "2026-12-29"), ("MSFT", "2026-12-28"),
                                     ("NVDA", "2026-12-28"), ("TSLA", "2026-12-29")])
        joined, counts = j.join(e, SHADOW)
        self.assertEqual(counts, {"entries": 5, "no_shadow_record": 2, "no_outcome": 1, "joined": 2})
        self.assertEqual([(x["ticker"], x["ret20"], x["ret5"]) for x in joined], [("AMD", 4.0, 1.0), ("NVDA", -2.0, None)])

    def test_spy_forward_never_reads_past_the_window(self):
        spy = {f"2027-01-{d:02d}": 100.0 + d for d in range(1, 31)}
        self.assertAlmostEqual(j.spy_forward(spy, "2027-01-01", 20), (121 / 101 - 1) * 100)
        # an entry on a non-trading day uses the last close before it
        self.assertAlmostEqual(j.spy_forward({"2027-01-01": 100.0, "2027-01-04": 110.0}, "2027-01-02", 1), 10.0)
        # not enough sessions after the entry yet: no number
        self.assertIsNone(j.spy_forward(spy, "2027-01-15", 20))
        # adding later closes never changes an answered window
        more = {**spy, "2027-02-01": 999.0}
        self.assertEqual(j.spy_forward(spy, "2027-01-01", 20), j.spy_forward(more, "2027-01-01", 20))

    def test_a_day_is_one_draw_and_costs_come_off(self):
        spy = {f"2027-01-{d:02d}": 100.0 for d in range(1, 31)}
        joined = [{"day": "2027-01-02", "ret20": 4.0}, {"day": "2027-01-02", "ret20": -2.0},
                  {"day": "2027-01-03", "ret20": 1.0}]
        dm = j.day_means(joined, spy)
        self.assertEqual([d["n"] for d in dm], [2, 1])
        self.assertAlmostEqual(dm[0]["net"], 1.0 - j.COST_PCT)
        self.assertAlmostEqual(dm[1]["excess"], 1.0 - j.COST_PCT)

    def test_verdicts(self):
        mk = lambda xs: [{"day": f"d{i:02d}", "n": 1, "net": x, "spy": 1.0, "excess": x - 1.0} for i, x in enumerate(xs)]
        self.assertEqual(j.judge([])["verdict"], "INSUFFICIENT")
        self.assertEqual(j.judge(mk([5.0] * 14), n_boot=200)["verdict"], "INSUFFICIENT")
        r = j.judge(mk([3.0, 4.0, 2.5, 3.5] * 4), n_boot=500)
        self.assertEqual(r["verdict"], "PASS")
        self.assertTrue(r["priors"]["P1_beats_cash"] and r["priors"]["P2_beats_spy"])
        # beats cash but not SPY: FAIL, P1 true, P2 false
        r = j.judge(mk([0.5, 0.8, 0.3, 0.6] * 4), n_boot=500)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual((r["priors"]["P1_beats_cash"], r["priors"]["P2_beats_spy"]), (True, False))
        # the rule is the pre-registration's
        self.assertEqual((j.MIN_DAYS, j.COST_PCT, j.N_BOOT, j.SEED, j.HORIZON), (15, 0.10, 10000, 20261224, "+20d"))

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            cf, sh, sp, out = (os.path.join(d, x) for x in ("cf.jsonl", "s.json", "spy.json", "out.json"))
            with open(cf, "w") as f:
                f.write(json.dumps(cf_row("AMD", "2026-12-28")) + "\n")
            json.dump({"records": SHADOW}, open(sh, "w"))
            json.dump({f"2026-12-{d:02d}": 100.0 for d in range(1, 32)} | {f"2027-01-{d:02d}": 102.0 for d in range(1, 32)},
                      open(sp, "w"))
            self.assertEqual(j.main(["x", "--cf", cf, "--shadow", sh, "--spy", sp, out]), 0)
            res = json.load(open(out))
            self.assertEqual(res["join"]["joined"], 1)
            self.assertEqual(res["join"]["torn_cf_lines"], 0)
            self.assertEqual(res["result"]["verdict"], "INSUFFICIENT")

    def test_a_torn_line_is_counted_not_swallowed(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cf.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps(cf_row("AMD", "2026-12-28")) + "\n" + '{"kind": "siz' + "\n")
            bad = {}
            self.assertEqual(len(j.read_jsonl([p], bad)), 1)
            self.assertEqual(bad, {"torn_lines": 1})


if __name__ == "__main__":
    unittest.main()
