"""Pins scripts/live_lines_read.py: the token-free reader of the bot's DAILY-LINE and FLOOR-TRACKING log lines."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "live_lines_read", os.path.join(os.path.dirname(__file__), "scripts", "live_lines_read.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

D1 = ("[BOT] DAILY-LINE: 2026-12-23 acct +0.46% vs SPY +0.80% (-0.34pp) | since 05-06 -16.68% vs +0.10% (-16.78pp); "
      "30d +0.83% vs +1.65% (-0.82pp) | floor 0.64x SPY (target 0.64x) | options +$0 = fills +$0 + direction +$0 "
      "(0/0 fills priced) | opening-window blocks 0 (manager 0, POS-KILL 0) | 12-22 line -0.21% vs Alpaca close -0.19% (-0.02pp)")
D2 = ("[BOT] DAILY-LINE: 2026-12-22 acct -0.21% vs SPY -0.40% (+0.19pp) | since 05-06 -17.08% vs -0.70% (-16.38pp); "
      "30d +3.25% vs +5.49% (-2.24pp) | floor 0.52x SPY (target 0.51x) | options -$12.5 = fills +$0 + direction +$0")
T1 = ("[BOT] FLOOR-TRACKING: 2026-12-23 floor +0.56% vs rule +0.61% (0.76x of SPY +0.80%): tracking -0.05pp | last 20 of 20 "
      "sessions +0.15pp | entry 11-06 -0.72pp (in no window) | rollback trigger undetermined: tracking within 3 pp over 20 "
      "sessions (worst +0.42pp, 2026-11-23 to 2026-12-21; 13 windows); drawdown -5.99% in 33 of 63 sessions (limit -14.64%) "
      "| turnover: 2 rebalance sessions in 20 (study pace 1.9 per 20), $17474 core traded")


def test_parses_daily_line_fields():
    p = m.parse([["2026-12-23 21:23:51", D1]])
    d = p["daily"]["2026-12-23"]
    assert (d["acct_pct"], d["spy_pct"], d["floor_x"], d["floor_target_x"]) == (0.46, 0.80, 0.64, 0.64)
    assert (d["since"], d["since_acct_pct"], d["since_spy_pct"]) == ("05-06", -16.68, 0.10)
    assert d["options_usd"] == 0.0


def test_negative_options_dollars():
    assert m.parse([["t", D2]])["daily"]["2026-12-22"]["options_usd"] == -12.5


def test_parses_floor_tracking_fields():
    t = m.parse([["2026-12-23 21:23:51", T1]])["tracking"]["2026-12-23"]
    assert (t["floor_pct"], t["rule_pct"], t["target_exposure"], t["spy_pct"], t["tracking_pp"]) == (0.56, 0.61, 0.76, 0.80, -0.05)
    assert (t["window_sessions"], t["window_pp"], t["trigger"], t["worst_window_pp"]) == (20, 0.15, "undetermined", 0.42)
    assert (t["drawdown_pct"], t["drawdown_window"], t["drawdown_limit_pct"]) == (-5.99, [33, 63], -14.64)
    assert t["rebalance_sessions"] == [2, 20] and t["study_pace_per20"] == 1.9


def test_latest_line_per_date_wins_and_other_lines_ignored():
    later = D1.replace("acct +0.46%", "acct +0.50%")
    p = m.parse([["2026-12-23 22:00:00", later], ["2026-12-23 21:00:00", D1], ["x", "GET /api/diag/audit 200 :: DAILY"]])
    assert len(p["daily"]) == 1 and p["daily"]["2026-12-23"]["acct_pct"] == 0.50


def test_load_rows_accepts_connector_shape_and_bare_list():
    conn = {"rows": {"columns": [{"name": "timestamp"}, {"name": "message"}], "rows": [["t1", D1]]}}
    assert m.load_rows(conn) == [["t1", D1]]
    assert m.load_rows({"rows": [["t1", D1]]}) == [["t1", D1]]
    assert m.load_rows([{"timestamp": "t1", "message": D1}]) == [["t1", D1]]


def test_capture_and_beta_on_a_half_exposure_book():
    # account = exactly 0.5 x SPY every day -> beta 0.5; captures near 0.5 (compounding moves them slightly)
    spy = [1.0, -2.0, 0.5, 3.0, -1.0]
    rows = [[f"t{i}", f"[BOT] DAILY-LINE: 2026-12-{10+i:02d} acct {0.5*s:+.2f}% vs SPY {s:+.2f}% (x) | floor 0.50x SPY (target 0.50x)"]
            for i, s in enumerate(spy)]
    s = m.summarize(m.parse(rows))
    assert abs(s["beta_acct_on_spy"] - 0.5) < 1e-9
    assert 0.45 < s["up_capture"] < 0.55 and 0.45 < s["down_capture"] < 0.55
    assert (s["up_days"], s["down_days"]) == (3, 2)
    assert s["first"] == "2026-12-10" and s["last"] == "2026-12-14"


def test_committed_read_reproduces():
    here = os.path.dirname(__file__)
    with open(os.path.join(here, "research", "live_lines_2026-12-24.json")) as f:
        s = m.summarize(m.parse(m.load_rows(json.load(f))))
    assert s["sessions_daily"] == 19 and s["sessions_tracking"] == 19
    assert s["floor"]["worst_window_pp"] == 0.42 and s["floor"]["trigger"] == "undetermined"
    assert 0.45 <= s["beta_acct_on_spy"] <= 0.55
