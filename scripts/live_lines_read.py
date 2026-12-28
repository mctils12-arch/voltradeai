#!/usr/bin/env python3
"""live_lines_read.py — read the bot's own daily audit lines WITHOUT DIAG_TOKEN.

Why (2026-12-27 edge routine): eleven nights in a row logged "LIVE vs
BACKTEST for matured experiments: not read (no DIAG_TOKEN)". But the bot
already writes the two lines that answer it to its runtime log every
session, and Railway keeps 30 days of that log:

  [BOT] DAILY-LINE: <date> acct +x% vs SPY +y% ... | floor 0.64x SPY (target 0.64x) ...
      (server/dailyLine.ts; account vs SPY price return, the floor's held
      and target exposure in EQUITY terms)
  [BOT] FLOOR-TRACKING: <date> floor +a% vs rule +b% (E x of SPY +c%): tracking ...
      (server/floorTracking.ts; the vol-managed floor's realized return vs
      its own rule, the pre-registered rollback trigger, turnover)

A session reads them with the Railway connector (READ-ONLY, runtime logs
only, no variables or secrets):
    railql-query  logs{"[BOT] DAILY"}   and   logs{"[BOT] FLOOR"}
over the last 30 days, saves the rows as JSON ({"rows": [[timestamp,
message], ...]} — the connector's own rows shape or a bare list both work),
and runs:

    python3 scripts/live_lines_read.py research/live_lines_<date>.json [out.json]

MEASUREMENT READ ONLY: it parses what the bot already measured and
summarizes it; it defines no new metric of the strategy. The summary adds
capture ratios (the account's compounded return on SPY's up days / down
days, divided by SPY's) and an OLS beta of the account on SPY — plain
descriptive statistics of the logged daily returns.
"""
from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

NUM = r"([+-]?\d+(?:\.\d+)?)"

DAILY_RE = re.compile(
    r"DAILY-LINE: (\d{4}-\d{2}-\d{2}) acct " + NUM + r"% vs SPY " + NUM + r"%"
    r".*?\| floor " + NUM + r"x SPY \(target " + NUM + r"x\)")
SINCE_RE = re.compile(r"since (\d{2}-\d{2}) " + NUM + r"% vs " + NUM + r"%")
OPTIONS_RE = re.compile(r"\| options ([+-])\$(\d+(?:\.\d+)?)")

TRACK_RE = re.compile(
    r"FLOOR-TRACKING: (\d{4}-\d{2}-\d{2}) floor " + NUM + r"% vs rule " + NUM + r"% \("
    + NUM + r"x of SPY " + NUM + r"%\): tracking " + NUM + r"pp \| last (\d+) of 20 sessions " + NUM + r"pp")
TRIGGER_RE = re.compile(r"rollback trigger (\w+)")
WORST_RE = re.compile(r"worst " + NUM + r"pp")
DD_RE = re.compile(r"drawdown " + NUM + r"% in (\d+) of (\d+) sessions \(limit " + NUM + r"%\)")
TURN_RE = re.compile(r"turnover: (\d+) rebalance sessions in (\d+) \(study pace " + NUM + r" per 20\)")


def load_rows(obj: Any) -> list[list[str]]:
    """Accept the connector's result ({"rows": {"rows": [...]}}), {"rows": [...]}, or a bare list."""
    if isinstance(obj, dict):
        r = obj.get("rows")
        if isinstance(r, dict):
            r = r.get("rows")
        obj = r
    if not isinstance(obj, list):
        raise ValueError("no rows found")
    out = []
    for row in obj:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            out.append([str(row[0]), str(row[1])])
        elif isinstance(row, dict) and "message" in row:
            out.append([str(row.get("timestamp", "")), str(row["message"])])
    return out


def parse(rows: list[list[str]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per session date, the LATEST line of each kind (a line can be rewritten after a restart)."""
    daily: dict[str, dict[str, Any]] = {}
    track: dict[str, dict[str, Any]] = {}
    for ts, msg in sorted(rows, key=lambda r: r[0]):
        m = DAILY_RE.search(msg)
        if m:
            d = {"date": m.group(1), "acct_pct": float(m.group(2)), "spy_pct": float(m.group(3)),
                 "floor_x": float(m.group(4)), "floor_target_x": float(m.group(5)), "logged_at": ts}
            s = SINCE_RE.search(msg)
            if s:
                d["since"] = s.group(1); d["since_acct_pct"] = float(s.group(2)); d["since_spy_pct"] = float(s.group(3))
            o = OPTIONS_RE.search(msg)
            if o:
                d["options_usd"] = float(o.group(2)) * (-1 if o.group(1) == "-" else 1)
            daily[d["date"]] = d
            continue
        m = TRACK_RE.search(msg)
        if m:
            t = {"date": m.group(1), "floor_pct": float(m.group(2)), "rule_pct": float(m.group(3)),
                 "target_exposure": float(m.group(4)), "spy_pct": float(m.group(5)),
                 "tracking_pp": float(m.group(6)), "window_sessions": int(m.group(7)),
                 "window_pp": float(m.group(8)), "logged_at": ts}
            g = TRIGGER_RE.search(msg)
            t["trigger"] = g.group(1) if g else None
            w = WORST_RE.search(msg)
            t["worst_window_pp"] = float(w.group(1)) if w else None
            dd = DD_RE.search(msg)
            if dd:
                t["drawdown_pct"] = float(dd.group(1)); t["drawdown_window"] = [int(dd.group(2)), int(dd.group(3))]
                t["drawdown_limit_pct"] = float(dd.group(4))
            tu = TURN_RE.search(msg)
            if tu:
                t["rebalance_sessions"] = [int(tu.group(1)), int(tu.group(2))]; t["study_pace_per20"] = float(tu.group(3))
            track[t["date"]] = t
    return {"daily": daily, "tracking": track}


def compound(pcts: list[float]) -> float:
    w = 1.0
    for p in pcts:
        w *= 1 + p / 100
    return (w - 1) * 100


def beta(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx


def summarize(parsed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    daily = [parsed["daily"][k] for k in sorted(parsed["daily"])]
    track = [parsed["tracking"][k] for k in sorted(parsed["tracking"])]
    out: dict[str, Any] = {"sessions_daily": len(daily), "sessions_tracking": len(track)}
    if daily:
        a = [d["acct_pct"] for d in daily]; s = [d["spy_pct"] for d in daily]
        up = [(x, y) for x, y in zip(s, a) if x > 0]; dn = [(x, y) for x, y in zip(s, a) if x < 0]
        acct_c, spy_c = compound(a), compound(s)
        up_cap = (compound([y for _, y in up]) / compound([x for x, _ in up])) if up and compound([x for x, _ in up]) else None
        dn_cap = (compound([y for _, y in dn]) / compound([x for x, _ in dn])) if dn and compound([x for x, _ in dn]) else None
        out.update({
            "first": daily[0]["date"], "last": daily[-1]["date"],
            "acct_compound_pct": round(acct_c, 2), "spy_compound_pct": round(spy_c, 2),
            "acct_minus_spy_pp": round(acct_c - spy_c, 2),
            "beta_acct_on_spy": None if beta(s, a) is None else round(beta(s, a), 3),
            "up_capture": None if up_cap is None else round(up_cap, 3),
            "down_capture": None if dn_cap is None else round(dn_cap, 3),
            "up_days": len(up), "down_days": len(dn),
            "mean_floor_x": round(sum(d["floor_x"] for d in daily) / len(daily), 3),
            "mean_floor_target_x": round(sum(d["floor_target_x"] for d in daily) / len(daily), 3),
            "last_since": {k: daily[-1].get(k) for k in ("since", "since_acct_pct", "since_spy_pct")},
            "options_usd_total": round(sum(d.get("options_usd", 0.0) for d in daily), 2),
        })
    if track:
        last = track[-1]
        out["floor"] = {
            "max_abs_session_tracking_pp": round(max(abs(t["tracking_pp"]) for t in track), 2),
            "floor_compound_pct": round(compound([t["floor_pct"] for t in track]), 2),
            "rule_compound_pct": round(compound([t["rule_pct"] for t in track]), 2),
            "last_window_pp": last["window_pp"], "worst_window_pp": last.get("worst_window_pp"),
            "trigger": last.get("trigger"), "drawdown_pct": last.get("drawdown_pct"),
            "drawdown_window": last.get("drawdown_window"), "drawdown_limit_pct": last.get("drawdown_limit_pct"),
            "rebalance_sessions": last.get("rebalance_sessions"), "study_pace_per20": last.get("study_pace_per20"),
        }
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__); return 2
    with open(argv[1]) as f:
        rows = load_rows(json.load(f))
    parsed = parse(rows)
    summ = summarize(parsed)
    print(json.dumps(summ, indent=2))
    if len(argv) > 2:
        with open(argv[2], "w") as f:
            json.dump({"summary": summ, **{k: [v[d] for d in sorted(v)] for k, v in parsed.items()}}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
