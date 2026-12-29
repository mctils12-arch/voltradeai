#!/usr/bin/env python3
"""data_route_sweep.py — ask every parameterless GET /api/data/* route once and
say which ones fail, hang or crawl ([PIPELINE] tooling, 2026-12-09).

WHY: a hand sweep of production on 2026-12-09 found three defects nothing else
watched: a public route that could start a billable Google session
(/api/data/3dtiles/root) and two routes that took 26 s to the first byte after
every deploy (/api/data/aircraft/hexes, /api/data/fleet-utilization). EDGE
DOCTRINE 3: the second time a sweep is done by hand, it becomes a script.

WHAT IT ASKS: the route list is read from the SOURCE, never kept by hand:
every `app.get("/api/data/...")` / `app.get("/api/v1/data/...")` in
server/*.ts (not tests) whose path has no ':' or '*'.

WHAT IT NEVER ASKS (the skip list), each with its reason:
  - routes gated by middleware (requireOwner, requireAuth, requirePro,
    ownerOrDiag's `gate`, adminGuard) or by a check inside the handler
    (requireOwner(, checkDiagToken(, adminGuard(, requireApiKey(): asked
    without credentials they answer 401/403, which says nothing, and some of
    them spend money once authorised;
  - the SKIP table below: routes that call a paid or quota-limited upstream
    per request, carry a budget ledger, or change server state on a GET.
A ratchet test (test_data_route_sweep.py) flags every route whose handler
mentions an upstream fetch, a budget or a ledger, and requires it to be on
the skip list or in REVIEWED_SAFE with a reason.

MODES:
  --dry-run (default)  print the routes and the skips; makes NO request.
  --run --base URL     GET each route once, one at a time, with a pause
                       between requests; reads /api/health once first for the
                       server's uptime (to tell a boot-time "warming" 503 from
                       a failure). DIAG_TOKEN in the environment is sent
                       along; without it the data routes answer 401.

VERDICTS per route: ok, slow (first byte over --slow-s), timeout, 5xx,
warming (503 + Retry-After within 15 min of the server's boot), 4xx-odd (a
4xx other than 400/401/403/404). Exit 1 if any 5xx (not warming), timeout or
slow; 0 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = "route-sweep/1.0"
WARMUP_S = 15 * 60

ROUTE_RE = re.compile(r"\b(?:app|router)\.get\(\s*([\"'`])(/api/(?:v1/)?data/[^\"'`]*)\1")
MIDDLEWARE_GATES = {"requireOwner", "requireAuth", "requirePro", "gate", "ownerOrDiag", "adminGuard"}
HANDLER_GATE_RE = re.compile(r"\b(requireOwner|requireAuth|requirePro|checkDiagToken|adminGuard|requireApiKey)\(")
# what a route that may spend money or change state looks like in its handler
SPEND_RE = re.compile(r"\bfetch\(|\bbudget\b|Budget|\bledger\b|authorizeRoot|OPENWEATHERMAP_KEY|GOOGLE_MAPS_API_KEY"
                      r"|ANTHROPIC|InBackground\(|lastGlobalRequestAt")

# Never asked, whatever the code shows. Each entry says why.
SKIP: Dict[str, str] = {
    "/api/data/3dtiles/root": "starts a billable Google Photorealistic 3D Tiles session (budget ledger); owner-only",
    "/api/data/3dtiles/proxy": "proxies Google map tiles per request; owner-only",
    "/api/data/aircraft": "with no bbox it refreshes the whole world against the ADS-B provider chain, whose daily quotas are budgeted",
    "/api/data/aircraft/global": "marks the worldwide feed as wanted (lastGlobalRequestAt), which drives the failover sweep against the ADS-B providers",
    "/api/data/weather/global/status": "calls OpenWeatherMap (free key, 60 calls/min) whenever its 5-min cache is cold",
    "/api/data/weather/grid": "calls OpenWeatherMap per point under a shared per-minute budget (it answers 400 without a bbox, but it is a budgeted upstream)",
}

# Flagged by SPEND_RE but read-only: reviewed, with the reason.
REVIEWED_SAFE: Dict[str, str] = {
    "/api/data/air-quality": "at most one shared refresh of 16 free calls every 55 min, inside a persisted 300-a-day cap (free tier 10,000 a month)",
    "/api/data/3dtiles/status": "public, spends nothing: reads the root ledger and the last-attempt file",
    "/api/data/dtcc-swaps": "serves the DTCC poller's cache; `budget` is a report field",
    "/api/data/trains": "per-request fetch from free, keyless rail feeds (Digitraffic, Entur), single-flight and cached",
    "/api/data/dossier": "with no lat/lon it calls nothing upstream (the FEMA and CDC lookups need a point)",
    "/api/data/vessels/find": "reads only the vessel positions already held (no upstream, no AIS socket redial); with no q it answers 400",
    "/api/data/aircraft/group":"reads only the worldwide snapshot already held (no upstream, no demand mark); with no prefix it answers 400",
}


@dataclass
class Route:
    path: str
    file: str
    line: int
    skip: Optional[str] = None
    flagged: bool = False


_REGEX_PREV = set("(,=:[!&|?{};+-*%<>~^")


def call_extent(src: str, open_paren: int) -> int:
    """Index just past the ')' that closes the call opened at src[open_paren]
    (a small JS/TS scanner: strings, template literals with ${...}, comments
    and regex literals are skipped, so a ')' inside them never closes the call)."""
    i, n = open_paren, len(src)
    depth = 0
    stack: List[str] = []  # "tpl" while inside a template literal, "${" for its expressions
    last_sig = ""
    while i < n:
        c = src[i]
        if stack and stack[-1] == "tpl":
            if c == "\\":
                i += 2
                continue
            if c == "`":
                stack.pop()
                last_sig = "`"
            elif c == "$" and src.startswith("${", i):
                stack.append("${")
                i += 2
                continue
            i += 1
            continue
        if c in " \t\r\n":
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            i = j + 1
            last_sig = c
            continue
        if c == "`":
            stack.append("tpl")
            i += 1
            continue
        if c == "/" and (last_sig in _REGEX_PREV or last_sig == "" or re.search(r"\b(return|typeof|case)\s*$", src[max(0, i - 12):i])):
            j, in_class = i + 1, False
            while j < n and src[j] != "\n":
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "[":
                    in_class = True
                elif src[j] == "]":
                    in_class = False
                elif src[j] == "/" and not in_class:
                    break
                j += 1
            i = j + 1
            last_sig = "/"
            continue
        if c == "{" and stack and stack[-1] == "${":
            stack.append("{")
        elif c == "}" and stack and stack[-1] in ("${", "{"):
            stack.pop()
            last_sig = "}"
            i += 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        last_sig = c if not (c.isalnum() or c == "_" or c == "$") else "a"
        i += 1
    return n


def blank_comments(src: str) -> str:
    """The source with every // and /* */ comment replaced by spaces (newlines
    kept, so line numbers hold). Strings, template literals and regex
    literals are respected, so "image/*" or a URL's // is never a comment.
    A route written in a comment is not a route (the TypeScript parser in
    server/dataRouteSweep.test.ts does not see it either)."""
    out = list(src)
    i, n = 0, len(src)
    last_sig = ""
    tpl_depth: List[int] = []  # brace depth inside each open ${ ... }
    in_tpl = False
    while i < n:
        c = src[i]
        if in_tpl:
            if c == "\\":
                i += 2
                continue
            if c == "`":
                in_tpl = False
                last_sig = "`"
            elif src.startswith("${", i):
                tpl_depth.append(0)
                in_tpl = False
                i += 2
                continue
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
            continue
        if c in " \t\r\n":
            i += 1
            continue
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            i = j + 1
            last_sig = c
            continue
        if c == "`":
            in_tpl = True
            i += 1
            continue
        if tpl_depth:
            if c == "{":
                tpl_depth[-1] += 1
            elif c == "}":
                if tpl_depth[-1] == 0:
                    tpl_depth.pop()
                    in_tpl = True
                    i += 1
                    continue
                tpl_depth[-1] -= 1
        if c == "/" and (last_sig in _REGEX_PREV or last_sig == "" or re.search(r"\b(return|typeof|case)\s*$", src[max(0, i - 12):i])):
            j, in_class = i + 1, False
            while j < n and src[j] != "\n":
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "[":
                    in_class = True
                elif src[j] == "]":
                    in_class = False
                elif src[j] == "/" and not in_class:
                    break
                j += 1
            i = j + 1
            last_sig = "/"
            continue
        last_sig = c if not (c.isalnum() or c == "_" or c == "$") else "a"
        i += 1
    return "".join(out)


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*[\s\S]*?\*/", " ", src)
    return re.sub(r"(^|[^:\\])//[^\n]*", r"\1", src)


def _middleware(call_text: str) -> List[str]:
    """Identifiers between the path literal and the handler: app.get(path, a, b, async (req...)"""
    m = re.match(r"\s*,((?:\s*[A-Za-z_][\w.]*\s*,)+)", call_text)
    if not m:
        return []
    return [x.strip() for x in m.group(1).split(",") if x.strip()]


def discover(root: str = ROOT) -> List[Route]:
    """Every parameterless GET /api/data/* and /api/v1/data/* route in server/*.ts, first registration wins."""
    out: List[Route] = []
    seen = set()
    for f in sorted(glob.glob(os.path.join(root, "server", "*.ts"))):
        if f.endswith(".test.ts"):
            continue
        src = blank_comments(open(f, encoding="utf-8", errors="ignore").read())
        for m in ROUTE_RE.finditer(src):
            path = m.group(2)
            if ":" in path or "*" in path or "${" in path or path in seen:
                continue
            seen.add(path)
            end = call_extent(src, src.index("(", m.start()))
            body = _strip_comments(src[m.end():end])
            r = Route(path=path, file=os.path.relpath(f, root), line=src.count("\n", 0, m.start()) + 1)
            gates = [g for g in _middleware(src[m.end():m.end() + 200]) if g.split(".")[-1] in MIDDLEWARE_GATES]
            inner = HANDLER_GATE_RE.search(body)
            if path in SKIP:
                r.skip = SKIP[path]
            elif gates:
                r.skip = f"gated by {', '.join(gates)}: asked without credentials it answers 401/403"
            elif inner:
                r.skip = f"checks {inner.group(1)}() in the handler: asked without credentials it answers 401/403"
            r.flagged = bool(SPEND_RE.search(body))
            out.append(r)
    return out


@dataclass
class Result:
    path: str
    status: Optional[int] = None
    ttfb_s: Optional[float] = None
    total_s: Optional[float] = None
    bytes: int = 0
    retry_after: Optional[str] = None
    error: Optional[str] = None
    verdict: str = "ok"
    asked_at: float = 0.0


def fetch_one(url: str, timeout_s: float, opener=None) -> Result:
    """GET one URL: status, time to first byte, total time, bytes, Retry-After.
    The whole exchange is bounded by timeout_s (a body that trickles past it is a timeout)."""
    res = Result(path=url)
    t0 = time.monotonic()
    res.asked_at = time.time()
    req = urllib.request.Request(url, headers=_headers(**{"Accept-Encoding": "identity"}), method="GET")
    op = opener or urllib.request.build_opener(_OwnHostToken)
    try:
        try:
            resp = op.open(req, timeout=timeout_s)
        except urllib.error.HTTPError as e:
            resp = e
        res.ttfb_s = round(time.monotonic() - t0, 3)
        res.status = resp.status if hasattr(resp, "status") else resp.code
        res.retry_after = resp.headers.get("Retry-After") if resp.headers else None
        n = 0
        while True:
            if time.monotonic() - t0 > timeout_s:
                res.error = "body not finished within the timeout"
                break
            chunk = resp.read(65536)
            if not chunk:
                break
            n += len(chunk)
        res.bytes = n
        try:
            resp.close()
        except Exception as e:  # closing a half-read response may raise; the measurement is already taken
            res.error = res.error or f"close: {type(e).__name__}"
    except Exception as e:  # connection refused, DNS, socket timeout: the route did not answer
        res.error = f"{type(e).__name__}: {e}"[:200]
    res.total_s = round(time.monotonic() - t0, 3)
    return res


def verdict(r: Result, slow_s: float, timeout_s: float, boot_epoch: Optional[float]) -> str:
    if r.status is None or (r.error and "timeout" in r.error.lower()) or (r.total_s or 0) > timeout_s:
        return "timeout"
    if r.status >= 500:
        if r.status == 503 and r.retry_after is not None:
            if boot_epoch is None:
                return "5xx (warming? boot time unknown)"
            if r.asked_at - boot_epoch <= WARMUP_S:
                return "warming"
        return "5xx"
    if r.ttfb_s is not None and r.ttfb_s > slow_s:
        return "slow"
    if 400 <= r.status < 500 and r.status not in (400, 401, 403, 404):
        return "4xx-odd"
    return "ok"


FAILING = ("5xx", "timeout", "slow")


def exit_code(results: List[Result]) -> int:
    return 1 if any(r.verdict.startswith(FAILING) for r in results) else 0


class _OwnHostToken(urllib.request.HTTPRedirectHandler):
    """The operator's token goes to the site alone, never on to a redirect's other host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("X-diag-token")
        return new


def _headers(**more) -> Dict[str, str]:
    """The data routes and the full /api/health answer need an account or DIAG_TOKEN."""
    token = os.environ.get("DIAG_TOKEN")
    return {"User-Agent": UA, **more, **({"X-diag-token": token} if token else {})}


def boot_time(base: str, timeout_s: float, opener=None) -> Optional[float]:
    """The server's boot time from /api/health's checks.server.uptime_s, or None."""
    req = urllib.request.Request(base.rstrip("/") + "/api/health", headers=_headers())
    op = opener or urllib.request.build_opener(_OwnHostToken)
    try:
        try:
            resp = op.open(req, timeout=timeout_s)
        except urllib.error.HTTPError as e:
            resp = e
        doc = json.loads(resp.read().decode("utf-8", "replace"))
        up = doc.get("checks", {}).get("server", {}).get("uptime_s")
        return time.time() - float(up) if isinstance(up, (int, float)) else None
    except Exception:  # health unreadable: warming cannot be told from failure, and the table says so
        return None


def sweep(base: str, routes: List[Route], pause_s: float, timeout_s: float, slow_s: float, opener=None,
          sleep=time.sleep) -> Dict:
    boot = boot_time(base, timeout_s, opener)
    results: List[Result] = []
    asked = [r for r in routes if not r.skip]
    for i, r in enumerate(asked):
        if i:
            sleep(pause_s)
        res = fetch_one(base.rstrip("/") + r.path, timeout_s, opener)
        res.path = r.path
        res.verdict = verdict(res, slow_s, timeout_s, boot)
        results.append(res)
    return {"base": base, "boot_epoch": boot, "results": results}


def summarise(results: List[Result]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in results:
        k = f"{r.status}" if r.status is not None else "no answer"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def print_list(routes: List[Route]) -> None:
    asked = [r for r in routes if not r.skip]
    skipped = [r for r in routes if r.skip]
    print(f"{len(routes)} parameterless GET data routes in server/*.ts: {len(asked)} would be asked, {len(skipped)} skipped")
    for r in asked:
        print(f"  ask   {r.path}  ({r.file}:{r.line})")
    for r in skipped:
        print(f"  skip  {r.path}  ({r.file}:{r.line}) — {r.skip}")


def print_table(out: Dict) -> None:
    rows = out["results"]
    w = max([len(r.path) for r in rows] + [5])
    boot = out["boot_epoch"]
    print(f"base {out['base']}; server booted {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(boot)) if boot else 'unknown'}")
    print(f"{'route':<{w}}  status  ttfb_s  total_s     bytes  retry  verdict")
    for r in rows:
        print(f"{r.path:<{w}}  {str(r.status or '-'):>6}  {('%.2f' % r.ttfb_s) if r.ttfb_s is not None else '-':>6}  "
              f"{('%.2f' % r.total_s) if r.total_s is not None else '-':>7}  {r.bytes:>8}  {r.retry_after or '-':>5}  {r.verdict}")
    s = summarise(rows)
    bad = [r for r in rows if r.verdict != "ok"]
    print(f"{len(rows)} asked: " + ", ".join(f"{v}x{k}" for k, v in s.items()) + f"; {len(bad)} not ok")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="ask the routes (default: dry run, no request)")
    ap.add_argument("--dry-run", action="store_true", help="print the list and the skips; ask nothing (the default)")
    ap.add_argument("--base", help="https://host to ask (required with --run)")
    ap.add_argument("--pause-ms", type=int, default=150)
    ap.add_argument("--timeout-s", type=float, default=25.0)
    ap.add_argument("--slow-s", type=float, default=5.0)
    ap.add_argument("--json", help="also write the results to this file")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    routes = discover(a.root)
    if not a.run or a.dry_run:
        print_list(routes)
        if a.json:
            json.dump({"routes": [asdict(r) for r in routes]}, open(a.json, "w"), indent=1)
        return 0
    if not a.base:
        ap.error("--run needs --base")
    out = sweep(a.base, routes, a.pause_ms / 1000.0, a.timeout_s, a.slow_s)
    print_table(out)
    if a.json:
        json.dump({"base": out["base"], "boot_epoch": out["boot_epoch"],
                   "skipped": [{"path": r.path, "reason": r.skip} for r in routes if r.skip],
                   "results": [asdict(r) for r in out["results"]],
                   "summary": summarise(out["results"]), "exit": exit_code(out["results"])},
                  open(a.json, "w"), indent=1)
    return exit_code(out["results"])


if __name__ == "__main__":
    sys.exit(main())
