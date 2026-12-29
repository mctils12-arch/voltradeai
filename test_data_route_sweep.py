"""test_data_route_sweep.py — scripts/data_route_sweep.py against a local
fake server (http.server, no express): verdicts, exit code, the skip list,
and that a dry run asks nothing. The fake records every path it is asked."""
import importlib.util
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

_spec = importlib.util.spec_from_file_location(
    "data_route_sweep", os.path.join(os.path.dirname(__file__), "scripts", "data_route_sweep.py"))
sw = importlib.util.module_from_spec(_spec)
sys.modules["data_route_sweep"] = sw  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(sw)

HITS = []
UPTIME = {"s": 3600}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body=b"{}", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        HITS.append((self.command, self.path, self.headers.get("User-Agent")))
        p = self.path
        if p == "/api/health":
            return self._send(200, json.dumps({"checks": {"server": {"uptime_s": UPTIME["s"]}}}).encode())
        if p == "/api/data/ok":
            return self._send(200, b'{"rows":[1,2,3]}')
        if p == "/api/data/bad":
            return self._send(400, b'{"error":"bbox required"}')
        if p == "/api/data/teapot":
            return self._send(418)
        if p == "/api/data/broken":
            return self._send(502, b'{"error":"upstream"}')
        if p == "/api/data/warming":
            return self._send(503, b'{"error":"warming up"}', {"Retry-After": "60"})
        if p == "/api/data/slow":
            time.sleep(0.6)
            return self._send(200)
        if p == "/api/data/hang":
            time.sleep(3)
            return self._send(200)
        return self._send(404)


@pytest.fixture()
def base():
    HITS.clear()
    UPTIME["s"] = 3600
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def R(path, skip=None):
    return sw.Route(path=path, file="server/x.ts", line=1, skip=skip)


ALL = ["/api/data/ok", "/api/data/bad", "/api/data/teapot", "/api/data/broken", "/api/data/warming", "/api/data/slow", "/api/data/hang"]


def _opener():
    import urllib.request
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never the agent proxy for 127.0.0.1


def run(base, routes, **kw):
    args = dict(pause_s=0, timeout_s=1.5, slow_s=0.4, opener=_opener())
    args.update(kw)
    return sw.sweep(base, routes, **args)


def test_verdicts_and_exit_code(base):
    out = run(base, [R(p) for p in ALL])
    v = {r.path: r.verdict for r in out["results"]}
    assert v == {
        "/api/data/ok": "ok",
        "/api/data/bad": "ok",            # 400 without its parameters is expected
        "/api/data/teapot": "4xx-odd",
        "/api/data/broken": "5xx",
        "/api/data/warming": "5xx",       # an hour after boot a 503 is a failure, Retry-After or not
        "/api/data/slow": "slow",
        "/api/data/hang": "timeout",
    }
    ok = next(r for r in out["results"] if r.path == "/api/data/ok")
    assert ok.status == 200 and ok.bytes == len(b'{"rows":[1,2,3]}') and ok.ttfb_s is not None and ok.total_s >= ok.ttfb_s
    w = next(r for r in out["results"] if r.path == "/api/data/warming")
    assert w.retry_after == "60"
    assert sw.exit_code(out["results"]) == 1
    # only GET, a generic User-Agent, health read once
    assert all(m == "GET" for m, _, _ in HITS)
    assert all(ua == sw.UA for _, _, ua in HITS)
    assert [p for _, p, _ in HITS].count("/api/health") == 1


def test_the_token_is_sent_to_the_site_and_not_to_a_redirects_other_host(monkeypatch):
    monkeypatch.setenv("DIAG_TOKEN", "t" * 20)
    assert sw._headers()["X-diag-token"] == "t" * 20
    import urllib.request
    req = urllib.request.Request("http://a.example/api/data/x", headers=sw._headers())
    h = sw._OwnHostToken()
    assert h.redirect_request(req, None, 302, "", {}, "http://a.example/y").has_header("X-diag-token")
    assert not h.redirect_request(req, None, 302, "", {}, "http://b.example/y").has_header("X-diag-token")
    monkeypatch.delenv("DIAG_TOKEN")
    assert "X-diag-token" not in sw._headers()


def test_a_503_with_retry_after_inside_15_min_of_boot_is_warming(base):
    UPTIME["s"] = 120
    out = run(base, [R("/api/data/warming"), R("/api/data/broken")])
    v = {r.path: r.verdict for r in out["results"]}
    assert v == {"/api/data/warming": "warming", "/api/data/broken": "5xx"}
    assert sw.exit_code([r for r in out["results"] if r.path == "/api/data/warming"]) == 0


def test_boot_time_unknown_is_said(base):
    out = run(base, [R("/api/data/warming")])
    out["results"][0].verdict = sw.verdict(out["results"][0], 0.4, 1.5, None)
    assert out["results"][0].verdict == "5xx (warming? boot time unknown)"
    assert sw.exit_code(out["results"]) == 1


def test_all_ok_exits_zero(base):
    out = run(base, [R("/api/data/ok"), R("/api/data/bad")])
    assert sw.exit_code(out["results"]) == 0


def test_a_skipped_route_is_never_requested(base):
    out = run(base, [R("/api/data/ok"), R("/api/data/broken", skip="spends money")])
    assert [r.path for r in out["results"]] == ["/api/data/ok"]
    assert "/api/data/broken" not in [p for _, p, _ in HITS]


def test_pause_between_requests(base):
    slept = []
    run(base, [R("/api/data/ok"), R("/api/data/bad"), R("/api/data/teapot")], pause_s=0.15, sleep=slept.append)
    assert slept == [0.15, 0.15]


def test_dry_run_makes_zero_requests(base, capsys):
    assert sw.main(["--dry-run", "--base", base]) == 0
    assert sw.main([]) == 0
    assert HITS == []
    assert "would be asked" in capsys.readouterr().out


def test_cli_run_writes_json(base, tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(sw, "discover", lambda root=None: [R("/api/data/ok"), R("/api/data/broken", skip="x")])
    f = tmp_path / "out.json"
    code = sw.main(["--run", "--base", base, "--pause-ms", "0", "--json", str(f)])
    doc = json.loads(f.read_text())
    assert code == 0 and doc["exit"] == 0
    assert [r["path"] for r in doc["results"]] == ["/api/data/ok"]
    assert doc["skipped"] == [{"path": "/api/data/broken", "reason": "x"}]


# ── the skip list against the repo ────────────────────────────────────────────

def test_every_route_that_can_spend_or_change_state_is_skipped_or_reviewed():
    routes = sw.discover()
    loose = [r.path for r in routes if r.flagged and not r.skip and r.path not in sw.REVIEWED_SAFE]
    assert loose == [], f"routes whose handler fetches upstream or carries a budget/ledger, on neither list: {loose}"


def test_known_spenders_are_skipped():
    skip = {r.path: r.skip for r in sw.discover()}
    for p in ("/api/data/3dtiles/root", "/api/data/3dtiles/proxy", "/api/data/aircraft", "/api/data/aircraft/global",
              "/api/data/weather/global/status", "/api/data/weather/grid"):
        assert skip.get(p), p
    # every key-, owner- or token-gated route is skipped by the code, not by hand
    assert all(v for k, v in skip.items() if k.startswith("/api/v1/data/"))
    assert skip["/api/data/swim/samples"]


def test_every_table_entry_names_a_real_route():
    paths = {r.path for r in sw.discover()}
    for p in list(sw.SKIP) + list(sw.REVIEWED_SAFE):
        assert p in paths, p


def test_parser_on_a_fixture_file(tmp_path):
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "x.ts").write_text(
        'app.get("/api/data/a", (req, res) => { const re = /\\)/; res.json({}); });\n'
        'app.get("/api/data/b/:id", (req, res) => {});\n'
        'app.get(`/api/data/c`, requireOwner, async (req, res) => { await fetch("x"); });\n'
        'app.post("/api/data/d", (req, res) => {});\n'
        '// app.get("/api/data/e", ...) in a comment is not a route; nor is "image/*" a comment: /* app.get("/api/data/h") */\n'
        'app.get("/api/v1/data/f", (req, res) => { const auth = requireApiKey(req, res); });\n'
        'app.get("/api/data/g", (req, res) => { res.send(`${")"}`); fetch("u"); });\n'
        'const accept = "image/*"; const url = "https://x.test/a"; app.get("/api/data/i", (req, res) => {}); const t = "a*/b";\n'
    )
    (tmp_path / "server" / "x.test.ts").write_text('app.get("/api/data/zz", () => {});\n')
    rs = {r.path: r for r in sw.discover(str(tmp_path))}
    assert sorted(rs) == ["/api/data/a", "/api/data/c", "/api/data/g", "/api/data/i", "/api/v1/data/f"]
    assert rs["/api/data/a"].skip is None and not rs["/api/data/a"].flagged
    assert re.match(r"gated by requireOwner", rs["/api/data/c"].skip)
    assert re.match(r"checks requireApiKey\(\)", rs["/api/v1/data/f"].skip)
    assert rs["/api/data/g"].flagged, "a ')' inside a template literal does not end the handler early"
