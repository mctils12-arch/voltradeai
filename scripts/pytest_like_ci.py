#!/usr/bin/env python3
"""
pytest_like_ci.py — run pytest the way the CI runner sees the machine, before
a push (2026-12-09, [REPAIR], HEALTH OF THE LOOP rule 2).

WHY. On 2026-12-09 four pushes failed CI on Python tests that passed on the
session machine. Each time the runner differed from the session in one of two
ways that nothing here reproduced:

  1. PYTHON VERSION. CI runs the version in .github/workflows/ci.yml (3.11);
     the session default was 3.13. A test that relied on when the collector
     frees a reference cycle passed on 3.13 and failed on 3.11.
  2. NO /data. The runner has no volume, so storage_config's default data
     directory is /tmp, which is also the parent of every temp directory. A
     check written as "is this path under the real data directory" called
     another test's temp path real state.

WHAT THIS DOES.
  - Hides /data: os.path.isdir / os.path.exists answer False for "/data", in
    this process AND in every Python child it starts (a sitecustomize module on
    PYTHONPATH), so a test that resolves paths in a fresh interpreter agrees
    with its parent, as it does on the runner.
  - Runs on CI's Python when it can find one: the interpreter named by
    VOLTRADE_CI_PYTHON, else a `python<major.minor>` on PATH that can import
    pytest. When none is found it runs on the current interpreter and says so
    in its last line, so a green run is never mistaken for a CI-version run.
  - Passes every other argument to pytest unchanged.

It does not replace CI. It is the cheap run that would have caught those four.

Run:
  python3 scripts/pytest_like_ci.py -q
  python3 scripts/pytest_like_ci.py -q test_memory_census.py
  VOLTRADE_CI_PYTHON=/path/to/venv311/bin/python python3 scripts/pytest_like_ci.py -q
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORKFLOW = os.path.join(REPO, ".github", "workflows", "ci.yml")
HIDDEN = ("/data", "/data/")
CHILD_FLAG = "VOLTRADE_LIKE_CI_CHILD"

# What every Python child loads: the same two answers this process gives.
SITECUSTOMIZE = '''\
import os as _os
_HIDDEN = ("/data", "/data/")
_isdir, _exists = _os.path.isdir, _os.path.exists
_os.path.isdir = lambda p: False if p in _HIDDEN else _isdir(p)
_os.path.exists = lambda p: False if p in _HIDDEN else _exists(p)
'''


def ci_python_version(workflow: str = WORKFLOW) -> str | None:
    """The python-version the workflow sets ("3.11"), or None when it cannot be read.
    Read-only: .github/workflows is frozen and this never writes it."""
    try:
        text = open(workflow, encoding="utf-8").read()
    except OSError:
        return None
    found = sorted(set(re.findall(r'python-version:\s*["\']?(\d+\.\d+)["\']?', text)))
    return found[0] if len(found) == 1 else None


def hide_data() -> None:
    """Make this process answer as a machine with no /data volume."""
    isdir, exists = os.path.isdir, os.path.exists
    os.path.isdir = lambda p: False if p in HIDDEN else isdir(p)
    os.path.exists = lambda p: False if p in HIDDEN else exists(p)


def can_run_pytest(python: str) -> bool:
    try:
        return subprocess.run([python, "-c", "import pytest"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_ci_python(want: str | None, environ=os.environ, why: list[str] | None = None) -> str | None:
    """An interpreter of CI's version that can import pytest, or None. Each candidate
    that was looked at and not used is named in `why` with its reason."""
    why = why if why is not None else []
    if not want:
        return None
    named = environ.get("VOLTRADE_CI_PYTHON")
    for cand in ([named] if named else []) + [shutil.which(f"python{want}")]:
        if not cand:
            continue
        try:
            out = subprocess.run([cand, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            why.append(f"{cand}: could not be run ({type(e).__name__})")
            continue
        if out != want:
            why.append(f"{cand}: is Python {out or '?'}, not {want}")
        elif not can_run_pytest(cand):
            why.append(f"{cand}: cannot import pytest")
        else:
            return cand
    return None


def main(argv: list[str]) -> int:
    want = ci_python_version()
    have = "%d.%d" % sys.version_info[:2]
    why: list[str] = []
    if not os.environ.get(CHILD_FLAG) and want and have != want:
        other = find_ci_python(want, why=why)
        if other:
            env = dict(os.environ)
            env[CHILD_FLAG] = "1"
            return subprocess.run([other, os.path.abspath(__file__)] + argv, env=env, cwd=os.getcwd()).returncode

    site_dir = tempfile.mkdtemp(prefix="voltrade-like-ci-")
    try:
        with open(os.path.join(site_dir, "sitecustomize.py"), "w", encoding="utf-8") as f:
            f.write(SITECUSTOMIZE)
        os.environ["PYTHONPATH"] = site_dir + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
        hide_data()
        sys.path.insert(0, os.getcwd())
        import pytest
        code = int(pytest.main(argv))
    finally:
        shutil.rmtree(site_dir, ignore_errors=True)
    if want and have != want:
        looked = f" Looked at: {'; '.join(why)}." if why else ""
        print(f"pytest_like_ci: ran on Python {have}, NOT CI's {want} (no python{want} with pytest found; "
              f"set VOLTRADE_CI_PYTHON).{looked} /data was hidden.")
    else:
        which = " (CI's version)" if want else ""
        print(f"pytest_like_ci: ran on Python {have}{which} with /data hidden.")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
