"""Moved to the repo root on 2026-12-06 (build_nasr_airways.py).

The production image ships root *.py only (Dockerfile: COPY *.py ./), and the
nightly nasr_refresh_job.py runs this builder there. This shim keeps the old
path (scripts/refresh_nasr.py, the tests) working: it loads the root module and
re-exports every name, including private helpers.
"""
import importlib.util as _ilu
import os as _os
import sys as _sys

_spec = _ilu.spec_from_file_location(
    "_root_build_nasr_airways", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "build_nasr_airways.py"))
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})

if __name__ == "__main__":
    main(_sys.argv[1] if len(_sys.argv) > 1 else "nasr")  # noqa: F821 (re-exported above)
