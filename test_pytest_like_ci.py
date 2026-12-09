"""scripts/pytest_like_ci.py (2026-12-09): the pre-push run that sees the machine as the CI runner does.

Four pushes failed CI that day on Python tests that passed on the session machine: the runner's Python version
differed, and the runner has no /data. These tests hold the two things the script promises.
"""
import importlib.util
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "scripts", "pytest_like_ci.py")


def _mod():
    spec = importlib.util.spec_from_file_location("pytest_like_ci", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROBE = '''
import os, subprocess, sys

def test_this_process_and_its_python_children_see_no_data_volume(tmp_path):
    assert not os.path.isdir("/data") and not os.path.exists("/data")
    assert os.path.isdir(str(tmp_path))                      # nothing else is hidden
    out = subprocess.run([sys.executable, "-c", "import os; print(os.path.isdir('/data'), os.path.isdir('/'))"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "True"], out                     # a fresh interpreter agrees with its parent
'''


def _run(tmp_path, *extra_env):
    probe = tmp_path / "test_probe.py"
    probe.write_text(PROBE)
    env = dict(os.environ)
    env["VOLTRADE_LIKE_CI_CHILD"] = "1"          # stay on this interpreter: the version hand-off has its own test
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, SCRIPT, "-q", "-p", "no:cacheprovider", str(probe)],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)


def test_the_run_hides_the_data_volume_from_the_tests_and_their_children(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "1 passed" in r.stdout
    assert "with /data hidden" in r.stdout.strip().splitlines()[-1] or "/data was hidden" in r.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(not os.path.isdir("/data"), reason="control needs a machine that has /data")
def test_control_without_the_script_the_same_probe_fails_on_a_machine_with_a_volume(tmp_path):
    probe = tmp_path / "test_probe.py"
    probe.write_text(PROBE)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(probe)],
                       cwd=str(tmp_path), capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "1 failed" in r.stdout, r.stdout[-2000:]


def test_the_ci_python_version_is_read_from_the_workflow_and_never_guessed(tmp_path):
    m = _mod()
    v = m.ci_python_version()
    assert v is not None and v.count(".") == 1, "the workflow's python-version could not be read"
    one = tmp_path / "one.yml"
    one.write_text('    with:\n      python-version: "3.11"\n    with:\n      python-version: "3.11"\n')
    two = tmp_path / "two.yml"
    two.write_text('      python-version: "3.11"\n      python-version: "3.12"\n')
    assert m.ci_python_version(str(one)) == "3.11"
    assert m.ci_python_version(str(two)) is None             # two different versions: no single answer, none given
    assert m.ci_python_version(str(tmp_path / "missing.yml")) is None


def test_an_interpreter_is_used_only_when_it_is_that_version_and_can_run_pytest(tmp_path):
    m = _mod()
    here = "%d.%d" % sys.version_info[:2]
    assert m.find_ci_python(None) is None
    assert m.find_ci_python("9.9", environ={}) is None
    # this interpreter named explicitly: accepted for its own version, refused for another
    assert m.find_ci_python(here, environ={"VOLTRADE_CI_PYTHON": sys.executable}) == sys.executable
    other = "3.11" if here != "3.11" else "3.12"
    got = m.find_ci_python(other, environ={"VOLTRADE_CI_PYTHON": sys.executable})
    assert got != sys.executable                             # never this one under another version's name
    # an interpreter that cannot import pytest is not offered
    fake = tmp_path / "python-without-pytest"
    fake.write_text("#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then case \"$2\" in *version_info*) echo " + here + ";; *) exit 1;; esac; fi\n")
    fake.chmod(0o755)
    why = []
    assert m.find_ci_python(here, environ={"VOLTRADE_CI_PYTHON": str(fake), "PATH": ""}, why=why) in (None, m.shutil.which(f"python{here}"))
    assert any("cannot import pytest" in w for w in why), why   # a rejected candidate is named with its reason
    why = []
    m.find_ci_python(here, environ={"VOLTRADE_CI_PYTHON": str(tmp_path / "no-such-python")}, why=why)
    assert any("could not be run" in w for w in why), why
