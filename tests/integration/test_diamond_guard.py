"""Inside the Docker image a missing DIAMOND must FAIL the integration test, never skip it (ticket 20)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SMOKE = Path(__file__).with_name("test_pipeline_smoke.py")


def run_smoke_without_diamond():
    env = {**os.environ, "PATH": "/nonexistent"}
    return subprocess.run([sys.executable, "-m", "pytest", str(SMOKE), "-q", "-p", "no:cacheprovider"],
                          env=env, capture_output=True, text=True)


@pytest.mark.skipif(not os.path.exists("/.dockerenv"), reason="the fail-not-skip rule only applies inside the container")
def test_missing_diamond_fails_inside_the_container():
    r = run_smoke_without_diamond()
    assert r.returncode != 0 and "1 error" in r.stdout and "skipped" not in r.stdout
    assert "diamond is missing inside the container" in r.stdout


@pytest.mark.skipif(os.path.exists("/.dockerenv"), reason="outside the container the smoke test skips")
def test_missing_diamond_skips_outside_the_container():
    r = run_smoke_without_diamond()
    assert r.returncode == 0 and "1 skipped" in r.stdout
