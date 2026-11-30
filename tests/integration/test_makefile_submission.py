"""`make submission` chains the existing commands in order, with no new orchestrator module (ticket 20)."""
import re
from pathlib import Path

import pytest

MAKEFILE = Path(__file__).resolve().parents[2] / "Makefile"
pytestmark = pytest.mark.skipif(not MAKEFILE.exists(), reason="Makefile is not mounted in this environment")

ORDER = ["cafa6.prott5.extract", "cafa6.homology", "cafa6.ensemble.oof", "cafa6.ensemble.fit_final mlp",
         "cafa6.ensemble.fit_final weights", "cafa6.testsuperset", "cafa6.submission"]


def recipe(target):
    text = MAKEFILE.read_text().replace("\\\n", " ")
    m = re.search(rf"^{target}:.*\n((?:\t.*\n?)+)", text, re.M)
    assert m, f"no `{target}` target in the Makefile"
    return [line.strip() for line in m.group(1).splitlines()]


def test_submission_target_runs_the_existing_modules_in_order():
    lines = recipe("submission")
    pos = []
    for step in ORDER:
        hits = [i for i, l in enumerate(lines) if f"python -m {step}" in l]
        assert hits, f"`make submission` never runs {step}"
        pos.append(hits[0])
    assert pos == sorted(pos)
    assert any("--predictor cafa6.testsuperset:build_ensemble_predictor" in l for l in lines)


def test_submission_target_keeps_the_validator_on_and_adds_no_module():
    text = " ".join(recipe("submission"))
    assert "--no-validate" not in text  # cafa6.submission validates the written file; non-zero exit stops make
    assert set(re.findall(r"python -m (cafa6[\w.]*)", text)) <= {m.split()[0] for m in ORDER}
