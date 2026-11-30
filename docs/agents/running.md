# Running the project

Everything executes in Docker; the host has no project Python environment.

- **Tests**: `make test ARGS="tests/data -x"`. The full suite takes about 4-5 minutes. `integration` tests run real DIAMOND and fail, not skip, when it is missing in the container.
- **Static check** (host, seconds): `make lint` runs `ruff` with the bug-class rules in `pyproject.toml`; a pre-commit hook runs the same check.
- **Submission**: `make submission` chains extraction, Homology transfer, the Ensemble fit and the validated writer.
- **Files written by containers belong to root.** To write as yourself run `make fix-perms` once, then `make test USER_FLAG="--user $(id -u):$(id -g)"`.
- **Experiment reports**: `docs/experiments/NN-*.md` for ticket NN. Tickets and spec: `.scratch/cafa6-pipeline/`.
- **Run log**: `artifacts/experiments/runs.jsonl`, append-only and outside git. `git_commit` ends in `-dirty` when tracked files were uncommitted at run time. SHAs recorded before the history rewrite map to current ones in `docs/sha-mapping.md`.
- **Kaggle rules**: `docs/research/kaggle-rules.md` (sources and verification dates; items still unconfirmed are marked).
