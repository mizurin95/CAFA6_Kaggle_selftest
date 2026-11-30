# Coding standards

Judgement calls for reviewers. Mechanical rules live in `pyproject.toml` (ruff) and are enforced by `make lint`; a rule that fits a linter belongs there, not here.

- **Confidence, not score.** Use `confidence` for the value of a prediction; `score` appears only in the frame handed to cafaeval, built in `to_metric_frame`.
- **One definition per shared fact.** Aspects, Knowledge groups, averagings and FASTA parsing each live in one module; import them.
- **Validation is internal.** Every reported number from the Cluster split or PK-like simulation is labelled "internal ... not the official score". The Cluster split reports `nk_mean`; the Final score exists only when all three Knowledge groups do.
- **Domain terms follow `GLOSSARY.md`**, including the _Avoid_ lists. The glossary holds domain language only; implementation decisions go in an ADR.
- **A CLI path needs a test that starts it.** Calling the Python function behind a command does not prove the command runs (`make submission` once failed on a missing `PYTHONPATH`; the homology runner once called a deleted helper).
