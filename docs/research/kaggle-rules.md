# Kaggle CAFA 6 rules: items to verify

Two decisions rest on competition text that automated fetching could not read (the pages return only a title). Each item stays **Unverified** until someone pastes the source text and fills in source, date and conclusion.

## 1. Does the official evaluator remove Known annotations?

- **Status:** Unverified
- **Source / date verified:** _to fill in_
- **Conclusion:** _to fill in_
- **Why it matters:** ADR 0002 drops self-hits on the assumption that it does. If it does not, dropping costs +0.25 to +0.60 PK-like score (ticket 19, `docs/experiments/19-self-hit-pk.md`).

## 2. Submission file size limit

- **Status:** Unverified
- **Source / date verified:** _to fill in_
- **Conclusion:** _to fill in_
- **Why it matters:** `artifacts/test_superset/submission_sig3.tsv` is 3,048,864,431 bytes (2.84 GiB) (ticket 22).
