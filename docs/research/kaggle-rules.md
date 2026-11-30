# Kaggle CAFA 6 — Rules Verification

**Verification date:** 2026-11-30

## 1. Does the official evaluator remove Known annotations?

- **Status:** Verified — documented PK evaluator behavior
- **Source:**
  - [Kaggle — Confirmation from Competition Host](https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/discussion/612097)
  - [CAFA-evaluator-PK — Official repository](https://github.com/claradepaolis/CAFA-evaluator-PK)
- **Date verified:** 2026-11-30
- **Conclusion:** CAFA 6 uses CAFA-evaluator-PK, as confirmed by the Competition Host. The evaluator supports excluding previously known annotations from PK scoring through the `-known` parameter. The exact configuration of the production evaluation run has not been independently inspected.
- **Impact on ADR 0002:** The assumption about Known annotation exclusion is supported by the documented evaluator. However, this does not independently prove that dropping self-hits is the optimal prediction strategy. Keep the ADR decision and the PK-like experimental evidence.

## 2. Submission file size limit

- **Status:** Verified — Kaggle platform default; competition-specific override unverified
- **Source:** [Kaggle Staff — Submission File Limit](https://www.kaggle.com/competition-hosting/612917)
- **Date verified:** 2026-11-30
- **Conclusion:** Kaggle Staff confirms a default submission file size limit of 20 GB. No CAFA 6-specific override has been established from the accessible sources.
- **Submission file:** `artifacts/test_superset/submission_sig3.tsv`
- **Actual size:** 3,048,864,431 bytes (2.84 GiB)
- **Assessment:** The generated file is below Kaggle's documented default limit. Actual acceptance under CAFA 6-specific constraints has not been verified.
