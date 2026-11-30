# 20: `make submission` và integration smoke test

**What to build:** Một lệnh `make submission` chạy tuần tự toàn bộ chuỗi từ dữ liệu trong `Data/` tới file submission đã kiểm chứng (đáp ứng US1), cùng một integration smoke test chạy pipeline thật trên dữ liệu synthetic nhỏ.

**Blocked by:** 17

**Status:** resolved

- [x] Target Makefile gọi tuần tự trích embedding, Homology transfer, huấn luyện ensemble cuối và `submission --predictor ...`, rồi validator; không thêm module orchestrator mới
- [x] Smoke test dùng khoảng 50 protein synthetic, embedding giả có sẵn thay cho ProtT5, DIAMOND thật, MLP thật, đi qua `fit_final`, predictor, writer và `validate_submission`
- [x] Phủ cả trường hợp DIAMOND có hit và không có hit (protein không hit dùng MLP riêng theo quy tắc blend)
- [x] Test chạy trong `make test` (container Docker có DIAMOND) và fail nếu thiếu DIAMOND trong container; chỉ bỏ qua khi chạy ngoài container
- [x] Ghi chú giới hạn: trích embedding ProtT5 thật không thuộc smoke test (đã có test extractor riêng)

## Answer

- `make submission` (Makefile, variables `SOURCE`, `ART`, `CONFIG`, `OUT`, `THREADS`, `SPLIT_SEED`, usage in the Makefile comments) chains: Cluster split (skipped if `folds.tsv` exists), ProtT5 extraction for Train and Test superset, per-fold DIAMOND, out-of-fold MLPs, `fit_final mlp` and `weights`, Test superset DIAMOND (self hits dropped, ADR 0002 kept), then `python -m cafa6.submission --predictor cafa6.testsuperset:build_ensemble_predictor`. No new orchestrator module. The validator is not a separate command: `cafa6.submission` runs `validate_submission` on the written file and exits non-zero on any problem, which stops make. `tests/integration/test_makefile_submission.py` checks the order and that `--no-validate` is absent. The `test` target now mounts the Makefile for that check.
- `tests/integration/test_pipeline_smoke.py` (marker `integration`, registered in `pyproject.toml`): 50 synthetic proteins (40 Train, 8 Test-only family members with DIAMOND hits, 2 random sequences without hits), fake precomputed embeddings, real DIAMOND, real MLP training, through `build_oof`, `pooled_weights`, `train_mlp`, the Test superset search, `build_ensemble_predictor`, the writer and `validate_submission`. It asserts every Test superset protein is in the file, self hits are dropped, and that proteins without a hit get exactly the MLP-only Confidence. About 11 s.
- `tests/integration/test_diamond_guard.py`: with DIAMOND off PATH the smoke test errors (not skips) inside the container (`/.dockerenv`); outside the container it skips.
- Limitation: real ProtT5 extraction is not part of the smoke test (extractor tests in `tests/prott5` and `tests/embeddings` cover it). The target was not run on the real Data/ (that is ticket 22). The Test superset submission was not regenerated.
- Code review (Standards and Spec sub-agents): fixed the misleading `ART` variable (paths are now fixed under `artifacts/`, as the container mount is), added `.PHONY: submission`, tidied smoke-test imports. Not changed: the smoke test calls the Python functions behind the CLIs rather than the `fit_final` CLI itself; `SOURCE` must match the names inside `CONFIG` (documented, not enforced); the container check uses `/.dockerenv`.
