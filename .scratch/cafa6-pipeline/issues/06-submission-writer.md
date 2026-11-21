# 06: Submission writer

**What to build:** Ghi dự đoán thành file submission đúng định dạng cuộc thi, kiểm chứng bằng bộ dữ liệu giả nhỏ (Pipeline seam).

**Blocked by:** 05

**Status:** resolved

- [ ] Không header, tab-separated, không NaN/Inf, không cặp (protein, GO term) trùng lặp
- [ ] Confidence trong (0, 1], tối đa 3 chữ số có nghĩa, không có dòng bằng 0
- [ ] Chỉ protein thuộc Test superset và chỉ GO term hợp lệ trong GO 2025-06-01
- [ ] Tối đa 1.500 term mỗi protein sau Prediction propagation
- [ ] Một lệnh tạo file từ thư mục dữ liệu và cấu hình trên dữ liệu giả nhỏ, dùng predictor prior theo tần suất; cùng seed cho cùng file

## Answer

Package `src/cafa6/submission/`, tests in `tests/submission/` (25 tests, parse the written file).

Public interface (`cafa6.submission`):
- `write_submission(data_dir, output, config=None, predictor=None) -> {"proteins", "rows"}`. `data_dir` has the `Data/` layout (`Train/go-basic.obo`, `Train/train_terms.tsv`, `Test/testsuperset.fasta`). Default predictor is `FrequencyPriorPredictor` (term frequency in Train set Label sets, same ranking for every protein, Confidence = count / max count). Any object with `predict(proteins) -> DataFrame[protein, term, confidence]` can be passed as `predictor`.
- `SubmissionConfig(seed, max_terms=1500, ancestor_policy="keep_ancestors", shard_proteins=2000, prior_top_terms=1000)`.
- `validate_submission(path, graph, test_protein_ids, max_terms=1500, chunk_rows=1_000_000) -> list[str]` (empty = valid). Checks every rule on the file; tolerates optional Text rows. Streams with bounded memory when each protein's lines are adjacent; otherwise 8 bytes per row. Ticket 14 can call it on the real submission.

Writing order per shard of sorted proteins: predict, `postprocess` (Prediction propagation + cap), round Confidence to 3 decimals (monotone, so parent >= child holds), drop rows that round to 0 (smallest written Confidence is 0.001; a dropped row is never an ancestor of a kept one), write. File is written to `<output>.tmp` then renamed.

Run (inside the image; `Data/` is mounted read-only at `/workspace/Data`):

    python -m cafa6.submission --data-dir Data --output submission.tsv [--config cfg.json] [--seed N] [--no-validate]

Exit code 1 and `INVALID:` lines on stderr if the written file fails validation. Real data (224,309 proteins, 1000 prior terms): 224,309,000 rows, 527 s to write, container limited to 11 GB (about 1 GB resident observed).
