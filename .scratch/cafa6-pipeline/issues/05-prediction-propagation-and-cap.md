# 05: Prediction propagation và giới hạn 1.500 term

**What to build:** Biến dự đoán thô thành dự đoán nhất quán với GO graph: Prediction propagation, rồi áp giới hạn 1.500 term mỗi protein đo sau propagation.

**Blocked by:** 01

**Status:** resolved

- [x] Prediction propagation: Confidence của ancestor bằng giá trị lớn nhất giữa Confidence của chính nó và các descendant hợp lệ; sau propagation cha ≥ con (test tự động)
- [x] Giới hạn 1.500 term được kiểm tra sau propagation, không chỉ trước đó
- [x] Khi giới hạn làm mất ancestor, chính sách xử lý (giữ ancestor của term đã chọn, hoặc loại cả nhánh) là một lựa chọn có tên, có cấu hình và có test chứng minh kết quả mặc định không để lại term mồ côi
- [x] So sánh các chính sách bằng Weighted F-max thuộc ticket 07 (cần metric); ticket này chỉ cần cài đặt và kiểm chứng bất biến
- [x] Deterministic khi cố định cấu hình

## Answer

`cafa6.postprocess.postprocess(raw: DataFrame[protein, term, confidence], graph: GoGraph, PostprocessConfig(max_terms=1500, ancestor_policy="keep_ancestors"|"drop_branch")) -> DataFrame`: Prediction propagation (max over descendants, vectorised), then the limit after propagation. Default `keep_ancestors` ranks by (Confidence desc, fewer ancestors, GO id), so the kept prefix is ancestor-closed by construction (tested, no orphan, limit always feasible; if a deep term's ancestors alone exceed the limit the deep term is dropped, never its ancestors); `drop_branch` keeps top by (Confidence, GO id) then drops whole branches below any missing ancestor (may return fewer terms). Deterministic; measured 20M input rows (20k proteins x 1000 terms, real GO graph) in 77 s, ~5.8 GB RSS dominated by the input frame.
