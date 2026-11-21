# 02: Metric evaluator

**What to build:** Hàm đo nhận dự đoán, Label set thật, known annotations, IA và GO graph, rồi trả về Weighted F-max cho từng Aspect × Knowledge group và Final score.

**Blocked by:** 01

**Status:** resolved

- [ ] Tính theo Jiang et al. 2016 (full evaluation mode): precision chỉ trên protein có ít nhất một dự đoán vượt ngưỡng, recall trên mọi protein có nhãn thật
- [ ] Nhận known annotations (Annotation trước thời điểm đánh giá) để xác định NK/LK/PK và loại chúng khỏi phần cần dự đoán, theo cách có thể gắn với dữ liệu giả lập của ticket 11
- [ ] Tài liệu hóa cách tính IA, lưới ngưỡng Confidence và quy tắc khi không có dự đoán nào vượt ngưỡng
- [ ] Nhóm đánh giá rỗng trả về kết quả rõ ràng (không lỗi, không chia cho 0) và không làm sai Final score
- [ ] Test bằng các ca nhỏ tính tay cho từng Aspect × Knowledge group và Final score
- [ ] Tài liệu nêu rõ: validation score nội bộ không phải official score

## Answer

`cafa6.metric.evaluate(predictions, truth, known, ia, graph, thresholds=DEFAULT_THRESHOLDS) -> MetricResult` (`.groups[(NK|LK|PK, MF|BP|CC)]` -> `GroupScore(fmax, threshold, precision, recall, n_proteins)`, `.knowledge`, `.final`); `load_ia(path)` reads IA.tsv. Conventions (IA, threshold grid, no-prediction rule, empty groups as NaN) are in the module docstring of `src/cafa6/metric/weighted_fmax.py`; this is a validation score, not the official score.
