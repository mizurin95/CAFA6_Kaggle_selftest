# 18: Điểm ensemble với trọng số chọn chéo

**What to build:** Báo cáo điểm ensemble bằng cross-fitted weights (trọng số của mỗi fold chọn từ các fold còn lại) tính từ OOF hiện có, không huấn luyện lại model, để giảm selection bias của việc chọn trọng số và báo cáo điểm trên cùng OOF gộp. Giữ kết quả cũ làm tham chiếu.

**Blocked by:** 15

**Status:** resolved

- [x] Điểm ensemble (macro/micro, mỗi Aspect) tính với cross-fitted weights, trình bày song song với kết quả OOF gộp cũ; kết quả cũ vẫn giữ và được gắn nhãn là có thể lạc quan
- [x] Ticket 13 và `docs/experiments/13-ensemble.md`, `14-test-superset.md` sửa cho khớp quy trình thực tế (trọng số chọn trên 5.000 protein OOF gộp, không phải fold selector `(k+1) mod 5`) và nêu lý do
- [x] Báo cáo nêu rõ cách này chỉ giảm selection bias, chưa phải nested validation độc lập, và không khẳng định hoàn toàn không rò rỉ
- [x] Gọi đúng tên "validation nội bộ kiểu NK trên Cluster split, không phải official score"; bản ghi vào `runs.jsonl` theo quy ước hiện có

## Answer

Báo cáo: `docs/experiments/18-cross-fitted-weights.md`. Code: `weights.cross_fitted_weights`, `evaluate.select_cross_fitted`, `--weight-scheme cross_fitted`, `compare_records`; test `tests/ensemble/test_weights.py`, `test_crossfit.py`.

- Tính từ OOF hiện có, không huấn luyện lại gì. Trọng số mỗi fold chọn từ 1.000 protein/fold của 4 fold còn lại. Đây là **validation nội bộ kiểu NK trên Cluster split, không phải official score**; chỉ báo `nk_mean`.
- nk_mean macro, tham chiếu (fold selector) -> cross-fitted: H+ESM2 0,5498 -> 0,5501; H+ProtT5 0,5570 -> 0,5570; H+cả hai 0,5597 -> 0,5597; H+concat 0,5567 -> 0,5570. Micro chênh -0,0001 đến +0,0005. Bản cũ không lạc quan đáng kể ở mức đo này; kết quả cũ vẫn giữ làm tham chiếu, gắn nhãn có thể lạc quan.
- Chỉ giảm selection bias, **chưa phải nested validation độc lập** (MLP OOF của các fold chọn đã thấy nhãn fold được chấm); không khẳng định không rò rỉ.
- Sửa ticket 13, doc 13, doc 14: điểm ticket 13 dùng trọng số fold selector `(k+1) mod 5` (3.000 protein); trọng số triển khai ticket 14 chọn trên 5.000 protein OOF gộp (chồng lên fold được chấm) nên không dùng để báo điểm.
- Record `ensemble-5fold-crossfit` trong `runs.jsonl`. Record có `significant_figures: 3` (thêm vào dòng record sau khi chạy, vì lúc chạy mã chưa ghi khóa này). PK-like/LK-like không chạy lại (ngoài phạm vi).
