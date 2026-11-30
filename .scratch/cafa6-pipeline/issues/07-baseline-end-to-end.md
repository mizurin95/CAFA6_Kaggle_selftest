# 07: Baseline end-to-end trên Cluster split

**What to build:** Chạy predictor prior qua toàn pipeline trên Cluster split, ra báo cáo Weighted F-max theo Aspect và lưu log mỗi lần chạy. Đây là tracer bullet đầu tiên chạy từ đầu đến cuối.

**Blocked by:** 03, 04, 06

**Status:** resolved

- [x] Báo cáo Weighted F-max theo từng Aspect và Final score trên validation (Cluster split), gọi rõ là validation score nội bộ
- [x] Mỗi lần chạy lưu cấu hình và kết quả vào experiment log để so sánh các lần chạy
- [x] So sánh các chính sách giữ ancestor của ticket 05 bằng Weighted F-max và chọn mặc định có số liệu (kết quả: dữ liệu không phân biệt được hai policy, nên `keep_ancestors` được giữ vì bảo đảm lý thuyết chứ không vì thắng số liệu); với mỗi chính sách lưu cả Weighted F-max và số lượng term bị loại do giới hạn 1.500 term (trong experiment log)
- [x] Chạy trong container và tái lập được khi cố định seed

## Answer

Đây là validation score nội bộ kiểu NK (known rỗng, vì chỉ có một mốc thời gian của Annotation), KHÔNG phải official score; LK/PK cần ticket 11. Chi tiết và bảng từng fold: `docs/experiments/07-baseline.md`.

Baseline (prior top 1.000 term, cap 1.500, `keep_ancestors`, seed 0), trung bình 5 fold của Cluster split, Weighted F-max NK:

| averaging | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| macro | 0.3632 | 0.2226 | 0.3576 | 0.3145 |
| micro | 0.1621 | 0.1918 | 0.2831 | 0.2123 |

nk_mean là trung bình ba Aspect trong NK, không phải Final score chính thức. Chạy 588 s.

Chính sách ancestor: `keep_ancestors` và `drop_branch` cho điểm giống hệt từng chữ số ở mọi fold, cả khi cap chạm mạnh (prior 3.500 term, cap 1.500: 164,8 triệu term bị loại; và max_terms 300, 40, 15). Với prior này phép so sánh không có sức phân biệt (term bị cắt ở cap 1.500 có Confidence dưới 0,01; ở cap thấp hơn, top-N theo Confidence đã đóng theo ancestor). Quyết định: giữ mặc định `keep_ancestors` vì dữ liệu không phân biệt được hai policy (lý do là bảo đảm lý thuyết, không phải điểm cao hơn); chạy lại so sánh khi có predictor khác.

Chạy lại: `python -m cafa6.experiments --git-commit <hash> --ancestor-policy keep_ancestors --prior-top-terms 1000 --max-terms 1500 --label ...` trong container (lệnh đầy đủ trong tài liệu). Log: `artifacts/experiments/runs.jsonl` (append-only, ngoài git).
