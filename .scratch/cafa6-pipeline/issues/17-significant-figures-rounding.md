# 17: Làm tròn Confidence theo 3 chữ số có nghĩa

**What to build:** Submission writer ghi Confidence với tối đa 3 chữ số có nghĩa như spec (thay vì 3 chữ số thập phân), dạng thập phân thường không ký hiệu mũ, và ước tính tác động tới kích thước file trước khi chạy lại toàn bộ.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Writer làm tròn 3 chữ số có nghĩa và ghi dạng thập phân thường (ví dụ `0.000123`, không `1.23e-04`); không đặt sàn Confidence
- [x] Không có giá trị 0 trong file; Prediction propagation (parent >= child) còn nguyên sau làm tròn, có test
- [x] Validator và test ranh giới cập nhật (0,0123 thành 0,0123; 0,0004 thành 0,0004; giá trị gần 1)
- [x] Đo kích thước trên một shard đại diện của Test superset, ước tính kích thước file cuối (đã đo: khoảng 3,05 GB), và đối chiếu với giới hạn kích thước của Kaggle (ghi nguồn; nếu không xác minh được thì ghi rõ chưa kiểm chứng) - giới hạn ghi là CHƯA KIỂM CHỨNG, xem docs/experiments/17-rounding.md
- [x] Chưa chạy lại toàn bộ Test superset (thuộc ticket 22)

## Answer

Writer và `to_metric_frame` dùng chung `round_significant`/`format_plain` (`src/cafa6/postprocess/rounding.py`): 3 chữ số có nghĩa, thập phân thường, không sàn, không có 0; propagation chạy trước và làm tròn đơn điệu nên parent >= child còn nguyên (có test). `round_decimals` đổi tên `significant_figures`. Đo trên 3.000 protein: +5,4% byte so với cách ghi cũ, ước tính file cuối khoảng 3,05 GB (2,84 GiB) so với 2,69 GiB. Giới hạn kích thước của Kaggle CHƯA KIỂM CHỨNG (trang Kaggle không đọc được bằng WebFetch); chủ dự án cần kiểm trước ticket 22. Chi tiết: `docs/experiments/17-rounding.md`.
