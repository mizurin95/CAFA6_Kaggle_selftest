# 22: Tạo lại và kiểm chứng submission Test superset

**What to build:** File submission cuối cho 224.309 protein được tạo lại bằng writer mới (3 chữ số có nghĩa) và chính sách self-hit đã chốt ở ticket 19, rồi kiểm chứng định dạng. Tận dụng tối đa artifact đã có.

**Blocked by:** 21

**Status:** resolved

- [x] Tái dùng embedding ProtT5 và model MLP đã có; chỉ chạy lại Homology hoặc ensemble nếu chính sách self-hit đổi ở ticket 19 (ghi rõ đã chạy lại hay không và lý do)
- [x] File mới qua `validate_submission` (exit 0, không có vấn đề), đủ 224.309 protein, tối đa 1.500 term mỗi protein, không có Confidence 0
- [x] Kích thước file được đối chiếu với giới hạn Kaggle đã ghi ở ticket 17 trước khi coi là hoàn tất
- [x] `docs/experiments/14-test-superset.md` cập nhật số liệu mới (số dòng, kích thước, thời gian); vẫn ghi rằng việc nộp Kaggle phụ thuộc cuộc thi còn mở và ticket này không thử nộp

## Answer

Tái dùng toàn bộ: embedding ProtT5, `prott5.pt`, `weights_prott5.json` và `hits.tsv.gz` của ticket 14 (cùng chính sách DROP self-hit, `-k 51`, mã homology chỉ đổi tên/timeout từ đó, nên không cũ); không chạy lại DIAMOND, ensemble fit hay embedding. Chỉ chạy lại bước submission, ghi ra `artifacts/test_superset/submission_sig3.tsv` (file cũ `submission.tsv` giữ nguyên).

Kết quả: 120.590.430 dòng (cũ 120.589.755), 224.309 protein, 3.048.864.431 byte (2,84 GiB, khớp ước tính 3,05 GB của ticket 17), `validate_submission` exit 0 không có vấn đề, tối đa 1.500 term mỗi protein, không có Confidence <= 0, tối đa 3 chữ số có nghĩa, số thập phân thường. Ghi 556,5 s, tổng khoảng 840 s. Số liệu đầy đủ ở mục 8 của `docs/experiments/14-test-superset.md`. Sửa phụ: Makefile thiếu `PYTHONPATH=/workspace/src` trong `RUN`.

Giới hạn kích thước (checkbox 3, đối chiếu 2026-11-30 trong `docs/research/kaggle-rules.md`): Kaggle Staff xác nhận giới hạn mặc định của nền tảng là 20 GB; file 2,84 GiB nằm dưới mức đó. Chưa xác lập được quy định riêng của CAFA 6 từ nguồn đọc được, nên việc cuộc thi chấp nhận file vẫn chưa kiểm chứng. Ticket không nộp Kaggle và việc nộp phụ thuộc cuộc thi còn mở. Chủ dự án quyết định có thay `submission.tsv` cũ hay không.
