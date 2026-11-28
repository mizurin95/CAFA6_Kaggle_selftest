# 22: Tạo lại và kiểm chứng submission Test superset

**What to build:** File submission cuối cho 224.309 protein được tạo lại bằng writer mới (3 chữ số có nghĩa) và chính sách self-hit đã chốt ở ticket 19, rồi kiểm chứng định dạng. Tận dụng tối đa artifact đã có.

**Blocked by:** 21

**Status:** ready-for-agent

- [ ] Tái dùng embedding ProtT5 và model MLP đã có; chỉ chạy lại Homology hoặc ensemble nếu chính sách self-hit đổi ở ticket 19 (ghi rõ đã chạy lại hay không và lý do)
- [ ] File mới qua `validate_submission` (exit 0, không có vấn đề), đủ 224.309 protein, tối đa 1.500 term mỗi protein, không có Confidence 0
- [ ] Kích thước file được đối chiếu với giới hạn Kaggle đã ghi ở ticket 17 trước khi coi là hoàn tất
- [ ] `docs/experiments/14-test-superset.md` cập nhật số liệu mới (số dòng, kích thước, thời gian); vẫn ghi rằng việc nộp Kaggle phụ thuộc cuộc thi còn mở và ticket này không thử nộp
