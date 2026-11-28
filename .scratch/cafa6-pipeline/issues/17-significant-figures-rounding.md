# 17: Làm tròn Confidence theo 3 chữ số có nghĩa

**What to build:** Submission writer ghi Confidence với tối đa 3 chữ số có nghĩa như spec (thay vì 3 chữ số thập phân), dạng thập phân thường không ký hiệu mũ, và ước tính tác động tới kích thước file trước khi chạy lại toàn bộ.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Writer làm tròn 3 chữ số có nghĩa và ghi dạng thập phân thường (ví dụ `0.000123`, không `1.23e-04`); không đặt sàn Confidence
- [ ] Không có giá trị 0 trong file; Prediction propagation (parent >= child) còn nguyên sau làm tròn, có test
- [ ] Validator và test ranh giới cập nhật (0,0123 thành 0,0123; 0,0004 thành 0,0004; giá trị gần 1)
- [ ] Đo kích thước trên một shard đại diện của Test superset, ước tính kích thước file cuối, và đối chiếu với giới hạn kích thước của Kaggle (ghi nguồn; nếu không xác minh được thì ghi rõ chưa kiểm chứng)
- [ ] Chưa chạy lại toàn bộ Test superset (thuộc ticket 22)
