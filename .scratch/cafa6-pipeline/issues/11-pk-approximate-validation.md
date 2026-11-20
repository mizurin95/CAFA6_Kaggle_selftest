# 11: Validation gần đúng cho nhóm PK

**What to build:** Giả lập trường hợp protein đã có Annotation nhận thêm term mới bằng cách giữ lại một phần Annotation, để đo hiệu suất nhóm PK. Độc lập với model.

**Blocked by:** 07

**Status:** ready-for-agent

- [ ] Giữ lại một phần Annotation của protein train để làm phần cần dự đoán, phần còn lại là known annotations đưa vào Metric evaluator
- [ ] Kiểm soát annotation leakage: phần giữ lại không xuất hiện trong dữ liệu train hoặc database dùng cho dự đoán; có test tự động
- [ ] Báo cáo ghi rõ đây là phương pháp gần đúng, không phải official PK score (không có dữ liệu Annotation theo thời gian)
- [ ] Chạy được với predictor baseline của ticket 07; nếu phương pháp không khả thi thì ghi kết luận phủ định có lý do để không chặn ticket 13
