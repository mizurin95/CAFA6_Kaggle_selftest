# 16: Quy ước Final score và nhóm rỗng

**What to build:** Metric nội bộ không còn che giấu nhóm Knowledge group bị thiếu: Final score trả NaN nếu bất kỳ Knowledge group nào rỗng, và báo cáo trên Cluster split chỉ dùng `nk_mean`. Hành vi này là quy ước nội bộ, chưa xác nhận với evaluator chính thức.

**Blocked by:** 15

**Status:** ready-for-agent

- [ ] Final score trả NaN (kèm lý do/nhóm thiếu) khi có Knowledge group rỗng; hành vi "bỏ qua NaN khi lấy trung bình" bị gỡ ở mức Final score
- [ ] Nhóm có protein nhưng không có dự đoán nào cho fmax = 0.0; nhóm không có protein cho NaN; test phủ cả hai
- [ ] Mọi báo cáo và log trên Cluster split chỉ trình bày `nk_mean` (không gọi là Final score); test cập nhật theo
- [ ] Spec và docstring ghi rõ đây là quy ước nội bộ chưa xác nhận với evaluator chính thức; thêm mục đối chiếu quy tắc nhóm rỗng với CAFA-evaluator đã ghim (ghi kết quả đối chiếu, hoặc ghi rằng chưa kiểm chứng được)
- [ ] Test cross-check cafaeval hiện có vẫn xanh
