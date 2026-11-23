# 12: Embedding thứ hai (ProtT5) và so sánh

**What to build:** Thêm ProtT5, so sánh ESM2, ProtT5 và kết hợp trên validation.

**Blocked by:** 09, 10

**Status:** ready-for-agent

- [ ] Trích embedding ProtT5 với cùng cơ chế batch, cache và kiểm soát bộ nhớ
- [ ] So sánh ESM2, ProtT5 và kết hợp bằng Weighted F-max theo Aspect trên cùng Cluster split
- [ ] Ghi kết luận chọn embedding (câu hỏi mở của spec) cùng chi phí tính toán
- [ ] Nếu ProtT5 không khả thi trên GPU 8 GB (thiếu bộ nhớ hoặc quá chậm), ticket vẫn được coi là hoàn thành khi có báo cáo benchmark (bộ nhớ, tốc độ, cấu hình đã thử) và quyết định không dùng ProtT5; khi đó ticket 13 chỉ dùng các embedding còn lại
- [ ] Dùng cùng cơ chế theo dõi thời gian thực như ticket 10 (log từng epoch, trang HTML tự làm mới); với bước trích embedding thì log tiến độ theo lô (số sequence đã xong, tốc độ, VRAM, thời gian còn lại)
