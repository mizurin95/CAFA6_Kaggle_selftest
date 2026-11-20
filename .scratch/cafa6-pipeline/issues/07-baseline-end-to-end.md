# 07: Baseline end-to-end trên Cluster split

**What to build:** Chạy predictor prior qua toàn pipeline trên Cluster split, ra báo cáo Weighted F-max theo Aspect và lưu log mỗi lần chạy. Đây là tracer bullet đầu tiên chạy từ đầu đến cuối.

**Blocked by:** 03, 04, 06

**Status:** ready-for-agent

- [ ] Báo cáo Weighted F-max theo từng Aspect và Final score trên validation (Cluster split), gọi rõ là validation score nội bộ
- [ ] Mỗi lần chạy lưu cấu hình và kết quả vào experiment log để so sánh các lần chạy
- [ ] So sánh các chính sách giữ ancestor của ticket 05 bằng Weighted F-max và chọn mặc định có số liệu; với mỗi chính sách lưu cả Weighted F-max và số lượng term bị loại do giới hạn 1.500 term (trong experiment log)
- [ ] Chạy trong container và tái lập được khi cố định seed
