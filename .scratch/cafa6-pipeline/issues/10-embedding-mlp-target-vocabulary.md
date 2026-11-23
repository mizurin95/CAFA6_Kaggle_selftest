# 10: MLP trên embedding và Target vocabulary

**What to build:** Train MLP riêng cho từng Aspect trên embedding ESM2 với Label set đã propagate, đồng thời thử nghiệm cách chọn Target vocabulary.

**Blocked by:** 07, 09

**Status:** ready-for-agent

- [ ] MLP riêng cho từng Aspect, train trên Cluster split; báo cáo Weighted F-max theo Aspect trong experiment log
- [ ] Thử nghiệm Target vocabulary theo ba cách: theo frequency, theo độ phủ IA, và theo Weighted F-max trên validation; so sánh kết quả với nhiều kích thước K
- [ ] Ghi kết luận về kích thước Target vocabulary cho từng Aspect (câu hỏi mở của spec)
- [ ] Nguồn dự đoán đi qua Prediction propagation và giới hạn 1.500 term; cố định seed
- [ ] Theo dõi train theo thời gian thực: vòng train ghi một dòng JSON mỗi N bước và mỗi epoch vào log riêng của lần chạy (flush ngay), gồm loss train, loss validation, Weighted F-max validation theo từng Aspect, tốc độ (mẫu/giây), VRAM đang dùng và thời gian còn lại ước tính
- [ ] Một trang HTML tự làm mới (không cần cài thêm thư viện) đọc log đó và vẽ đường loss và Weighted F-max; mở được từ trình duyệt qua một cổng cục bộ khi chạy trong container, và có một lệnh khởi động nó
- [ ] Weighted F-max mỗi epoch tính trên một tập con validation cố định (ghi rõ kích thước và seed); điểm đầy đủ chỉ tính ở cuối lần chạy
- [ ] Cuối mỗi lần chạy, bản ghi đầy đủ (cấu hình, điểm từng Aspect, thời gian, đường cong train) được thêm vào experiment log chung
