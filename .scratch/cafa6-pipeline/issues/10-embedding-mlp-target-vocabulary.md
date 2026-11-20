# 10: MLP trên embedding và Target vocabulary

**What to build:** Train MLP riêng cho từng Aspect trên embedding ESM2 với Label set đã propagate, đồng thời thử nghiệm cách chọn Target vocabulary.

**Blocked by:** 07, 09

**Status:** ready-for-agent

- [ ] MLP riêng cho từng Aspect, train trên Cluster split; báo cáo Weighted F-max theo Aspect trong experiment log
- [ ] Thử nghiệm Target vocabulary theo ba cách: theo frequency, theo độ phủ IA, và theo Weighted F-max trên validation; so sánh kết quả với nhiều kích thước K
- [ ] Ghi kết luận về kích thước Target vocabulary cho từng Aspect (câu hỏi mở của spec)
- [ ] Nguồn dự đoán đi qua Prediction propagation và giới hạn 1.500 term; cố định seed
