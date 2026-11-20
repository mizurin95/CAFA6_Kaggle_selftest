# 08: Homology transfer (DIAMOND)

**What to build:** Dự đoán từ các hit DIAMOND, Confidence tính theo mức tương đồng, đánh giá trên Cluster split.

**Blocked by:** 07

**Status:** ready-for-agent

- [ ] Khi đánh giá validation, database DIAMOND chỉ gồm protein ở các fold khác (test chống tự tra chính nó)
- [ ] Confidence là hàm của mức tương đồng; hit tốt hơn có Confidence cao hơn
- [ ] Báo cáo Weighted F-max theo Aspect và ghi vào experiment log
- [ ] Nguồn dự đoán đi qua Prediction propagation và giới hạn 1.500 term
