# 13: Ensemble

**What to build:** Kết hợp Homology transfer và MLP trên embedding, chọn trọng số trên validation, rồi Prediction propagation.

**Blocked by:** 08, 10, 11, 12

**Status:** ready-for-agent

- [ ] Trọng số kết hợp chọn trên validation (Cluster split) và được kiểm tra thêm bằng validation gần đúng cho PK của ticket 11
- [ ] Ensemble tốt hơn từng nguồn riêng lẻ trên validation, hoặc ghi rõ lý do nếu không
- [ ] Kết quả đi qua Prediction propagation và giới hạn 1.500 term; deterministic khi cố định seed và cấu hình
