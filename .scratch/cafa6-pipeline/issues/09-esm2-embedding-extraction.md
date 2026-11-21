# 09: Trích embedding ESM2

**What to build:** Trích embedding ESM2 theo batch, cache ra đĩa, kiểm soát bộ nhớ trên GPU 8 GB, và xử lý có chủ đích sequence dài hơn cửa sổ model.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [ ] Trích embedding cho một tập con rồi toàn bộ Train set trên GPU 8 GB không bị tràn RAM/VRAM (batch size tự thích ứng hoặc báo lỗi rõ ràng)
- [ ] Cache trên đĩa; lần chạy sau tái sử dụng cache và không tính lại
- [ ] Sequence dài hơn 1022 aa được cắt hoặc dùng sliding window theo một chính sách có tên; ghi rõ cách chọn
- [ ] Embedding deterministic với cùng model và đầu vào; ước tính thời gian cho 224.309 sequence của Test superset
- [ ] Model weights nằm trong volume cache của Docker

## Answer

Implemented in 8bf3321 (`cafa6.embeddings`). ESM2 650M fp16, sliding-window policy, ~14 seq/s, peak VRAM 2.8 GiB, Test superset estimate 4-5 h.
