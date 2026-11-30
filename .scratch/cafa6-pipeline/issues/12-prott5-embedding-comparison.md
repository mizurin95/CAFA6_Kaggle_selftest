# 12: Embedding thứ hai (ProtT5) và so sánh

**What to build:** Thêm ProtT5, so sánh ESM2, ProtT5 và kết hợp trên validation.

**Blocked by:** 09, 10

**Status:** resolved

- [x] Trích embedding ProtT5 với cùng cơ chế batch, cache và kiểm soát bộ nhớ
- [x] So sánh ESM2, ProtT5 và kết hợp bằng Weighted F-max theo Aspect trên cùng Cluster split
- [x] Ghi kết luận chọn embedding (câu hỏi mở của spec) cùng chi phí tính toán
- [x] Nếu ProtT5 không khả thi trên GPU 8 GB (thiếu bộ nhớ hoặc quá chậm), ticket vẫn được coi là hoàn thành khi có báo cáo benchmark (bộ nhớ, tốc độ, cấu hình đã thử) và quyết định không dùng ProtT5; khi đó ticket 13 chỉ dùng các embedding còn lại
- [x] Dùng cùng cơ chế theo dõi thời gian thực như ticket 10 (log từng epoch, trang HTML tự làm mới); với bước trích embedding thì log tiến độ theo lô (số sequence đã xong, tốc độ, VRAM, thời gian còn lại)

## Answer

Báo cáo đầy đủ: `docs/experiments/12-prott5-comparison.md`. Điểm là validation NK nội bộ trên Cluster split, không phải official score; một seed, 5 fold.

- **Khả thi**: `Rostlab/prot_t5_xl_half_uniref50-enc` fp16 chạy trên GPU 8 GB không OOM (lô 8.192 token, VRAM đỉnh 4,38 GiB, RAM 3,39 GiB). Benchmark 3.000 protein: 4,63 seq/s; trích thật 82.404 protein Train: 4,11 giờ (14.804 s, 5,48 seq/s). Ước tính Test superset 224.309 protein: khoảng 9-11 giờ (ESM2: 4-5 giờ). Mục "không khả thi" không áp dụng; ProtT5 không bị loại.
- **So sánh** (MLP ticket 10, frequency K = MF 3.000 / BP 3.000 / CC 1.500, 5 fold), Weighted F-max macro / micro:

| embedding (chiều) | MF | BP | CC |
|---|---|---|---|
| ESM2 (1.280) | 0.6289 / 0.4944 | 0.3834 / 0.3235 | 0.5871 / 0.4842 |
| ProtT5 (1.024) | 0.6322 / 0.4993 | 0.3921 / 0.3314 | 0.5999 / 0.4994 |
| ESM2 + ProtT5 (2.304) | 0.6326 / 0.5015 | 0.3944 / 0.3325 | 0.6003 / 0.4994 |

- **Kết luận**: ProtT5 hơn ESM2 ở BP (+0,009) và CC (+0,013) trên cả 5 fold (MF chỉ +0,003, trong nhiễu); nối chỉ thêm khoảng 0,001 so với ProtT5 một mình (trong nhiễu) nhưng tốn thêm 4-5 giờ trích Test. Khuyến nghị: ProtT5 một mình nếu chấp nhận 9-11 giờ trích Test ở ticket 14; ESM2 một mình (4-5 giờ) là phương án rẻ hơn, mất khoảng 0,008 nk_mean macro; không trích cả hai chỉ để nối. Giá trị của hai embedding trong ensemble (ticket 13) chưa được đo.
- Code: `src/cafa6/prott5/` (extractor, `extract` benchmark/trích có log tiến độ JSONL, `concat`), `tests/prott5/` (11 test).
