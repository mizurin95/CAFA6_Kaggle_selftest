# 13: Ensemble

**What to build:** Kết hợp Homology transfer và MLP trên embedding, chọn trọng số trên validation, rồi Prediction propagation.

**Blocked by:** 08, 10, 11, 12

**Status:** resolved

- [x] Trọng số kết hợp chọn trên validation (Cluster split) và được kiểm tra thêm bằng validation gần đúng cho PK của ticket 11
- [x] Ensemble tốt hơn từng nguồn riêng lẻ trên validation, hoặc ghi rõ lý do nếu không
- [x] Kết quả đi qua Prediction propagation và giới hạn 1.500 term; deterministic khi cố định seed và cấu hình

## Answer

Báo cáo đầy đủ: `docs/experiments/13-ensemble.md`. Code: `src/cafa6/ensemble/` (`EnsemblePredictor`, `MlpPredictor`, blend, chọn trọng số, cache out-of-fold, chấm); test: `tests/ensemble/`.

- **Quy tắc**: blend theo Aspect `Confidence = w_h * Homology + sum_m w_m * MLP_m`; protein không có hit homology chỉ dùng MLP (trọng số MLP chuẩn hóa về tổng 1). Không dùng stacker (blend đã vượt từng nguồn ở mọi fold). **Hai quy trình chọn trọng số khác nhau, đừng nhầm** (sửa ở ticket 18): (1) các điểm bên dưới dùng trọng số chọn trên fold selector `(k+1) mod 5` (3.000 protein ngẫu nhiên, lưới xác định) rồi áp cho cả fold `k`; fold `k` không tham gia chọn. (2) Trọng số **triển khai** cho ticket 14 (`artifacts/ensemble/weights_*.json`) chọn trên **5.000 protein OOF gộp** (1.000 mỗi fold, gồm cả các fold được chấm), nên điểm bên dưới KHÔNG phải điểm của chính bộ trọng số đã triển khai, và bộ này không dùng để báo điểm vì tập chọn chồng lên tập chấm. Cả hai chỉ giảm selection bias ở mức nhất định, không phải nested validation độc lập; xem `docs/experiments/18-cross-fitted-weights.md`.
- **Weighted F-max macro (nk_mean; MF / BP / CC), 5 fold**: Homology 0,4733 (0,569 / 0,368 / 0,484); MLP ESM2 0,5332; MLP ProtT5 0,5414; **Homology + ESM2 0,5498** (0,643 / 0,412 / 0,594); **Homology + ProtT5 0,5570** (0,647 / 0,418 / 0,606); **Homology + cả hai MLP 0,5597** (0,651 / 0,419 / 0,609); Homology + MLP concat 0,5567. Micro cùng thứ tự (0,4488 / 0,4571 / 0,4605). Ensemble hơn từng nguồn ở cả 5 fold, cả 3 Aspect.
- **Khuyến nghị embedding cho Test superset**: trích **ProtT5 trước** (9-11 giờ; hơn ESM2 +0,007 trong ensemble, nhất quán mọi fold); ESM2 thêm chỉ được +0,0027 (4-5 giờ nữa, tùy chọn nếu còn ngân sách); không trích để nối.
- **PK-like / LK-like (mô phỏng gần đúng, không phải official PK)**: PK-like random macro mean 0,362 (cả hai) so với baseline prior ticket 11 là 0,187; LK-like 0,560 so với 0,302; cùng thứ tự với NK.
- **Ancestor policy** (fold 0, ensemble, cap 1.500 / 300 / 100 / 50): `drop_branch` loại thêm vài nghìn term nhưng chênh điểm không quá 0,0008 và không nhất quán dấu; giữ `keep_ancestors`.
- Kết quả qua `cafa6.postprocess` (Prediction propagation + 1.500 term); deterministic với seed và cấu hình cố định (test và điểm fold 0 bằng nhau từng bit giữa hai lần chạy). Bản lưu: MLP toàn Train `artifacts/ensemble/models/{esm2,prott5}.pt`, trọng số cho ticket 14 `artifacts/ensemble/weights_*.json`.
