# 08: Homology transfer (DIAMOND)

**What to build:** Dự đoán từ các hit DIAMOND, Confidence tính theo mức tương đồng, đánh giá trên Cluster split.

**Blocked by:** 07

**Status:** resolved

- [x] Khi đánh giá validation, database DIAMOND chỉ gồm protein ở các fold khác (test chống tự tra chính nó)
- [x] Confidence là hàm của mức tương đồng; hit tốt hơn có Confidence cao hơn
- [x] Báo cáo Weighted F-max theo Aspect và ghi vào experiment log
- [x] Nguồn dự đoán đi qua Prediction propagation và giới hạn 1.500 term

## Answer

Báo cáo đầy đủ: `docs/experiments/08-homology-transfer.md`. Code: `src/cafa6/homology/` (`HomologyPredictor` đúng interface predictor của `cafa6.submission`), test: `tests/homology/`.

- Database DIAMOND của fold k chỉ gồm protein ở các fold khác; test tự động kiểm tra không hit nào về chính query hay protein cùng fold.
- Chọn `bitscore_vote` (mỗi hit bỏ phiếu cho Label set của nó, trọng số bitscore, chuẩn hóa theo tổng, nhân identity hit tốt nhất) trên fold 0 trong 4 hàm; tốt hơn `max_identity` rất nhiều.
- Weighted F-max 5 fold, macro MF/BP/CC = 0,569 / 0,368 / 0,484 (baseline 0,363 / 0,223 / 0,358); micro = 0,474 / 0,288 / 0,392 (baseline 0,162 / 0,192 / 0,283). Là validation score kiểu NK, không phải official score.
- 83,7% protein validation có ít nhất một hit; protein không hit nhận 0. Điểm tăng theo identity hit tốt nhất rồi phẳng từ khoảng 40%.
- DIAMOND `--sensitive`, 4 thread: khoảng 36 s cho 16.481 query vs 65.923 protein, RAM đỉnh khoảng 356 MB; ước lượng Test superset (224.309 query vs 82.404): khoảng 10 phút, dưới 1 GB (ngoại suy, chưa chạy).
- Cảnh báo: trường `peak_rss_mb` trong hai record log đầu là số sai (ru_maxrss kế thừa của tiến trình cha); đã sửa code, số đúng ghi trong báo cáo.
