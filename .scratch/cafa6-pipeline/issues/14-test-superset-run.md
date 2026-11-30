# 14: Chạy trên Test superset và kiểm chứng submission

**What to build:** Tạo và kiểm chứng file submission cuối cho Test superset. Không mặc định rằng có thể nộp lên Kaggle.

**Blocked by:** 06, 13

**Status:** resolved

- [x] Tính embedding và dự đoán cho toàn bộ 224.309 protein của Test superset trong giới hạn RAM/VRAM
- [x] File submission qua mọi kiểm tra của Submission writer (định dạng, Confidence, 1.500 term sau propagation, protein và GO term hợp lệ)
- [x] Ghi lại cấu hình, seed và phiên bản các thành phần để tái lập
- [x] Ghi nhận rằng việc nộp lên Kaggle phụ thuộc vào việc cuộc thi còn mở; ticket này chỉ yêu cầu tạo và kiểm chứng file

## Answer

Báo cáo đầy đủ: `docs/experiments/14-test-superset.md`. Cấu hình: `Homology + MLP(ProtT5)` (không trích ESM2), trọng số `artifacts/ensemble/weights_prott5.json`, `configs/ticket14_ensemble.json`.

- File `artifacts/test_superset/submission.tsv`: 120.589.755 dòng, 224.309 protein (đủ), 2,69 GiB, tối đa 1.500 term mỗi protein (6.228 protein chạm cap). `validate_submission` exit code 0, không có vấn đề nào.
- Embedding ProtT5 cho 224.309 protein: khoảng 4,7 giờ (82.404 protein Train lấy từ cache), VRAM đỉnh 4,38 GiB, RAM đỉnh 3,45 GiB. DIAMOND Test với toàn Train: 612 s, 88,3% protein có hit. Dự đoán và ghi file: 9 phút, RAM đỉnh 2,74 GiB.
- Quyết định: loại self-hit (82.146 dòng) vì mọi protein Train đều nằm trong Test superset; nhất quán với validation của ticket 08/13.
- Sự cố đã sửa: `DiskCache` mở quá nhiều memory map (`Too many open files`), giới hạn 128 map mở, resume từ cache.
- Seed, phiên bản và commit ghi ở `artifacts/experiments/runs.jsonl` (`kind: test-superset-submission`). `make test`: 219 passed.
- **Việc nộp lên Kaggle phụ thuộc vào việc cuộc thi còn mở và KHÔNG được thử.** Chỉ kiểm chứng định dạng; không có điểm nào trên Test superset; điểm validation nội bộ của ticket 13 không phải official score.
