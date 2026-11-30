# Ticket 14: Chạy trên Test superset và kiểm chứng submission

Tạo file submission cho toàn bộ 224.309 protein của Test superset bằng `Homology + MLP(ProtT5)` (quyết định của chủ dự án; KHÔNG trích embedding ESM2) và kiểm chứng bằng `validate_submission`.

## Giới hạn quan trọng

- **Việc nộp lên Kaggle phụ thuộc vào việc cuộc thi còn mở. Ticket này KHÔNG thử nộp**, chỉ tạo và kiểm chứng file.
- Kiểm chứng ở đây là kiểm chứng **định dạng** (validator của Submission writer). Test superset không có nhãn nên **không có điểm số nào** được tính trên nó. Các con số điểm trong báo cáo ticket 13 là validation nội bộ kiểu NK trên Cluster split, KHÔNG phải official score CAFA 6; điểm Test thật có thể khác (nhiều protein Test giống Train hơn, hoặc trùng hẳn).

## 1. Kết quả

| mục | giá trị |
|---|---|
| protein trong Test superset | 224.309 (trùng Train: 82.404, cùng chuỗi; mới: 141.905) |
| dòng trong file | 120.589.755 |
| protein có dòng trong file | 224.309 (đủ) |
| kích thước file | 2.892.316.319 byte (2,69 GiB) |
| dòng mỗi protein | nhỏ nhất 49, trung vị 432, trung bình 537,6, lớn nhất 1.500 (6.228 protein chạm cap) |
| Confidence | trung vị 0,011; p90 0,14; p99 0,681 |
| `validate_submission` | **exit code 0, không có vấn đề nào** (định dạng, Confidence trong (0, 1] tối đa 3 chữ số, tối đa 1.500 term mỗi protein sau propagation, protein thuộc Test superset, GO term hợp lệ) |

File: `artifacts/test_superset/submission.tsv` (ngoài git). Exit code đọc trực tiếp từ giá trị trả về của `cafa6.submission.main` (0).

## 2. Cấu hình và tái lập

- Submission: `python -m cafa6.submission --data-dir Data --output artifacts/test_superset/submission.tsv --config configs/ticket14_ensemble.json --predictor cafa6.testsuperset:build_ensemble_predictor` (CLI mới có tham số `--predictor MODULE:FACTORY`; khóa `predictor` trong file config được truyền cho factory).
- Seed 0; `max_terms` 1.500, `ancestor_policy` `keep_ancestors`, làm tròn 3 chữ số. Trọng số `artifacts/ensemble/weights_prott5.json`: BP w_h 0,6 / ProtT5 0,4; CC 0,5 / 0,5; MF 0,6 / 0,4 (chọn trên 5.000 protein out-of-fold gộp từ 5 fold, 1.000 mỗi fold, xem ticket 13 mục 2. Đây KHÔNG phải quy trình fold selector `(k+1) mod 5` đứng sau các điểm validation của ticket 13: tập chọn chồng lên các fold được chấm, nên điểm ticket 13 không phải điểm của bộ trọng số này. Lý do: file nộp cần một bộ trọng số duy nhất; xem `18-cross-fitted-weights.md` cho điểm với trọng số chọn chéo). MLP: `artifacts/ensemble/models/prott5.pt` (huấn luyện trên toàn Train set, seed 0, 12 epoch).
- MLP thực tế: `artifacts/ensemble/models/prott5.pt`, Target vocabulary K theo `DEFAULT_K` của `cafa6.ensemble.oof` (khớp record `runs.jsonl`): **MF 3.000 / BP 3.000 / CC 1.500**, chọn theo frequency, 12 epoch, seed 0.
- Phiên bản thành phần: torch 2.15.0+cu132, transformers 5.23.0, numpy 2.1.2, pandas 3.1.1, DIAMOND 2.1.10; mô hình `Rostlab/prot_t5_xl_half_uniref50-enc`, float16, sliding_window 1.022.
- Commit: mã ticket 14 nằm ở commit `1e99304` (cha là `e45d5b6`, merge vào nhánh tích hợp ở `efc7708`); `e45d5b6` là commit nền ghi trong `git_commit` của record. Chuỗi ghi chú "ticket 14 code committed on the worktree branch" trong record chỉ là mô tả lúc chạy và không còn đúng: mã đã được merge, không còn nằm riêng trên nhánh worktree.
- Record đầy đủ (cấu hình, phiên bản, trọng số, thời gian): `artifacts/experiments/runs.jsonl`, `kind: "test-superset-submission"`, nhãn `ticket14-homology-prott5`. File log này nằm trong `artifacts/` (ngoài git, chỉ append), tại checkout chính của dự án; không được commit.

## 3. Trích embedding ProtT5 (224.309 protein)

- `python -m cafa6.prott5.extract --fasta Data/Test/testsuperset.fasta --out artifacts/embeddings/test_prott5 --dash-root artifacts/training`, container `--memory 5g --cpus 4`, resumable qua cache sha1 (`artifacts/embeddings/cache`). Log thời gian thực `artifacts/training/extract-prott5-test_prott5/train_log.jsonl` (dashboard `cafa6-dash` đọc được; dashboard giữ nguyên, không đụng).
- 82.404 protein trùng Train lấy từ cache sẵn có (kiểm tra: embedding của 500 protein Train đầu khớp embedding Train cũ, chênh lớn nhất 0,0); phần còn lại tính mới.
- Thời gian: lần chạy đầu 16.090 s (khoảng 4,5 giờ, tới 180.736/224.309 thì dừng), lần chạy tiếp 737 s; **tổng khoảng 16.830 s = 4,7 giờ** (ước lượng ở ticket 12 là 9-11 giờ cho cả Test, nhưng 82.404 protein đã có trong cache). VRAM đỉnh 4,38 GiB (torch), RAM đỉnh 3,45 GiB, không OOM GPU (`oom_retries` 0).
- **Sự cố, đã sửa**: lần chạy đầu thoát với `OSError: [Errno 24] Too many open files` vì `DiskCache` giữ một memory map mở cho mỗi shard (khoảng 2.000 shard vượt giới hạn fd 1.024 của container). Cache sha1 giữ nguyên mọi chunk đã xong nên chạy tiếp từ đó. Sửa: `DiskCache` giữ tối đa 128 map mở (`MAX_OPEN`), thêm `tests/embeddings/test_cache_open_files.py`; chạy lại thêm `--ulimit nofile=65536`.
- Kết quả: `embeddings.npy` 224.309 x 1.024 float16 (459 MB), hữu hạn, không có hàng toàn 0.

## 4. Homology transfer (DIAMOND, Test superset với toàn Train set)

- `python -m cafa6.testsuperset` (`--sensitive`, e-value 1e-3, `-k 51`, 3 thread, container `--memory 4g`): 612 s truy vấn (tổng 655 s), RAM đỉnh của DIAMOND 559 MB, tiến trình Python 1,0 GiB. Ước lượng ở ticket 08 là khoảng 10 phút: đúng.
- **Quyết định về self-hit**: cả 82.404 protein Train đều nằm trong Test superset với chuỗi giống hệt, nên tìm kiếm thẳng sẽ cho mỗi protein một hit 100% identity với chính nó và sao chép Label set của nó. Trong validation (ticket 08, 13) database chỉ gồm các fold khác nên không bao giờ có self-hit, và MLP được chấm trên protein nó chưa học. Để submission nhất quán với những gì đã validation, **loại hit có query == subject** (82.146 dòng bị loại trong tổng 4.278.496; 258 protein Train không có self-hit trong kết quả), rồi giữ 50 hit tốt nhất theo bitscore (chạy `-k 51` để sau khi bỏ self-hit vẫn còn 50). Protein Train khác có chuỗi trùng hẳn dưới accession khác **được giữ** (là homology hợp lệ). Hệ quả: với 82.404 protein trùng Train, ensemble không tận dụng nhãn đã biết của chính chúng (giống cách ticket 06/13 dự đoán, chỉ nhìn sequence); nếu mục tiêu là điểm PK/LK trên protein có Annotation cũ thì đây là lựa chọn thận trọng, không tối ưu cho trường hợp đó.
- Kết quả: 4.174.044 dòng hit; 198.161/224.309 protein (88,3%) có ít nhất một hit (validation fold 0 ghi nhận khoảng 84%; Test có nhiều protein giống Train hơn). Protein không hit dùng MLP riêng (quy tắc blend ticket 13).

- **Trạng thái ADR 0002 sau ticket 19**: quyết định loại self-hit vẫn `accepted` và được giữ nguyên (`19-self-hit-pk.md`); thử nghiệm PK-like gần đúng chỉ với Homology transfer, chưa thử ensemble, và kết luận phụ thuộc vào việc evaluator chính thức có loại Known annotation hay không (chưa kiểm chứng).

## 5. Dự đoán và submission

- Container `--memory 4g --cpus 4 --gpus all`. Ghi file mất 543,8 s, tổng cộng cả validator 803,9 s; RAM đỉnh 2,74 GiB; VRAM đỉnh 0,09 GiB. Ước lượng từ thử 2.000 protein (4,7 s dự đoán + 4,2 s post-process) cho khoảng 17 phút: thực tế khoảng 9 phút để dự đoán và ghi, 4,3 phút cho validator.
- Ghi theo shard 2.000 protein, ghi file tạm rồi đổi tên nên một lần chạy dở không để lại file hỏng.

## 6. Kiểm thử

- `tests/testsuperset/test_pipeline.py`: `drop_self_hits` (chỉ bỏ query == subject, giữ N hit tốt nhất, giữ bản trùng khác accession, đầu vào rỗng), `embedding_lookup` (đúng thứ tự yêu cầu), CLI `--predictor` đầu-cuối trên dữ liệu nhỏ (factory nhận config, file qua validator). `tests/embeddings/test_cache_open_files.py`.
- `make test` toàn bộ: **219 passed** trong 221,9 s (6 cảnh báo pandas từ thư viện cafaeval).

## 7. Điều tài liệu này không nói

- Không có điểm trên Test superset; không biết file sẽ được chấm ra sao ngoài việc nó hợp lệ về định dạng.
- Chưa thử nộp Kaggle (phụ thuộc cuộc thi còn mở).
- Một seed; trọng số chọn cho NK, không tối ưu riêng cho PK/LK; chưa kiểm chứng việc bỏ self-hit tốt hơn hay kém hơn giữ self-hit trên điểm thật (không có nhãn để đo).
- File 2,69 GiB và 120,6 triệu dòng: mỗi protein trung bình 538 dòng (sau propagation, tới 1.500). Kích thước Kaggle cho phép chưa được kiểm tra ở đây và vẫn CHƯA KIỂM CHỨNG sau ticket 17; với làm tròn 3 chữ số có nghĩa file ước tính khoảng 3,05 GB (2,84 GiB), file này (2,69 GiB) chưa được tạo lại (ticket 22). Doc này mô tả file làm tròn 3 chữ số thập phân của lúc chạy (ticket 14); làm tròn hiện hành xem `17-rounding.md`.
