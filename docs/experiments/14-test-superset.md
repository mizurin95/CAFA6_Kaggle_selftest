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
- File ticket 14 (2,69 GiB, 3 chữ số thập phân) và 120,6 triệu dòng: mỗi protein trung bình 538 dòng (sau propagation, tới 1.500). Giới hạn kích thước: xem cập nhật 2026-11-30 ở `17-rounding.md` (mặc định Kaggle 20 GB). Doc này mô tả file làm tròn 3 chữ số thập phân của lúc chạy ticket 14; file làm tròn hiện hành là mục 8.

## 8. Tạo lại với làm tròn 3 chữ số có nghĩa (ticket 22)

Việc nộp Kaggle vẫn phụ thuộc cuộc thi còn mở; **ticket 22 KHÔNG thử nộp**, file chỉ nằm cục bộ. Giới hạn kích thước mặc định của Kaggle là 20 GB (Kaggle Staff, 2026-11-30); quy định riêng của CAFA 6 chưa xác lập được (`docs/research/kaggle-rules.md`).

**Tái dùng, không chạy lại**: embedding ProtT5 (`artifacts/embeddings/test_prott5`), MLP `artifacts/ensemble/models/prott5.pt`, `weights_prott5.json`, và `artifacts/test_superset/hits.tsv.gz` (DIAMOND, tạo 24/11 với `drop_self_hits`, `-k 51`, giữ 50 hit, tức chính sách ADR 0002 giữ nguyên sau ticket 19). Mã homology/testsuperset từ ticket 14 chỉ đổi tên biến và thêm timeout ở `DiamondSearcher._run` (không đổi hành vi), nên hits không cũ. Chỉ chạy lại bước submission (đọc dự đoán thô, propagation, làm tròn, ghi, validate). Không huấn luyện lại, không tính lại embedding.

Lệnh (container `--memory 4g --cpus 4 --gpus all`, `-e PYTHONPATH=/workspace/src`): `python -m cafa6.submission --data-dir Data --output artifacts/test_superset/submission_sig3.tsv --config configs/ticket14_ensemble.json --predictor cafa6.testsuperset:build_ensemble_predictor`. File mới ghi ở đường dẫn riêng; file cũ `submission.tsv` giữ nguyên chờ chủ dự án quyết định.

| mục | ticket 14 (cũ) | ticket 22 (mới) |
|---|---|---|
| dòng | 120.589.755 | 120.590.430 (+675) |
| protein | 224.309 | 224.309 (cùng tập) |
| kích thước | 2.892.316.319 byte (2,69 GiB) | 3.048.864.431 byte (2,84 GiB), +5,4% |
| dòng mỗi protein | min 49, trung vị 432, TB 537,6, max 1.500 | min 49, trung vị 432, TB 537,6, max 1.500 |
| protein chạm cap 1.500 | 6.228 | 6.229 |
| Confidence trung vị / p90 / p99 | 0,011 / 0,141 / 0,681 | 0,0114 / 0,141 / 0,681 (mẫu 2% dòng) |
| thời gian | ghi 543,8 s; tổng 803,9 s | ghi 556,5 s; tổng khoảng 840 s (gồm validator) |

- `validate_submission`: **exit code 0, không có vấn đề** (đọc từ mã thoát của `cafa6.submission`). Kiểm tra độc lập bằng pandas: đủ 224.309 protein, tối đa 1.500 dòng mỗi protein, không có Confidence <= 0 hay > 1, mọi giá trị là số thập phân thường (không số mũ), tối đa 3 chữ số có nghĩa.
- Khác biệt theo protein: chỉ 24 protein đổi số dòng (+675 dòng tổng, 4 đến 161 dòng mỗi protein), do dòng Confidence < 0,0005 không còn bị bỏ vì làm tròn ra 0. 224.285 protein còn lại giữ số dòng.
- Kích thước 3,05 GB (2,84 GiB) khớp ước tính ticket 17 (khoảng 3,05 GB). Đối chiếu (2026-11-30): nằm dưới giới hạn mặc định 20 GB của Kaggle; quy định riêng của CAFA 6 chưa xác lập được. Nếu sau này có giới hạn thấp hơn, cắt `max_terms` hoặc bỏ dòng Confidence nhỏ.
- Phát hiện phụ: `make submission` thiếu `PYTHONPATH=/workspace/src` trong `RUN` (container không cài `cafa6`, `python -m cafa6...` lỗi `ModuleNotFoundError`); đã sửa trong Makefile.
