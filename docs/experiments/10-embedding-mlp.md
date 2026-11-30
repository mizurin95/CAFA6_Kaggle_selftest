# Ticket 10: MLP trên embedding ESM2 và Target vocabulary

MLP riêng cho từng Aspect (MF, BP, CC) trên embedding ESM2 của 82.404 protein Train set, train trên Cluster split bằng BCE với Label set (Label propagation) giới hạn trong Target vocabulary của Aspect đó. Dự đoán đi qua `cafa6.postprocess` (Prediction propagation, giới hạn 1.500 term, giữ `keep_ancestors`) rồi chấm bằng `cafa6.metric.evaluate`.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Đây là **validation score nội bộ kiểu NK** trên Cluster split, KHÔNG phải official score của CAFA 6 và không so với leaderboard (xem `07-baseline.md`). Chỉ có nhóm NK, không có LK/PK; "nk_mean" là trung bình ba Aspect trong NK, là số tổng hợp duy nhất được báo trên Cluster split.
- Cluster split không loại hết leakage (ADR 0001). Con số của MLP (đặc biệt MF 0,63 và CC 0,59) có thể cao hơn điểm thật trên protein mới hoàn toàn, vì protein đồng nguồn (homolog xa, dưới ngưỡng MMseqs2) vẫn có thể rơi vào fold khác. Dùng để **so sánh tương đối** giữa các cấu hình, không dùng làm dự báo leaderboard.
- Độ nhiễu giữa fold: std 0,002-0,005 (bảng 3). Chênh lệch dưới khoảng 0,005 giữa hai cấu hình không đáng kể.

## 1. Thiết lập

| mục | giá trị |
|---|---|
| Embedding | `facebook/esm2_t33_650M_UR50D`, mean-pool, float16, sliding window 1022/256 cho sequence dài (extractor ticket 04), 1280 chiều |
| Trích embedding 82.404 protein | 4.890 s (81,5 phút), 78.189 sequence tính mới + 4.080 lấy từ cache, VRAM đỉnh 2,01 GiB (torch), RAM container ~1,1 GiB |
| Mô hình | Linear(1280, 1024) - LayerNorm - ReLU - Dropout 0,3 - Linear(1024, K); bias khởi tạo bằng logit tần suất; chuẩn hóa đầu vào theo mean/std của các fold train |
| Huấn luyện | BCE, AdamW (lr 1e-3, weight decay 1e-2), OneCycle, batch 256, **12 epoch cố định** (không early stopping trên fold validation nên validation không ảnh hưởng mô hình), seed 0 |
| Validation | Cluster split 5 fold: train 4 fold, validate fold còn lại; thí nghiệm nhanh dùng fold 0, số cuối dùng cả 5 fold |
| Chấm | Weighted F-max NK, macro (mặc định) và micro; truth = toàn bộ Annotation của protein trong Aspect (term ngoài vocabulary tính là bỏ sót) |
| Hậu xử lý | Confidence >= 0,005 -> Prediction propagation -> giới hạn 1.500 term (`keep_ancestors`) -> làm tròn 3 chữ số (như file submission) |

### Cách chọn Target vocabulary

Tất cả chỉ dùng các fold train (trừ phương pháp 3, có fold selector riêng):

1. **frequency**: K term có nhiều Label set nhất.
2. **ia_coverage**: K term có khối lượng IA lớn nhất, xếp theo `count x IA` (đây là cách tham lam cho độ phủ IA tích lũy cao nhất với K term; root IA 0 xếp cuối).
3. **validation_fmax**: train một mô hình tham chiếu (vocabulary = top frequency, MF 6.000, BP 8.000, CC 3.000 term) trên các fold train trừ fold đang chấm và một **fold selector** `(f+1) mod 5`; dự đoán fold selector; với mỗi term tính đóng góp biên vào micro Weighted F-max ở ngưỡng tối ưu tau* (thêm một term làm F tăng khi `tp_t > F/2 x p_t`, trong đó `tp_t` là IA-weighted TP và `p_t` là IA-weighted số dự đoán của term); xếp giảm dần theo đóng góp. Fold đang chấm không nằm trong dữ liệu train của mô hình tham chiếu, nên điểm không bị lạc quan vì chọn trên chính validation (có test `test_validation_fmax_method_selector_fold_not_in_training`).

Cột "cov" trong bảng 2 là phần khối lượng IA của Aspect (trên fold train) mà vocabulary phủ.

## 2. So sánh ba cách chọn vocabulary (fold 0, macro / micro Weighted F-max)

Baseline ticket 07 (prior, 5 fold): macro MF 0,3632, BP 0,2226, CC 0,3576; micro MF 0,1621, BP 0,1918, CC 0,2831. Mọi dòng dưới đây cao hơn baseline rất nhiều.

### CC (2.746 term trong fold train; K = 3000 nghĩa là toàn bộ)

| K | frequency | ia_coverage | validation_fmax |
|---|---|---|---|
| 500 | 0.5807 / 0.4775 (90,0%) | 0.5818 / 0.4785 (94,0%) | 0.5823 / 0.4803 (84,1%) |
| 1000 | 0.5826 / 0.4814 (95,3%) | 0.5831 / 0.4813 (97,8%) | 0.5830 / 0.4811 (86,2%) |
| 1500 | 0.5836 / 0.4829 (97,8%) | 0.5847 / 0.4828 (99,3%) | 0.5824 / 0.4817 (88,6%) |
| 3000 | 0.5846 / 0.4839 (100%) | 0.5841 / 0.4828 (100%) | 0.5834 / 0.4831 (99,9%) |

### MF

| K | frequency | ia_coverage | validation_fmax |
|---|---|---|---|
| 500 | 0.6168 / 0.4699 (76,7%) | 0.6206 / 0.4781 (82,5%) | 0.6197 / 0.4780 (68,8%) |
| 1000 | 0.6255 / 0.4854 (85,1%) | 0.6269 / 0.4894 (89,6%) | 0.6266 / 0.4889 (75,5%) |
| 1500 | 0.6290 / 0.4906 (89,4%) | 0.6282 / 0.4922 (92,9%) | 0.6278 / 0.4907 (77,1%) |
| 3000 | 0.6325 / 0.4970 (95,4%) | 0.6320 / 0.4970 (97,5%) | 0.6307 / 0.4944 (81,5%) |
| 5000 | 0.6346 / 0.5016 (98,9%) | 0.6318 / 0.4972 (99,7%) | 0.6309 / 0.4955 (87,6%) |

### BP

| K | frequency | ia_coverage | validation_fmax |
|---|---|---|---|
| 500 | 0.3595 / 0.3034 (58,2%) | 0.3685 / 0.3124 (69,1%) | 0.3729 / 0.3149 (60,6%) |
| 1000 | 0.3715 / 0.3133 (69,9%) | 0.3749 / 0.3168 (80,1%) | 0.3784 / 0.3192 (68,4%) |
| 1500 | 0.3761 / 0.3182 (76,1%) | 0.3788 / 0.3198 (85,6%) | 0.3817 / 0.3224 (71,5%) |
| 3000 | 0.3820 / 0.3226 (85,7%) | 0.3819 / 0.3224 (93,4%) | 0.3843 / 0.3254 (74,1%) |
| 5000 | 0.3852 / 0.3253 (91,8%) | 0.3850 / 0.3242 (97,2%) | 0.3860 / 0.3260 (78,7%) |
| 8000 | 0.3868 / 0.3264 (96,0%) | 0.3858 / 0.3249 (99,3%) | 0.3865 / 0.3260 (95,9%) |

Một seed, một fold (fold 0): std giữa fold là 0,002-0,005 nên chênh lệch nhỏ hơn khoảng 0,003 giữa hai ô cùng K không phân biệt được. Run đơn lẻ ghi trong experiment log có nhãn `sweep`.

### Nhận xét

- **Kích thước K quan trọng hơn cách chọn.** Khi K đủ lớn (MF >= 3.000, BP >= 3.000, CC >= 1.000) ba cách chọn cho điểm khác nhau không quá 0,003, tức trong nhiễu.
- **Cách chọn chỉ có ý nghĩa khi K nhỏ.** Với BP K = 500: validation_fmax 0,3729, ia_coverage 0,3685, frequency 0,3595 (hơn frequency lần lượt 0,013 và 0,009, vượt nhiễu); ở K = 1.000 và 1.500 lợi thế còn khoảng 0,005-0,007. MF K = 500: ia_coverage và validation_fmax hơn frequency khoảng 0,003-0,004 (macro) và 0,008 (micro). CC gần như không phụ thuộc cách chọn. Lý do: khi K nhỏ, frequency tiêu K chỗ cho term phổ biến nhưng IA thấp (ít giá trị chấm), còn hai cách kia ưu tiên term nặng IA.
- **Độ phủ IA dự đoán điểm khá tốt nhưng không bão hòa tại 100%.** Điểm tăng chậm dần, và mức tăng cuối cùng (BP 5.000 -> 8.000: +0,0016 macro, +0,0011 micro) nằm trong nhiễu. validation_fmax ở K = 8.000 cũng bằng frequency dù phủ IA bằng nhau (96%) vì pool tham chiếu chỉ có 8.000 term (K = pool: cùng một tập).
- Frequency hơi tốt nhất ở K lớn nhất của MF (K = 5.000: 0,6346 / 0,5016 so với 0,6318 và 0,6309 của hai cách kia) nhưng chênh lệch này cũng sát nhiễu (std 0,004).

## 3. Số cuối: 5 fold, so với baseline ticket 07

Ba cấu hình, 5 fold, seed 0 (nhãn `final`). Mỗi giá trị là trung bình 5 fold, kèm std giữa fold.

**macro**

| cấu hình (K MF / BP / CC) | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| baseline ticket 07 (prior, top 1.000) | 0.3632 | 0.2226 | 0.3576 | 0.3145 |
| frequency 5.000 / 8.000 / 3.000 | **0.6307** +-0.0039 | **0.3889** +-0.0048 | **0.5879** +-0.0024 | **0.5358** |
| frequency 3.000 / 3.000 / 1.500 | 0.6289 +-0.0037 | 0.3834 +-0.0045 | 0.5871 +-0.0026 | 0.5332 |
| ia_coverage 3.000 / 3.000 / 1.500 | 0.6281 +-0.0039 | 0.3836 +-0.0042 | 0.5866 +-0.0017 | 0.5328 |

**micro**

| cấu hình | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| baseline ticket 07 | 0.1621 | 0.1918 | 0.2831 | 0.2123 |
| frequency 5.000 / 8.000 / 3.000 | **0.4980** +-0.0041 | **0.3273** +-0.0032 | **0.4841** +-0.0024 | **0.4365** |
| frequency 3.000 / 3.000 / 1.500 | 0.4944 +-0.0035 | 0.3235 +-0.0032 | 0.4842 +-0.0018 | 0.4340 |
| ia_coverage 3.000 / 3.000 / 1.500 | 0.4941 +-0.0046 | 0.3234 +-0.0031 | 0.4837 +-0.0022 | 0.4337 |

Từng fold của cấu hình tốt nhất (macro): MF 0,6346 / 0,6291 / 0,6251 / 0,6341 / 0,6304; BP 0,3868 / 0,3929 / 0,3866 / 0,3948 / 0,3834; CC 0,5846 / 0,5910 / 0,5874 / 0,5894 / 0,5868. Mọi fold, mọi Aspect đều vượt baseline xa (MF +0,27, BP +0,17, CC +0,23 macro).

Giới hạn 1.500 term: bước hậu xử lý luôn áp dụng cho mọi lần chấm (cả tập con mỗi epoch). Chưa đếm riêng số term bị cap loại với MLP (log không ghi); không có bằng chứng cap ảnh hưởng điểm, và chỉ cap theo Aspect (mỗi Aspect được chấm riêng, tối đa 1.500 term trên Aspect đó, chặt hơn mức 1.500 tổng của submission thật).

## 4. Kết luận: kích thước Target vocabulary theo Aspect (câu hỏi mở của spec)

Khuyến nghị (dựa trên fold 0 và 5 fold; K lớn thêm không vượt nhiễu):

| Aspect | K khuyến nghị | Cách chọn | Lý do |
|---|---|---|---|
| **CC** | **1.000-1.500** | frequency hoặc ia_coverage (không khác nhau) | K = 500 đã đạt 0,5807-0,5823; K = 1.500 là 0,5836-0,5847; toàn bộ 2.746 term chỉ thêm khoảng 0,001, trong nhiễu. Độ phủ IA 98-99% ở K = 1.500, khớp EDA. |
| **MF** | **3.000** (có thể 5.000 nếu RAM/VRAM thoải mái) | frequency | 1.500 -> 3.000 tăng khoảng 0,004 macro và 0,006 micro (vượt nhiễu); 3.000 -> 5.000 thêm 0,002 macro, 0,005 micro (sát nhiễu). Hợp với ước lượng EDA 1.500-3.000. |
| **BP** | **5.000** (8.000 chỉ thêm 0,002) | frequency, hoặc ia_coverage / validation_fmax nếu cần K nhỏ | BP là Aspect còn tăng đều đến 5.000 (1.500 -> 3.000: +0,006; 3.000 -> 5.000: +0,003). Nếu cần K nhỏ (<= 1.500) hãy dùng validation_fmax hoặc ia_coverage thay frequency (+0,006-0,013). EDA nói BP >= 3.000: số liệu đồng ý. |

Hai điều kiện cho kết luận: (1) nó đo trên validation NK nội bộ, có thể lạc quan do Cluster split chưa loại hết leakage; (2) so sánh chỉ một seed. Cấu hình `frequency 5.000 / 8.000 / 3.000` cho điểm cao nhất nhưng hơn cấu hình `3.000 / 3.000 / 1.500` chỉ 0,003 (macro nk_mean), trong khi tốn thêm tham số đầu ra; nếu cần cân bằng chi phí chọn K như bảng trên.

Chọn bằng frequency không kém hai cách còn lại khi K đủ lớn, nên **mặc định giữ frequency** (đơn giản, không cần fold selector và mô hình tham chiếu). validation_fmax tốn thêm một lần train tham chiếu mỗi fold nên chỉ nên dùng khi K phải nhỏ.

## 5. Theo dõi train thời gian thực

Mỗi lần chạy (một Aspect hoặc nhiều Aspect) ghi `artifacts/training/<run_id>/train_log.jsonl`, một dòng JSON mỗi 50 bước (`event: step`) và mỗi epoch (`event: epoch`), flush ngay sau mỗi dòng. Trường:

| event | trường |
|---|---|
| `start` | `config`, `val_subset` (size, seed) |
| `fold` | `val_fold`, `train_folds`, `n_train`, `n_val`, `vocab` (K, độ phủ IA, fold selector) |
| `step` | `step`, `epoch`, `train_loss` (trung bình từ dòng trước), `samples_per_s`, `vram_mib`, `eta_s` |
| `epoch` | `train_loss`, `val_loss` (cả fold validation), `fmax_macro`, `fmax_micro` (tập con cố định), `vram_mib`, `eta_s`, `elapsed_s` |
| `fold_end` | `full_fmax` (điểm đầy đủ trên cả fold, chỉ tính ở cuối) |
| `end` | điểm tổng hợp, `runtime_seconds` |

Weighted F-max mỗi epoch tính trên **tập con cố định 2.000 protein của fold validation, chọn bằng `numpy.random.default_rng(0)`** (kích thước và seed ghi trong dòng `start` và trong bản ghi); điểm đầy đủ chỉ tính cuối lần chạy. Mỗi dòng có trường `aspect` nên F-max được vẽ riêng theo MF/BP/CC. NaN được ghi thành `null` (JSON hợp lệ cho trình duyệt).

Cuối mỗi lần chạy, `runner.finish` thêm một dòng vào `artifacts/experiments/runs.jsonl` (cùng file với baseline, `kind: "embedding-mlp"`): `config` (method, K, folds, MLP, seed), `results` (macro và micro, theo Aspect, std giữa fold, từng fold), `vocab`, `curves` (đường cong theo epoch từng fold), `runtime_seconds`, `val_subset`, `log_path`, `git_commit`, `timestamp`.

### Khởi động dashboard (một lệnh)

Trang HTML tự chứa (JS vẽ canvas, không thư viện ngoài, tự làm mới mỗi 2 giây) do server chuẩn thư viện của Python phục vụ; chọn run trong danh sách. Từ thư mục gốc repo (checkout chính hoặc worktree):

```
docker run --rm --name cafa6-dash --memory 256m -p 127.0.0.1:8765:8765 -w /workspace \
  -e PYTHONPATH=/workspace/src -v $PWD/src:/workspace/src:ro -v $PWD/artifacts:/workspace/artifacts:ro \
  cafa6:latest python -m cafa6.training.dashboard --root /workspace/artifacts/training --host 0.0.0.0 --port 8765
```

Mở `http://127.0.0.1:8765/`. `-p 127.0.0.1:8765:8765` chỉ công bố cổng trên loopback của máy (không ra mạng); `--host 0.0.0.0` là bên trong container. Trong worktree, thay `$PWD/artifacts` bằng `<checkout chính>/artifacts`. Server chỉ đọc log (mount `:ro`) nên chạy song song với train. Đã kiểm chứng: `/api/runs` và `/api/log` trả đúng dữ liệu của run đang chạy; mã JS qua `node --check` và chạy trên DOM giả. (Chưa mở bằng trình duyệt thật trong phiên làm việc tự động này.)

## 6. Chạy lại

Trích embedding (resumable nhờ cache), cần `--memory 5g`:

```
docker run -d --name cafa6-extract --gpus all --memory 5g --shm-size=2g -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts -v cafa6-cache:/cache \
  cafa6:latest python -m cafa6.training.extract --fasta Data/Train/train_sequences.fasta --out /workspace/artifacts/embeddings/train_esm2
```

Thí nghiệm (một run = một cặp phương pháp, Aspect, K; `--k MF=.. BP=.. CC=..` cho một run đủ ba Aspect):

```
docker run --rm --gpus all --memory 5g --cpus 4 -e OMP_NUM_THREADS=4 -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.training --commit <hash> --methods frequency ia_coverage validation_fmax \
  --aspects BP --ks 500 1000 1500 3000 5000 8000 --folds 0 --label sweep
python -m cafa6.training --commit <hash> --methods frequency --k MF=5000 BP=8000 CC=3000 --folds 0 1 2 3 4 --label final
```

Tài nguyên (đo bằng `docker stats` và `nvidia-smi` mỗi 20 s): RAM container đỉnh **2,70 GiB** (giới hạn 5 GiB; gồm dữ liệu GO, Label set, embedding và K = 8.000 của BP); VRAM tổng đỉnh 3,55 GiB, trong đó khoảng 2,3 GiB là tiến trình khác, tức phần của lần chạy khoảng 1,2 GiB. Thời gian: một MLP 45-190 s (MF khoảng 50 s, CC khoảng 55 s, BP khoảng 100-190 s, tăng theo K), phần lớn là chấm điểm; 5 fold x 3 Aspect mất 19-24 phút. Dùng tối đa 4 luồng CPU.

Cùng seed và cấu hình cho cùng điểm và cùng đường cong train (test `test_same_seed_same_result`, CPU). Trên GPU, một số phép tính CUDA có thể lệch nhỏ ở chữ số cuối; chưa kiểm chứng bit-bit trên GPU.

## 7. Kiểm thử (`tests/training/`)

17 test, chạy bằng `make test ARGS="tests/training -q"`: chọn vocabulary (ba phương pháp, tie-break, K lớn hơn số term), vòng fold không bao giờ train trên fold validation (kể cả mô hình tham chiếu của validation_fmax không thấy fold chấm), tập con validation cố định theo (size, seed), dòng log đầy đủ trường và được flush ngay, dashboard phục vụ đúng run/log và chặn path traversal, trang không có tài nguyên ngoài, cùng seed cho cùng kết quả.
