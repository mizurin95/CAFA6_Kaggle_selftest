# Ticket 08: Homology transfer (DIAMOND) trên Cluster split

Mỗi protein validation được tra bằng DIAMOND trong database chỉ gồm protein của các fold khác; mỗi hit bỏ phiếu cho các term trong Label set của protein bị hit (đã Label propagation); Confidence của term là hàm của mức tương đồng; kết quả đi qua Prediction propagation + giới hạn 1.500 term rồi chấm bằng `cafa6.metric.evaluate`.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Đây là **validation score nội bộ kiểu NK** trên Cluster split (known rỗng), KHÔNG phải official score CAFA 6, không so với leaderboard. "nk_mean" là trung bình ba Aspect trong NK, là số tổng hợp duy nhất được báo trên Cluster split.
- Cluster split dùng ngưỡng identity 0,5 (MMseqs2, coverage 0,8), nên hit giữa các fold về nguyên tắc chỉ ở mức khoảng 50% identity trở xuống. Điều này giống tình huống protein lạ trong Test superset, nhưng không đảm bảo: DIAMOND báo identity cục bộ (đoạn align), nên vẫn có hit >= 50% trên đoạn ngắn (mục 3). Cluster split không loại hết leakage (ADR 0001); chưa có số nào ở đây đo mức leakage còn lại.
- Điểm Test superset thật sẽ khác: nhiều protein Test có thể giống Train hơn (hoặc trùng hẳn), điều mà fold validation này cố ý loại bỏ.

## 1. Phương pháp

- Code: `src/cafa6/homology/` (`DiamondSearcher`, `aggregate_hits`, `HomologyPredictor`, runner `python -m cafa6.homology`). `HomologyPredictor.predict(proteins) -> DataFrame[protein, term, confidence]` đúng interface predictor của `cafa6.submission`, nên ensemble (ticket 13) dùng trực tiếp.
- Database của fold k = 65.923-65.924 protein của 4 fold còn lại; query = 16.480-16.481 protein fold k. Test tự động `test_validation_database_excludes_query_fold` kiểm tra database đúng bằng tập fold khác, không hit nào trỏ về protein cùng fold (kể cả bản sao y hệt cùng fold), và vẫn tìm được hit liên fold thật. Runner còn `assert` điều này ở mỗi fold thật.
- DIAMOND 2.1.10: `--sensitive`, e-value 1e-3, tối đa 50 hit mỗi query, 4 thread, `-b 1 -c 4`. Protein không có hit thì không có dòng dự đoán (recall tính trên mọi protein nên bị phạt; precision chỉ tính trên protein có dự đoán).
- Hàm Confidence (id = pident / 100 của hit, H_t = hit mang term t):

| tên | Confidence(t) |
|---|---|
| `max_identity` | max id trên H_t |
| `identity_vote` | best_id x sum(id, H_t) / sum(id, mọi hit) |
| `bitscore_vote` | best_id x sum(bitscore, H_t) / sum(bitscore, mọi hit) |
| `identity4_vote` | best_id x sum(id^4, H_t) / sum(id^4, mọi hit) |

  Các biến thể vote nhân với best_id (identity hit tốt nhất của query) để một hit yếu duy nhất không cho Confidence 1; mọi hàm đều tăng theo chất lượng hit (test `test_better_hit_gives_higher_confidence`).

## 2. Chọn hàm trên fold 0 (macro | micro Weighted F-max)

| hàm | MF | BP | CC | nk_mean macro | nk_mean micro |
|---|---|---|---|---|---|
| max_identity | 0.403 \| 0.254 | 0.261 \| 0.129 | 0.365 \| 0.209 | 0.343 | 0.197 |
| identity_vote | 0.567 \| 0.466 | 0.360 \| 0.282 | 0.475 \| 0.381 | 0.467 | 0.376 |
| **bitscore_vote** | **0.572 \| 0.474** | **0.366 \| 0.287** | **0.479 \| 0.387** | **0.472** | **0.383** |
| identity4_vote | 0.564 \| 0.463 | 0.359 \| 0.281 | 0.474 \| 0.381 | 0.466 | 0.375 |

(log: label `homology-fold0-sweep`, bốn dòng.) **Chọn `bitscore_vote`**: tốt nhất ở cả 3 Aspect và cả 2 cách tính. Chênh với `identity_vote` nhỏ (0,005-0,008 macro, cùng bậc nhiễu giữa fold 0,003-0,006) nên hai hàm này gần như ngang nhau; `max_identity` kém hẳn (0,12-0,16): nó cho mọi term của mọi hit cùng một Confidence theo identity, không phân biệt term được nhiều hit ủng hộ với term chỉ một hit mang, còn vote phản ánh sự đồng thuận. Ghi chú: chọn hàm và báo điểm đều dùng fold 0 (nhưng chỉ 4 lựa chọn, chênh lớn nhất là hiệu ứng thật), và điểm 5 fold dưới đây xác nhận không phải nhiễu của riêng fold 0.

## 3. Kết quả 5 fold, `bitscore_vote` so với baseline ticket 07

Weighted F-max trung bình 5 fold (std giữa fold, n-1). Baseline = prior tần suất (ticket 07, top 1000).

**macro**

| Aspect | prior (07) | homology | std homology |
|---|---|---|---|
| MF | 0.3632 | **0.5690** | 0.0061 |
| BP | 0.2226 | **0.3676** | 0.0032 |
| CC | 0.3576 | **0.4835** | 0.0044 |
| nk_mean | 0.3145 | **0.4733** | |

**micro**

| Aspect | prior (07) | homology | std homology |
|---|---|---|---|
| MF | 0.1621 | **0.4735** | 0.0042 |
| BP | 0.1918 | **0.2882** | 0.0032 |
| CC | 0.2831 | **0.3916** | 0.0027 |
| nk_mean | 0.2123 | **0.3845** | |

Từng fold (macro nk_mean): 0.4724, 0.4749, 0.4712, 0.4793, 0.4689. Mọi fold, mọi Aspect đều vượt baseline xa hơn nhiều lần std. (log: label `homology-5fold-bitscore_vote`, git `d139a02-wt`, tức worktree trên `d139a02` chưa commit lúc chạy; 219.140 term bị cap loại trên 5 fold, ít so với hàng chục triệu dòng.)

### Bao phủ

Tỉ lệ protein validation có ít nhất một hit (e-value <= 1e-3): 0.8375, 0.8305, 0.8372, 0.8436, 0.8377 (trung bình **0.8373**; 13.407 / 82.404 protein không có hit). Protein không hit nhận 0 điểm recall ở mọi Aspect của nó; đây là phần lớn lý do điểm chưa cao hơn, và nơi ensemble với MLP/prior (ticket 13) có thể bù.

### F-max theo identity của hit tốt nhất (gộp 5 fold, macro | micro)

Mỗi bin được chấm riêng (ngưỡng tối ưu riêng cho từng bin, nên so giữa các bin chỉ mang tính tham khảo).

| bin best-hit identity | số protein | MF | BP | CC |
|---|---|---|---|---|
| không hit | 13.407 | 0 \| 0 | 0 \| 0 | 0 \| 0 |
| < 30% | 5.574 | 0.509 \| 0.397 | 0.348 \| 0.265 | 0.486 \| 0.407 |
| 30-40% | 19.181 | 0.604 \| 0.491 | 0.390 \| 0.303 | 0.511 \| 0.420 |
| 40-50% | 25.760 | 0.639 \| 0.529 | 0.415 \| 0.324 | 0.535 \| 0.434 |
| >= 50% | 18.482 | 0.644 \| 0.508 | 0.404 \| 0.308 | 0.574 \| 0.440 |

Điều bảng cho thấy: điểm tăng khi identity tăng từ < 30% lên 40-50% (MF macro 0,51 -> 0,64), rồi gần như phẳng ở >= 50%. Điều bảng KHÔNG cho thấy: quan hệ nhân quả; bin >= 50% chiếm 22% protein dù Cluster split đặt ngưỡng 0,5, vì pident của DIAMOND là identity cục bộ trên đoạn align (coverage 0,8 của MMseqs2 áp lên cả hai chuỗi, DIAMOND thì không bắt buộc), nên nhóm này gồm cả các hit đoạn/domain. Không tách được ảnh hưởng của độ dài align, loài hay họ protein trong thí nghiệm này. Với protein Test thật giống Train hơn, kỳ vọng điểm cao hơn bảng trên, nhưng chưa có thí nghiệm kiểm chứng.

## 4. Thời gian và bộ nhớ DIAMOND, ước lượng cho ticket 14

Đo trong container `--memory 3g --cpus 4`, `--threads 4`, fold 0 (database 65.923 protein, 34,9 triệu residue; 16.481 query, 8,46 triệu residue):

| bước | thời gian |
|---|---|
| `makedb` | 0,6 s |
| `blastp --sensitive` | 34-37 s (301.651 dòng hit) |

RAM đỉnh của tiến trình DIAMOND (VmHWM) **khoảng 356 MB**. Lưu ý: hai dòng log `homology-fold0-sweep` và `homology-5fold-bitscore_vote` ghi `peak_rss_mb` = 611 và 1.552 MB là SỐ SAI (đo bằng `ru_maxrss` của tiến trình con, kế thừa đỉnh RAM của tiến trình Python cha sau khi fork); code đã sửa sang đọc `VmHWM` của chính DIAMOND, số 356 MB lấy từ lần đo lại sau khi sửa (không có dòng log riêng cho lần đo này). RAM của tiến trình Python (nạp dữ liệu + chấm điểm) tách riêng: container chạy cả pipeline dưới giới hạn 3 GB.

Ước lượng cho 224.309 protein Test superset tra với 82.404 protein Train (ticket 14; CHƯA chạy): số query gấp 13,6 lần, database gấp 1,25 lần fold 0, thời gian gần tuyến tính theo cả hai:

- thời gian: khoảng 35 s x 13,6 x 1,25 = khoảng 600 s, tức **khoảng 10 phút** với 4 thread (khoảng 8-15 phút tùy độ dài chuỗi Test; Test chứa protein trùng Train nên có thể hit nhiều và chậm hơn);
- RAM DIAMOND: vẫn dưới khoảng 1 GB (bộ nhớ DIAMOND theo database và block size, không theo số query), cộng bảng hit khoảng 4 triệu dòng (một vài trăm MB nếu nạp pandas, nên chia lô query khoảng 20.000 protein để gom và dự đoán).

Đây là ngoại suy từ fold 0, chưa kiểm chứng trên Test.

## 5. Experiment log

Các record `kind: homology-diamond` trong `artifacts/experiments/runs.jsonl` với `validation_kind` bắt đầu bằng `homology-transfer: internal NK-style validation on Cluster split`. Trường: `config` (gồm `aggregation`, tham số DIAMOND, `max_terms`), `results` (macro, micro: F-max theo Aspect, std, từng fold), `coverage`, `diamond` (thời gian từng fold; `peak_rss_mb` xem cảnh báo mục 4), `identity_bins`, `terms_dropped_by_cap`, `label`. Hit thô từng fold lưu ở `artifacts/homology/hits_fold{k}.tsv.gz` (ngoài git).

## 6. Chạy lại

```
docker run --rm --memory 3g --cpus 4 -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.homology --git-commit <sha> --workdir /tmp/diamond \
  --hits-dir artifacts/homology --fold-ids 0 --aggregations bitscore_vote --label ...
```

Bỏ `--fold-ids` để chạy 5 fold. Mỗi aggregation thêm khoảng 2-3 phút chấm điểm mỗi fold (hầu hết thời gian là metric, không phải DIAMOND).
