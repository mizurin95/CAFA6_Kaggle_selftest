# Ticket 07: Baseline end-to-end trên Cluster split

Chạy predictor prior (tần suất term) qua toàn pipeline trên Cluster split của Train set: 5 fold, mỗi fold huấn luyện prior trên 4 fold còn lại, dự đoán fold validation, Prediction propagation + giới hạn 1.500 term, chấm bằng `cafa6.metric.evaluate`, rồi tổng hợp.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Đây là **validation score nội bộ kiểu NK**, KHÔNG phải official score của CAFA 6, và không được so với leaderboard.
- Train set chỉ có một mốc thời gian của Annotation, nên không có "known annotations". Mọi protein validation đều rơi vào nhóm **NK** (known rỗng). Không có điểm LK hay PK; muốn có cần Annotation ở hai thời điểm (ticket 11).
- "nk_mean" là trung bình ba Aspect của Weighted F-max trong nhóm NK. Đây là số tổng hợp duy nhất được báo trên Cluster split (chỉ có NK; Final score cần cả ba Knowledge group nên không báo).
- Cluster split không loại hết leakage (ADR 0001), nhưng với prior (không nhìn sequence) leakage không ảnh hưởng điểm; số này chủ yếu là mốc tham chiếu cho các predictor sau.

## 1. Predictor prior làm gì

1. Với mỗi fold k, lấy Label set (đã Label propagation theo `is_a`, `part_of`) của các protein ở 4 fold khác.
2. Đếm số Label set chứa từng GO term; Confidence của term = count / count lớn nhất (term gốc có Confidence 1).
3. Xếp term theo Confidence giảm dần (hòa thì xáo trộn theo `seed`), giữ `prior_top_terms` term đầu (baseline: 1.000).
4. Mọi protein validation nhận cùng danh sách term và cùng Confidence (prior không nhìn sequence).
5. Prediction propagation (parent lấy max Confidence của con; với prior vốn đã thỏa vì Label set đóng theo ancestor) rồi giới hạn `max_terms` (mặc định 1.500) theo `ancestor_policy`.
6. Làm tròn Confidence 3 chữ số như file submission, bỏ dòng bằng 0.
7. `evaluate` với known rỗng: threshold 0,01..1,00, IA từ `IA.tsv`; chạy cả `macro` và `micro`. Tổng hợp qua fold bằng trung bình, kèm std (n-1) giữa các fold.

## 2. Kết quả baseline (prior_top_terms = 1.000, max_terms = 1.500, keep_ancestors, seed 0)

82.404 protein có Annotation, 16.480-16.481 protein mỗi fold. Cap không bị chạm (0 term bị loại). Runtime 588 s.

**macro** (Jiang 2016; precision và recall trung bình theo protein)

| fold | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| 0 | 0.3638 | 0.2213 | 0.3592 | 0.3148 |
| 1 | 0.3662 | 0.2233 | 0.3596 | 0.3163 |
| 2 | 0.3598 | 0.2213 | 0.3521 | 0.3111 |
| 3 | 0.3593 | 0.2242 | 0.3565 | 0.3133 |
| 4 | 0.3669 | 0.2233 | 0.3608 | 0.3170 |
| **mean** | **0.3632** | **0.2226** | **0.3576** | **0.3145** |
| std | 0.0035 | 0.0013 | 0.0035 | |

**micro** (cafaeval `f_micro_w`; gộp tổng trọng số IA trên cả nhóm)

| fold | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| 0 | 0.1642 | 0.1905 | 0.2828 | 0.2125 |
| 1 | 0.1632 | 0.1923 | 0.2842 | 0.2132 |
| 2 | 0.1573 | 0.1909 | 0.2798 | 0.2093 |
| 3 | 0.1631 | 0.1923 | 0.2838 | 0.2131 |
| 4 | 0.1629 | 0.1930 | 0.2848 | 0.2136 |
| **mean** | **0.1621** | **0.1918** | **0.2831** | **0.2123** |
| std | 0.0028 | 0.0010 | 0.0020 | |

Độ nhiễu giữa fold nhỏ (std 0,001-0,0035), nên chênh lệch lớn hơn khoảng 0,01 giữa các cấu hình mới đáng kể. Seed chỉ đổi thứ tự khi hòa, nên ảnh hưởng không đáng kể ở đây.

## 3. Vì sao macro và micro chênh nhiều (nhất là MF)

Hai cách chấm cùng một dự đoán nhưng trả lời hai câu hỏi khác nhau:

- macro cho mọi protein trọng số bằng nhau (trung bình precision, recall theo protein);
- micro gộp tổng IA nên bị chi phối bởi protein có nhiều trọng số IA, tức protein có nhiều term cụ thể.

Prior chỉ dự đoán các term phổ biến (IA thấp). Nhiều protein MF chỉ có vài term chung chung mà prior bắt trúng, nên macro cao (0,363); nhưng khối lượng IA của MF nằm ở term cụ thể mà prior không đoán, nên micro thấp (0,162). Ở CC chênh lệch nhỏ hơn (0,358 vs 0,283) vì term CC phổ biến chiếm phần lớn trọng số. Đây là lời giải thích suy ra từ định nghĩa hai cách tính; chưa có thí nghiệm tách riêng để kiểm chứng.

Cách so sánh: chỉ so macro với macro, micro với micro, cùng tập fold. Macro là số chính theo định nghĩa Jiang 2016 (mặc định của `evaluate`); micro dùng khi đối chiếu với cafaeval (`f_micro_w`, ticket 03). Không so macro của ta với micro của nơi khác.

## 4. So sánh ancestor policy: `keep_ancestors` vs `drop_branch`

Log ghi đủ cho từng chính sách: Weighted F-max (macro và micro) và số term bị loại do cap.

### 4.1 Cấu hình đề bài: prior_top_terms = 3.500, cap 1.500 (cap chạm thật)

| run | số term bị cap loại (5 fold) | runtime |
|---|---|---|
| top1000, keep_ancestors | 0 | 588 s |
| top3500, keep_ancestors | 164.808.000 (khoảng 2.000 term mỗi protein) | 1.485 s |
| top3500, drop_branch | 164.808.000 | 1.570 s |

Điểm của cả ba run **giống hệt từng chữ số ở mọi fold** (bảng 2). Cap chạm (164,8 triệu term bị cắt) nhưng điểm không đổi.

### 4.2 Kiểm chứng: vì sao điểm không đổi

Confidence của prior theo hạng (trung bình 5 fold, count / count lớn nhất, count lớn nhất khoảng 48.000):

| hạng | Confidence |
|---|---|
| 20 | 0,326 |
| 50 | 0,165 |
| 100 | 0,089 |
| 300 | 0,030 |
| 1.000 | 0,0077 |
| 1.500 | 0,0048 |
| 3.500 | 0,0015 |

Chỉ khoảng 815-827 term mỗi fold có Confidence >= 0,01 (ngưỡng nhỏ nhất của lưới threshold). Mọi term hạng 1.500 trở đi có Confidence ~0,005 hoặc thấp hơn, tức dưới 0,01, nên **không bao giờ được tính ở bất kỳ threshold nào** (term chỉ được tính khi Confidence >= tau). Vì vậy cắt chúng không đổi điểm. (Làm tròn 3 chữ số không giải thích hiện tượng này: 0,0048 làm tròn thành 0,005, vẫn dương; chỉ lưới threshold quyết định.) Kết luận: **với prior này và cap 1.500, phép so sánh hai policy không có sức phân biệt.** Điểm 3.500 và 1.000 giống nhau vì cùng lý do.

### 4.3 Thiết kế lại để cap thực sự ảnh hưởng điểm

Ngưỡng tối ưu của prior khoảng tau 0,14 (khoảng 40 term đầu; đo trên 4.000 protein của fold 0), nên cap chỉ ảnh hưởng điểm khi `max_terms` xuống dưới khoảng 50. Chạy đủ 5 fold, prior_top_terms = 1.000:

| max_terms | policy | số term bị loại | macro MF / BP / CC (nk_mean) | micro MF / BP / CC (nk_mean) |
|---|---|---|---|---|
| 300 | keep_ancestors | 57.699.281 | 0.3632 / 0.2226 / 0.3576 (0.3145) | 0.1621 / 0.1918 / 0.2831 (0.2123) |
| 300 | drop_branch | 57.699.281 | giống hệt | giống hệt |
| 40 | keep_ancestors | 79.124.321 | 0.3632 / 0.2011 / 0.3576 (0.3073) | 0.1233 / 0.1558 / 0.2743 (0.1845) |
| 40 | drop_branch | 79.124.321 | giống hệt | giống hệt |
| 15 | keep_ancestors | 81.184.421 | 0.3632 / 0.0628 / 0.2571 (0.2277) | 0.0622 / 0.0401 / 0.1291 (0.0771) |
| 15 | drop_branch | 81.184.421 | giống hệt | giống hệt |

Với max_terms 40 và 15, cap làm điểm giảm mạnh (BP macro 0,2226 -> 0,2011 -> 0,0628), tức cap thực sự ảnh hưởng; nhưng chênh lệch giữa hai policy vẫn **bằng 0 ở mọi fold** (tính trên từng fold; số term bị loại cũng bằng nhau).

Nguyên nhân cấu trúc: sau Prediction propagation, ancestor luôn có Confidence >= descendant, nên top-N theo Confidence đã đóng theo ancestor, trừ khi hòa tại ranh giới cắt. `keep_ancestors` phá hòa theo số ancestor (cha trước con), `drop_branch` theo GO id; với prior, hòa tại ranh giới không làm đổi tập term được chấm. Hai policy chỉ khác nhau ở các predictor có nhiều term cùng Confidence quanh ranh giới cắt (ví dụ đầu ra MLP/ensemble đã làm tròn); chưa có predictor như vậy.

### 4.4 Khuyến nghị

**Giữ mặc định `keep_ancestors`.** Số liệu không cho thấy `drop_branch` tốt hơn (chênh lệch đúng bằng 0 trong mọi cấu hình, nên không có gì vượt nhiễu), và `keep_ancestors` có bảo đảm lý thuyết (không có term mồ côi, luôn đủ `max_terms` khi có đủ term). Không cần đổi `src/cafa6/postprocess/`. Nên chạy lại phép so sánh khi có predictor MLP hoặc Homology transfer; nhớ rằng với prior phép so sánh này không phân biệt được hai policy.

## 5. Experiment log

Mỗi lần chạy thêm đúng một dòng JSON vào `artifacts/experiments/runs.jsonl` (ngoài git, chỉ append): `git_commit`, `config` (seed, max_terms, ancestor_policy, prior_top_terms, round_decimals, shard_proteins), `seed`, `fold_scheme`, `metric_averaging`, `results` (macro và micro: Weighted F-max theo Aspect, std giữa fold, `nk_mean`, kết quả từng fold), `runtime_seconds`, `terms_dropped_by_cap` (tổng và theo fold), `validation_kind`, `label`, `timestamp`. Các run của ticket này dùng git commit `f83715a` (runner); ghi chú: tên `label` là `baseline-top1000-keep`, `policy-top3500-keep/drop`, `cap300|cap40|cap15-keep/drop`.

Số term bị cap loại = số dòng sau Prediction propagation (không cap) trừ số dòng sau cap.

## 6. Chạy lại

Trong container (cần `PYTHONPATH=/workspace/src`, mount `Data` và `artifacts`; không có `.git` trong container nên truyền `--git-commit`):

```
docker run --rm --memory 10g -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.experiments --git-commit $(git rev-parse HEAD) \
  --seed 0 --ancestor-policy keep_ancestors --prior-top-terms 1000 --max-terms 1500 --label baseline-top1000-keep
```

Cùng seed và cấu hình cho cùng điểm (test `test_same_seed_same_result`). RAM đỉnh khoảng 2 GB; runtime 5-10 phút với top1000, khoảng 25 phút với top3500 (máy 8 core).
