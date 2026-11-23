# Ticket 11: Validation gần đúng cho nhóm PK (và LK) bằng holdout Annotation

Mô phỏng "protein đã có Annotation nhận thêm Annotation mới" bằng cách giấu một phần Annotation của protein trong Train set, rồi chấm predictor prior của ticket 07 bằng `cafa6.metric.evaluate` với phần còn lại làm known annotations. Code: `src/cafa6/pkvalidation/`.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Đây là **mô phỏng gần đúng**, KHÔNG phải official PK score. Train set chỉ có một mốc thời gian của Annotation, nên ta không quan sát được Annotation xuất hiện sau deadline. Trường `validation_kind` trong experiment log ghi rõ điều này.
- Annotation bị giấu là Annotation **đã tồn tại** (đã được curator/thực nghiệm xác nhận từ trước), không phải thứ mới sinh ra. Phân phối của chúng khác Annotation mới thật: Annotation mới thật có thể thiên về term cụ thể do công nghệ mới, thiên về một loại bằng chứng, hoặc khác theo loài. Ta không biết sai lệch này lớn đến đâu.
- Con số dùng được để **so sánh các predictor với nhau** trên cùng một thiết kế holdout (predictor nào đoán term mới tốt hơn khi đã biết một phần), không dùng để dự báo điểm leaderboard hay Final score.
- "mean" bên dưới là trung bình ba Aspect trong một group; **không** tính Final score vì ba group có định nghĩa mô phỏng khác nhau.

## 1. Thiết kế holdout

Dùng đúng Cluster split của ticket 04 (`artifacts/split/folds.tsv`). Với mỗi fold k (5 fold): predictor huấn luyện chỉ trên Label set của 4 fold còn lại; holdout chỉ lấy protein của fold k.

**PK-like.** Protein của fold k có Annotation ở cả ba Aspect (36.775 protein trong cả Train set, khoảng 7.375 mỗi fold). Trong mỗi Aspect:

1. Lấy các Annotation "lá" của protein: Annotation không phải ancestor của Annotation khác (cùng protein, cùng Aspect).
2. Giấu `round(fraction x số lá)` lá, tối thiểu 1, và luôn để lại ít nhất 1 Annotation known trong Aspect đó (để protein vẫn là PK).
3. Phần còn lại là known annotations đưa vào `evaluate(known=...)`; truth = known + phần giấu. Metric tự loại known (đã Propagation) khỏi cả truth lẫn dự đoán, nên chỉ term mới được tính.
4. Aspect chỉ có 1 Annotation không tách được: không có term mới, protein không được chấm ở Aspect đó (vẫn là PK nhờ known).

Chỉ giấu lá là chủ ý: nếu giấu một term còn có descendant known thì Label propagation làm term đó vẫn "đã biết", và holdout không tạo ra thông tin mới. Test `test_pk_hidden_terms_are_leaves_and_never_implied_by_known` kiểm điều này.

Hai cách chọn lá để giấu (cả hai chạy):

| mode | cách chọn | lý do |
|---|---|---|
| `random` (chính) | ngẫu nhiên (seed theo fold), fraction 0,3 | không giả định gì về Annotation mới; mốc trung tính |
| `specific` | các lá có IA cao nhất, fraction 0,3 | Annotation mới của protein đã nghiên cứu thường cụ thể hơn, và metric thưởng IA cao; cận "khó" |

Độ nhạy theo fraction: `random` với 0,5.

Thống kê fold 0 (7.375 protein PK-like; term bị giấu theo Aspect MF / BP / CC): `random` 0,3: 5.340 / 10.289 / 6.087, IA trung bình term bị giấu 1,49 so với known 1,36. `specific` 0,3: cùng số lượng nhưng IA trung bình bị giấu 3,04 so với known 0,79. `random` 0,5: 7.306 / 16.062 / 8.566.

**LK-like.** Cho Aspect A: mọi protein có Annotation ở A và ít nhất một Aspect khác bị giấu **toàn bộ** Annotation A; các Aspect khác là known. Khi đó protein thuộc LK của A theo định nghĩa. Chạy riêng cho từng A (fold 0: MF 10.418, BP 10.608, CC 10.121 protein). Truth chỉ gồm Annotation A đã giấu.

**NK.** Known rỗng, mọi protein của fold k (giống hệt ticket 07). Số NK tái hiện đúng ticket 07 (MF 0,3632, BP 0,2226, CC 0,3576), nên pipeline này nhất quán với baseline.

## 2. Kiểm soát leakage

Annotation bị giấu không được xuất hiện trong bất cứ thứ gì dùng để dự đoán:

- **Prior counts và Label set huấn luyện**: predictor chỉ nhận Label set của 4 fold khác. Protein trong holdout thuộc fold k nên không bao giờ nằm trong tập đó; do đó Label set (chứa term bị giấu cùng ancestor) không đóng góp vào số đếm.
- **Chạy kiểm tra trước khi dự đoán**: `assert_no_leak(train_label_sets, holdout)` ném `LeakageError` nếu protein holdout nằm trong Label set huấn luyện hoặc một cặp (protein, term) vừa known vừa hidden.
- **Predictor đặc thù protein** (ticket 13) chỉ được lấy đầu vào protein-level từ `Holdout.known`, không từ `annotations` gốc. Prior baseline không nhìn protein nên không dùng `known`.
- Cluster split vẫn giữ nguyên nhược điểm của ADR 0001: không loại hết leakage sequence. Với prior điều này không ảnh hưởng điểm.

Tests (`tests/pkvalidation/`, 13 test): holdout chia đúng Annotation (known + hidden = gốc, không giao nhau); mọi Aspect vẫn có known; term giấu không bị known ngụ ý; deterministic theo seed; LK giấu cả Aspect; metric xếp protein vào PK/LK đúng; dự đoán đúng term bị giấu cho F-max = 1 còn chép lại known cho 0; `assert_no_leak` bắt được protein holdout nằm trong train và cặp known/hidden trùng; `run_pk_validation` với predictor "gián điệp" ghi lại những gì nó thấy: không có protein holdout nào; một holdout cố tình rút protein từ mọi fold bị chặn bằng `LeakageError`.

## 3. Kết quả (predictor prior ticket 07, prior_top_terms 1000, max_terms 1500, seed 0)

Mean và std qua 5 fold; "n" = tổng số protein được chấm qua 5 fold. Commit runner `66a7b29`. Runtime 1.440-1.906 s mỗi run (2 CPU), RAM đỉnh 2,8 GB (có NK) / 2,0 GB (không NK), `--memory 3g`.

### 3.1 macro (Jiang 2016)

| group | MF | BP | CC | mean | n (MF / BP / CC) |
|---|---|---|---|---|---|
| NK | 0,3632 | 0,2226 | 0,3576 | 0,3145 | 58.001 / 59.958 / 60.292 |
| LK-like | 0,3190 | 0,2264 | 0,3609 | 0,3021 | 51.731 / 52.830 / 50.358 |
| PK-like `random` 0,3 | 0,2573 | 0,0996 | 0,2042 | 0,1870 | 23.607 / 27.435 / 25.630 |
| PK-like `specific` 0,3 | 0,1426 | 0,0939 | 0,1935 | 0,1433 | 23.622 / 27.443 / 25.634 |
| PK-like `random` 0,5 | 0,2178 | 0,1317 | 0,2348 | 0,1948 | 23.619 / 27.442 / 25.634 |

### 3.2 micro (cafaeval `f_micro_w`)

| group | MF | BP | CC | mean |
|---|---|---|---|---|
| NK | 0,1621 | 0,1918 | 0,2831 | 0,2123 |
| LK-like | 0,1636 | 0,1955 | 0,2886 | 0,2159 |
| PK-like `random` 0,3 | 0,0840 | 0,0888 | 0,1622 | 0,1117 |
| PK-like `specific` 0,3 | 0,0758 | 0,0870 | 0,1496 | 0,1041 |
| PK-like `random` 0,5 | 0,1015 | 0,1153 | 0,1903 | 0,1357 |

Std giữa fold nhỏ: LK và NK 0,001-0,004; PK-like 0,001-0,010 (lớn nhất ở MF macro, 0,0074-0,0096). Chênh lệch PK `random` 0,3 so với NK/LK (0,06-0,15) lớn hơn nhiễu rất nhiều.

## 4. Giải thích và những gì mô phỏng nói được / không nói được

Phần "vì sao" dưới đây là suy ra từ định nghĩa metric và cấu trúc dữ liệu, chưa có thí nghiệm tách riêng kiểm chứng.

- **LK-like gần như bằng NK** (chênh dưới 0,05, MF macro 0,319 vs 0,363). Hợp lý: prior không dùng known và truth LK là toàn bộ một Aspect, cùng kiểu với NK; khác nhau chỉ do tập protein (protein có nhiều Aspect). Số này xác nhận pipeline, không cho thông tin mới về prior. Với predictor thật, LK sẽ khác NK khi predictor dùng được known của Aspect khác (ticket 13).
- **PK-like thấp hơn rõ rệt** vì metric loại known (và ancestor của chúng) khỏi truth lẫn dự đoán. Prior chỉ đoán term phổ biến (IA thấp), đúng loại term thường đã nằm trong known; sau khi loại, phần còn lại trong truth là term cụ thể mà prior không đoán nổi. Prior không biết gì về protein nên không có cách thắng lại, và đây là sàn tham chiếu cho predictor có dùng known.
- **`specific` thấp hơn `random`** ở MF (0,143 vs 0,257 macro), BP và CC chênh ít hơn: giấu term IA cao làm truth khó hơn đúng theo kỳ vọng. Kích thước chênh lệch phụ thuộc mạnh vào cách chọn holdout, tức **con số PK-like phụ thuộc thiết kế mô phỏng**; không có cách biết thiết kế nào gần Annotation mới thật nhất. Vì vậy báo cả hai.
- **`random` 0,5 vs 0,3**: BP, CC tăng, MF giảm (macro). Cả hai chiều đều xảy ra, nên fraction không phải là một núm xoay đơn điệu và chọn fraction là quyết định tùy ý.
- **Không nói được**: PK score thật; điểm tuyệt đối trên leaderboard; liệu Annotation mới thật dễ hay khó hơn Annotation bị giấu; hiệu ứng thời gian (curation, bằng chứng mới). Protein PK-like ở đây là protein có Annotation ở cả 3 Aspect trong Train set (36.775 trên 82.404) nên thiên về protein được nghiên cứu nhiều; protein PK thật của CAFA 6 cũng có tính chất này nhưng không có bằng chứng chúng cùng phân phối.
- **Nói được**: (a) một protocol lặp lại được, không leakage (có test), để so sánh predictor cho nhóm PK và LK trước khi có dữ liệu thật; (b) mốc của prior: PK-like macro 0,19 (`random`) / 0,14 (`specific`), micro 0,11 / 0,10; (c) PK-like khó hơn NK với prior, nên predictor chỉ dựa vào prior hoặc homology bỏ qua known sẽ yếu ở PK.

Kết luận: phương pháp khả thi và có thông tin để so sánh tương đối giữa các predictor; **không** thay thế official PK score.

## 5. Experiment log

Ba dòng JSON được append vào `artifacts/experiments/runs.jsonl` (cùng định dạng ticket 07: `git_commit`, `config`, `seed`, `fold_scheme`, `metric_averaging`, `results`, `runtime_seconds`, `validation_kind`, `label`, `timestamp`), `label` = `pk-random-f0.3`, `pk-specific-f0.3`, `pk-random-f0.5`. `validation_kind` = "approximate simulation by holding out Annotations of Train proteins (PK-like / LK-like) plus NK-style on the Cluster split; NOT the official PK score and not the official Final score". `results[avg][group]` có `fmax`, `fmax_std_over_folds`, `n_proteins_total`, `mean_over_aspects`, `results[avg].per_fold` có kết quả từng fold. Dòng `pk-random-f0.3` có thêm NK; hai dòng sau chạy `--no-nk` vì NK không phụ thuộc holdout (cùng số với dòng đầu).

## 6. Chạy lại

```
docker run --rm --memory 3g --cpus 2 -w /workspace -e PYTHONPATH=/workspace/src \
  -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.pkvalidation --git-commit $(git rev-parse HEAD) \
  --mode random --fraction 0.3 --label pk-random-f0.3
```

Thêm `--no-nk` để bỏ NK (nhanh hơn). Cùng seed cho cùng kết quả (test `test_run_is_deterministic`).

## 7. Việc còn lại cho ticket 13

Predictor dùng known annotations (ví dụ cộng đồng term đã biết, hoặc ensemble với Homology transfer) cần nhận `Holdout.known` làm đầu vào và được chấm bằng `run_pk_validation(..., predictor_factory=...)`; hiện factory chỉ nhận Label set huấn luyện nên cần mở rộng giao diện khi ticket 13 có predictor đầu tiên dùng known.
