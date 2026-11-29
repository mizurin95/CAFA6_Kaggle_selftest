# Ticket 19: Thử nghiệm self-hit trên validation PK-like

Số liệu để xác nhận hay lật ADR 0002 (loại self-hit khi chạy Homology transfer trên Test superset). Code: `src/cafa6/pkvalidation/selfhit.py` (chạy `python -m cafa6.pkvalidation.selfhit`), cờ `remove_known` của `evaluate`.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Đây là **validation PK-like gần đúng** (mô phỏng của ticket 11 trên Cluster split), KHÔNG phải official PK score. Annotation bị giấu là Annotation đã tồn tại, không phải Annotation mới sau deadline.
- Chỉ báo điểm PK từng Aspect và `pk_mean` (trung bình ba Aspect trong nhóm PK). **Không báo Final score** (cần cả ba Knowledge group; ở đây chỉ có PK nên nó là NaN).
- Chỉ đo **Homology transfer đứng riêng**, chưa đo ensemble Homology + MLP (xem mục 5).
- Một seed, một thiết kế holdout (`random`, fraction 0,3, seed `0 + k`), 5 fold, không subsample: 36.775 protein PK-like (MF/BP/CC: n khác nhau ở known_removed vì chỉ protein có term mới mới được chấm, 23.607 / 27.435 / 25.630).

## 1. Thiết kế

Với mỗi fold k, truy vấn là protein PK-like của fold k.
- **no_self_hit**: database DIAMOND = protein của 4 fold còn lại (dùng lại `artifacts/homology/hits_fold{k}.tsv.gz` của ticket 08, cùng cấu hình `--sensitive`, e-value 1e-3, 50 hit tốt nhất; giả định này không được kiểm bằng code, chỉ lọc theo protein).
- **self_hit**: đúng các hit trên **cộng** hit của protein với chính nó, lấy từ một lần chạy DIAMOND thật (truy vấn so với database gồm các protein PK-like của fold). Hit với protein cùng fold khác bị bỏ (Cluster split, ADR 0001). Hai cấu hình dùng cùng hit khác nên chênh lệch chỉ là self-hit. Hệ quả: cấu hình self_hit có tới 51 hit (self-hit không chiếm một trong 50 chỗ như khi chạy thật, nơi `-k 50` gồm cả self-hit); thiên lệch nhẹ có lợi cho self_hit, không đổi kết luận.
- **Nguồn nhãn của self-hit chỉ gồm Known annotation**: Label set của hit self được dựng từ `Holdout.known` (`known_label_sets`), nên Annotation bị giấu không thể vào Homology transfer. Test: `test_hidden_annotation_cannot_appear_from_the_homology_source_with_a_self_hit` (hit giả) và `test_self_hit_never_carries_hidden_terms_even_with_real_diamond` (DIAMOND thật; ẩn Annotation rồi kiểm nó không xuất hiện); `homology_predictors` ném `LeakageError` nếu protein holdout nằm trong nhãn của database.
- Hai cách xử lý Known annotation: `known_removed` (loại Known khỏi truth và dự đoán, mặc định của metric) và `known_kept` (`evaluate(remove_known=False)`: Known vẫn nằm trong truth và dự đoán; nhóm PK vẫn xác định bởi known).
- Aggregation: `bitscore_vote` (cấu hình của ensemble ticket 13/14) và `max_identity`. Dự đoán đi qua propagation + cap 1.500 như các ticket trước, Confidence làm tròn 3 chữ số có nghĩa.

## 2. Kết quả (macro, trung bình 5 fold; MF / BP / CC; pk_mean)

**known_removed** (cách chính của quyết định)

| aggregation | no_self_hit | self_hit | chênh (self - no) | chênh nhỏ nhất / lớn nhất qua fold |
|---|---|---|---|---|
| bitscore_vote | 0,4055 / 0,1992 / 0,3147 (0,3064) | 0,3889 / 0,1927 / 0,3031 (0,2949) | -0,0165 / -0,0064 / -0,0115 | MF -0,022 / -0,010; BP -0,0095 / -0,0043; CC -0,0162 / -0,0080 (5/5 fold âm) |
| max_identity | 0,2657 / 0,1254 / 0,2150 (0,2020) | 0,2658 / 0,1254 / 0,2150 (0,2020) | 0,0000 | bằng 0 (xem giải thích) |

micro `bitscore_vote` known_removed: no 0,3242 / 0,1404 / 0,2493 (0,2379), self 0,3189 / 0,1438 / 0,2411 (0,2346), chênh -0,0053 / +0,0034 / -0,0082 (BP dương, MF và CC âm). `max_identity` micro: chênh 0 đến +0,0001.

**known_kept** (không phải cách chính)

| aggregation | no_self_hit | self_hit | chênh |
|---|---|---|---|
| bitscore_vote | 0,5616 / 0,3805 / 0,5013 (0,4811) | 0,8084 / 0,7513 / 0,7801 (0,7799) | +0,247 / +0,371 / +0,279 |
| max_identity | 0,4192 / 0,2752 / 0,3761 (0,3568) | 0,8607 / 0,8793 / 0,8601 (0,8667) | +0,441 / +0,604 / +0,484 |

micro cùng chiều (chênh +0,28 đến +0,72). Chênh dương ở mọi fold (nhỏ nhất qua fold: MF +0,239, BP +0,364, CC +0,269 với `bitscore_vote` macro).

## 3. Giải thích (suy ra từ cấu trúc, chưa có thí nghiệm tách riêng)

- Nhãn của self-hit đúng bằng Known (đã propagation). Khi `known_removed`, Known bị loại khỏi truth và dự đoán, nên self-hit không thêm term đúng nào; với `max_identity` nó chỉ thêm term Known có Confidence 1 rồi bị loại, nên chênh = 0 (khớp test). Với `bitscore_vote`, self-hit có bitscore lớn nhất nên chiếm phần lớn trọng số phiếu, làm loãng Confidence của term đến từ homolog thật (và có thể chiếm chỗ trong cap), nên điểm giảm đồng nhất.
- Khi `known_kept`, Known nằm trong truth và self-hit chép chúng ở Confidence cao nên điểm tăng rất mạnh. Mức tăng này gần như là "chép lại điều đã biết"; chỉ có ý nghĩa nếu evaluator thật không loại Known annotation, điều chưa kiểm chứng được (ADR 0002).
- Vì vậy hai treatment cho tín hiệu ngược nhau và quyết định dựa vào việc evaluator thật chọn treatment nào; thí nghiệm này không trả lời được câu đó.

## 4. Quyết định về ADR 0002: GIỮ chính sách loại self-hit

Quy tắc: chỉ lật khi chênh lệch lớn và nhất quán qua các Aspect ở cách có loại Known, và không làm giảm điểm ở cách còn lại. Kết quả `known_removed`: `bitscore_vote` (cấu hình đang dùng) **giảm** ở cả ba Aspect (macro), `max_identity` **không đổi**. Không có chênh lệch dương, nên không đủ bằng chứng để lật; tăng mạnh ở `known_kept` không đủ vì nó không phải cách chính và đi kèm giảm ở cách còn lại. ADR 0002 giữ trạng thái accepted, cập nhật hệ quả. Không đổi code chính sách Test superset. Ghi chú cho ticket 22: nếu sau này có bằng chứng evaluator chính thức KHÔNG loại Known, nên đánh giá lại (lợi ích tiềm năng rất lớn trong kịch bản đó, và rủi ro là điểm giảm khoảng 0,006-0,017 nếu evaluator có loại Known).

## 5. Không làm / hạn chế

- Chưa chạy ensemble Homology + MLP với self-hit (cần cache OOF MLP; MLP không dùng known nên chỉ phần Homology đổi). Trong ensemble, phần Homology có trọng số 0,4-0,6 nên mọi chênh lệch sẽ bị pha loãng.
- Chưa chạy `specific` và fraction 0,5 (cùng self-hit, chỉ khác known; có thể chạy bằng `--mode specific`).
- Một seed, không có khoảng tin cậy ngoài min/max qua fold. Cluster split không loại hết leakage (ADR 0001). Protein Test thật trùng Train có Known annotation khác với known giả lập.

## 6. Ghi log và chạy lại

Một dòng trong `artifacts/experiments/runs.jsonl`, `kind: "pk-self-hit"`, nhãn `selfhit-pk-random-f0.3`, `git_commit` `9187a56ba9ef01574ee830fcc4303a13ecfe0258` (cây sạch), `config.significant_figures` 3, runtime 1.446 s (4 CPU, `--memory 6g`), `results[treatment][aggregation][averaging]` có `no_self_hit`, `self_hit` (`fmax`, `fmax_std_over_folds`, `n_proteins_total`, `pk_mean`), `paired_diff`, `per_fold`.

```
docker run --rm --memory 6g --cpus 4 -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.pkvalidation.selfhit --git-commit $(git rev-parse HEAD) \
  --mode random --fraction 0.3 --label selfhit-pk-random-f0.3
```
