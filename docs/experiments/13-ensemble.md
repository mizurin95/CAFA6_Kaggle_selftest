# Ticket 13: Ensemble của Homology transfer và MLP trên embedding

Kết hợp Homology transfer (ticket 08) với MLP trên embedding ESM2 và/hoặc ProtT5 (ticket 10, 12) bằng trung bình có trọng số theo từng Aspect; trọng số cho các điểm báo cáo chọn trên một fold selector riêng (trọng số triển khai ticket 14 chọn trên 5.000 protein OOF gộp, mục 2); kết quả đi qua `cafa6.postprocess` (Prediction propagation + giới hạn 1.500 term). Code: `src/cafa6/ensemble/`, test: `tests/ensemble/`.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Điểm chính là **validation nội bộ kiểu NK** trên Cluster split (known rỗng), KHÔNG phải official score CAFA 6 và không so với leaderboard. "nk_mean" là trung bình ba Aspect trong NK, là số tổng hợp duy nhất được báo trên Cluster split. Cluster split không loại hết leakage (ADR 0001); số tuyệt đối có thể lạc quan, **xếp hạng tương đối** giữa các cấu hình là phần đáng tin hơn.
- Trọng số của các điểm này chọn trên một fold selector (mục 2), chỉ giảm selection bias và chưa phải nested validation độc lập, nên các điểm **có thể lạc quan**; ticket 18 (`18-cross-fitted-weights.md`) tính lại với trọng số cross-fitted làm đối chiếu và thấy chênh rất nhỏ.
- Một seed (0), 5 fold, một lần chạy mỗi cấu hình. Các cấu hình dùng cùng fold nên so sánh **theo cặp từng fold** (mục 5) chặt hơn so sánh với std giữa fold.
- Điểm PK-like / LK-like (mục 6) là **mô phỏng gần đúng** bằng cách giấu Annotation của ticket 11, không phải official PK score.
- Các predictor ở đây không dùng known annotations của protein (chỉ nhìn sequence/embedding), nên không tận dụng được lợi thế thật của nhóm PK/LK.

## 1. Quy tắc kết hợp

Với một Aspect, trọng số `w_h` (Homology transfer) và `w_m` cho mỗi MLP (tổng bằng 1). Term vắng ở một nguồn tính là 0 cho nguồn đó.

- protein **có** ít nhất một hit DIAMOND: `Confidence(t) = w_h * H(t) + sum_m w_m * M_m(t)`;
- protein **không có hit**: `Confidence(t) = sum_m w_m * M_m(t) / sum_m w_m` (chỉ MLP, không bị co lại do thiếu phần homology; nếu không có quy tắc này, 16% protein không hit sẽ có Confidence thấp hơn mặt bằng chung và bị ngưỡng toàn cục phạt).

`H` là `bitscore_vote` (ticket 08), `M_m` là xác suất sigmoid của MLP với Target vocabulary `frequency` K = MF 3.000 / BP 3.000 / CC 1.500 (cấu hình ticket 10/12). Kết quả kẹp vào (0, 1], sắp theo (protein, term), nên không phụ thuộc thứ tự dòng đầu vào (`blend.py`, có test). Không thêm stacker: blend đã vượt từng nguồn ở mọi fold (mục 5), nên chưa có lý do để tăng độ phức tạp.

## 2. Chọn trọng số (không để fold được chấm ảnh hưởng)

- Với fold được chấm `k`, trọng số mọi Aspect chọn trên **fold selector `s = (k+1) mod 5`**, dùng một tập con cố định ngẫu nhiên 3.000 protein của fold `s` (seed 0) và dự đoán out-of-fold của chúng; sau đó áp trọng số cho **toàn bộ** fold `k` để chấm. Fold `k` không đóng góp gì vào lựa chọn.
- Dự đoán out-of-fold của fold `s` đến từ mô hình huấn luyện trên các fold khác `s` (trong đó có `k`): nhãn fold `k` có mặt trong dữ liệu huấn luyện của mô hình tạo ra dự đoán trên `s`, nhưng dự đoán của fold `k` không tham gia chọn. Đây là mức nested tối thiểu; chưa làm nested hoàn toàn (huấn luyện lại MLP loại cả `k` và `s`).
- Tìm kiếm là lưới xác định, hai bước (`weights.py`): (1) nếu có hai MLP, chọn tỉ lệ giữa chúng trong {0; 0,25; 0,5; 0,75; 1} trên hỗn hợp MLP riêng (không homology); (2) chọn `w_h` trong {0; 0,1; ...; 1} với trọng số MLP = `(1 - w_h)` nhân tỉ lệ. Tiêu chí: Weighted F-max macro của Aspect đó trên tập selector. Hòa thì lấy `w_h` nhỏ hơn. Mỗi Aspect chọn riêng.
- Trọng số chọn được rất ổn định giữa 5 fold (bảng đầy đủ trong experiment log, `weights`): với `H+esm2+prott5`, `w_h` = BP 0,6-0,7, MF 0,5-0,6, CC 0,3-0,4; trong phần MLP, ProtT5 chiếm khoảng 3/4 ở BP và CC, bằng ESM2 ở MF.
- **Trọng số cho ticket 14** (mô hình huấn luyện trên cả Train set): gộp 1.000 protein ngẫu nhiên mỗi fold (5.000 protein, dự đoán out-of-fold) rồi chạy cùng tìm kiếm (`python -m cafa6.ensemble.fit_final weights`). **Đây là quy trình thứ hai, khác với bảng điểm ở mục 4-6** (các điểm đó dùng trọng số fold selector ở trên). Lý do tách: để triển khai cần một bộ trọng số duy nhất dùng mọi fold; nhưng tập 5.000 protein chồng lên các fold được chấm, nên bộ này **không** dùng để báo điểm, và điểm mục 4-6 không phải điểm của bộ trọng số đã triển khai. Cả hai cách chỉ giảm selection bias, chưa phải nested validation độc lập (xem ticket 18, `18-cross-fitted-weights.md`):
  - `H+esm2+prott5`: BP w_h 0,6 (esm2 0,1 / prott5 0,3); CC w_h 0,4 (0,15 / 0,45); MF w_h 0,6 (0,2 / 0,2);
  - `H+prott5`: BP 0,6 / 0,4; CC 0,5 / 0,5; MF 0,6 / 0,4 (file `artifacts/ensemble/weights_prott5.json`; ba nguồn ở `weights_esm2+prott5.json`).

## 3. Cache dự đoán out-of-fold

`python -m cafa6.ensemble.oof` huấn luyện, cho mỗi fold `k` và Aspect, một MLP trên 4 fold còn lại (cùng công thức, vocabulary, seed 0 và 12 epoch như ticket 10/12) và lưu xác suất float16 của fold `k` vào `artifacts/ensemble/oof/<nguồn>/fold{k}_{aspect}.npy` (kèm danh sách term của vocabulary fold đó). Homology: hit DIAMOND đã cache của ticket 08 (`artifacts/homology/hits_fold{k}.tsv.gz`, database = 4 fold khác) được gộp bằng `bitscore_vote` rồi cache `oof/homology/fold{k}.parquet`. Nhờ đó mỗi thí nghiệm ensemble chỉ là blend + chấm, không train lại.

Kiểm tra nhất quán: điểm MLP đơn và Homology đơn tính lại từ cache **trùng ticket 10, 12 và 08** (mục 4: ESM2 0,6289 / 0,3834 / 0,5871; ProtT5 0,6322 / 0,3920 / 0,6000; concat 0,6326 / 0,3944 / 0,6003; Homology 0,5690 / 0,3676 / 0,4835), nên pipeline cache không làm lệch kết quả.

Theo dõi thời gian thực: phần train dùng đúng định dạng `train_log.jsonl` của ticket 10 (`artifacts/training/oof-<nguồn>-s0/`, hiện được trên dashboard `cafa6-dash`).

## 4. Kết quả NK, 5 fold: ba cấu hình ensemble và từng nguồn riêng

Weighted F-max trung bình 5 fold (± std giữa fold, n-1). Cả cột "nguồn đơn" cũng được tính lại qua cùng pipeline (cap 1.500 term tổng cho cả ba Aspect của một protein, ticket 07/08 làm giống thế; ticket 10 cap theo từng Aspect, khác không đáng kể).

**macro**

| cấu hình | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| Homology (08) | 0.5690 ±0.0061 | 0.3676 ±0.0032 | 0.4835 ±0.0044 | 0.4733 |
| MLP ESM2 (10) | 0.6289 ±0.0037 | 0.3834 ±0.0045 | 0.5871 ±0.0026 | 0.5332 |
| MLP ProtT5 (12) | 0.6322 ±0.0035 | 0.3920 ±0.0034 | 0.6000 ±0.0040 | 0.5414 |
| MLP concat ESM2+ProtT5 (12) | 0.6326 ±0.0037 | 0.3944 ±0.0042 | 0.6003 ±0.0029 | 0.5424 |
| MLP trung bình ESM2, ProtT5 (hai mô hình riêng) | 0.6399 ±0.0036 | 0.3968 ±0.0043 | 0.6046 ±0.0039 | 0.5471 |
| **A: Homology + MLP(ESM2)** | 0.6433 ±0.0050 | 0.4117 ±0.0049 | 0.5943 ±0.0023 | 0.5498 |
| **B: Homology + MLP(ProtT5)** | 0.6473 ±0.0037 | 0.4177 ±0.0046 | 0.6060 ±0.0043 | 0.5570 |
| **C: Homology + cả hai MLP** | **0.6510** ±0.0045 | **0.4191** ±0.0043 | **0.6089** ±0.0035 | **0.5597** |
| Homology + MLP concat | 0.6464 ±0.0042 | 0.4177 ±0.0045 | 0.6060 ±0.0034 | 0.5567 |

**micro**

| cấu hình | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| Homology (08) | 0.4735 | 0.2882 | 0.3916 | 0.3845 |
| MLP ESM2 | 0.4944 | 0.3235 | 0.4842 | 0.4340 |
| MLP ProtT5 | 0.4993 | 0.3314 | 0.4994 | 0.4434 |
| MLP concat | 0.5015 | 0.3325 | 0.4994 | 0.4445 |
| MLP trung bình hai mô hình | 0.5086 | 0.3370 | 0.5049 | 0.4502 |
| A: Homology + MLP(ESM2) | 0.5162 | 0.3376 | 0.4926 | 0.4488 |
| B: Homology + MLP(ProtT5) | 0.5203 | 0.3438 | 0.5071 | 0.4571 |
| **C: Homology + cả hai MLP** | **0.5250** | **0.3460** | **0.5104** | **0.4605** |
| Homology + MLP concat | 0.5204 | 0.3446 | 0.5061 | 0.4571 |

Baseline prior ticket 07 (macro): MF 0,3632, BP 0,2226, CC 0,3576 (nk_mean 0,3145).

## 5. Đọc kết quả (so sánh theo cặp từng fold, macro; micro cùng chiều)

Mức chênh trung bình 5 fold, trong ngoặc là chênh **nhỏ nhất** trong 5 fold (dương nghĩa là cả 5 fold cùng chiều):

| so sánh | MF | BP | CC | trung bình ba Aspect |
|---|---|---|---|---|
| A (H+ESM2) trừ MLP ESM2 | +0,0144 (+0,0118) | +0,0282 (+0,0267) | +0,0072 (+0,0065) | +0,0166 |
| B (H+ProtT5) trừ MLP ProtT5 | +0,0151 (+0,0142) | +0,0257 (+0,0226) | +0,0060 (+0,0044) | +0,0156 |
| B trừ Homology | +0,0783 | +0,0502 | +0,1225 | +0,0837 |
| B trừ A (ProtT5 thay ESM2) | +0,0040 (+0,0007) | +0,0061 (+0,0056) | +0,0116 (+0,0091) | +0,0072 |
| C trừ B (thêm ESM2 vào ProtT5) | +0,0036 (+0,0017) | +0,0014 (+0,0003) | +0,0030 (+0,0016) | +0,0027 |
| C trừ A (thêm ProtT5 vào ESM2) | +0,0076 | +0,0075 | +0,0146 | +0,0099 |
| C trừ "Homology + concat" | +0,0046 (+0,0019) | +0,0014 (+0,0008) | +0,0030 (+0,0016) | +0,0030 |

- **Ensemble tốt hơn từng nguồn riêng lẻ**, ở cả 5 fold, cả 3 Aspect, cả macro và micro (chênh nhỏ nhất vẫn dương). Phần thêm so với MLP: khoảng +0,015 trung bình (BP lớn nhất, +0,026-0,028; CC nhỏ nhất, +0,006-0,007). Homology bù đúng chỗ MLP yếu: protein có hit gần (đặc biệt BP) và term hiếm ngoài vocabulary của MLP.
- **ProtT5 tốt hơn ESM2 trong ensemble** (B trừ A +0,007 trung bình; CC +0,012, nhất quán ở mọi fold), cùng chiều với ticket 12 (+0,008 khi chỉ có MLP). Lợi thế ProtT5 không bị homology che mất.
- **Thêm ESM2 vào ProtT5 (C trừ B) chỉ được +0,0027 macro (+0,0034 micro)**, nhỏ nhưng cùng dấu ở cả 15 ô (fold x Aspect) macro, nên không phải nhiễu của riêng một fold; ở mức tuyệt đối nhỏ hơn std giữa fold (0,003-0,005). Hai mô hình riêng + homology (C) vẫn hơn dùng embedding nối (+0,0030): trong ensemble, nối hai embedding vào một MLP **không** đáng, trong khi trung bình hai MLP riêng thì có hơn chút.
- Điều bảng KHÔNG cho thấy: (a) mức tăng C so với B có thể một phần là hiệu ứng "trung bình hai mô hình" (giảm phương sai) chứ không riêng "hai embedding khác nhau"; chưa chạy đối chứng hai MLP ProtT5 khác seed. (b) Chỉ một seed; (c) chỉ validation kiểu NK, protein Test thật giống Train hơn sẽ nghiêng về Homology (trọng số homology có thể nên lớn hơn khi nhiều hit mạnh; không đo ở đây).
- Số term bị cap 1.500 loại (5 fold, tổng): Homology 219.140; MLP đơn 30.712-40.701; ensemble 784.092-1.396.807. Cap chạm nhiều hơn khi trộn vì hợp của hai nguồn dài hơn; điểm vẫn tăng.

## 6. PK-like và LK-like (mô phỏng gần đúng, KHÔNG phải official PK score)

Cùng dự đoán out-of-fold và trọng số NK ở trên; chỉ đổi phần được chấm: Holdout của ticket 11 (`make_pk_holdout`/`make_lk_holdout`, seed `0 + k`, `random` 0,3 và `specific` 0,3, cùng protein và cùng term bị giấu như ticket 11). Annotation bị giấu thuộc protein ở fold `k`, nên không nằm trong dữ liệu huấn luyện của MLP hay database DIAMOND của fold đó (có `assert_no_leak` ở ticket 11). Predictor ở đây không dùng known. Baseline ticket 11 là prior tần suất.

**macro, trung bình 5 fold (mean = trung bình ba Aspect)**

| cấu hình | PK-like random: MF / BP / CC | mean | PK-like specific mean | LK-like: MF / BP / CC | mean |
|---|---|---|---|---|---|
| prior (ticket 11) | 0.2573 / 0.0996 / 0.2042 | 0.1870 | 0.1433 | 0.3190 / 0.2264 / 0.3609 | 0.3021 |
| Homology | 0.4054 / 0.1992 / 0.3146 | 0.3064 | 0.2731 | 0.5689 / 0.3760 / 0.4924 | 0.4791 |
| MLP ESM2 | 0.4319 / 0.1913 / 0.3820 | 0.3351 | 0.2853 | 0.6195 / 0.3923 / 0.5844 | 0.5321 |
| MLP ProtT5 | 0.4319 / 0.1991 / 0.3963 | 0.3424 | 0.2926 | 0.6228 / 0.4009 / 0.5965 | 0.5401 |
| A: H + ESM2 | 0.4521 / 0.2126 / 0.3917 | 0.3521 | 0.3044 | 0.6364 / 0.4210 / 0.5931 | 0.5502 |
| B: H + ProtT5 | 0.4546 / 0.2177 / 0.4035 | 0.3586 | 0.3107 | 0.6400 / 0.4272 / 0.6031 | 0.5568 |
| **C: H + cả hai** | **0.4593 / 0.2183 / 0.4083** | **0.3620** | **0.3133** | **0.6439 / 0.4285 / 0.6061** | **0.5595** |

**micro (mean ba Aspect)**: PK-like random: prior 0,1117, Homology 0,2379, MLP ESM2 0,2679, MLP ProtT5 0,2751, A 0,2824, B 0,2893, **C 0,2928**; PK-like specific: prior 0,1041, Homology 0,2176, A 0,2510, B 0,2565, **C 0,2596**; LK-like: prior 0,2159, Homology 0,3908, A 0,4535, B 0,4615, **C 0,4649**.

Đọc: thứ tự giống validation NK (C > B > A > MLP đơn > Homology > prior), ensemble hơn từng nguồn trên cả PK-like và LK-like, và vượt baseline prior rất xa (PK-like random macro 0,362 so với 0,187). Chênh B so với C trên PK-like cỡ +0,003-0,004, cùng cỡ với NK. Không nói được: điểm PK thật; Annotation bị giấu là Annotation đã tồn tại (không phải Annotation mới sau deadline), phân phối của chúng có thể khác; trọng số được chọn cho NK chứ không tối ưu riêng cho PK; `specific` thấp hơn `random` như ticket 11 (số phụ thuộc thiết kế mô phỏng). Chỉ dùng để so sánh tương đối giữa các predictor.

## 7. Chính sách ancestor khi cắt 1.500 term: `keep_ancestors` so với `drop_branch`

Ticket 07 không phân biệt được hai chính sách vì prior không có hòa ở ranh giới cắt. Ở đây chạy lại với predictor thật: ensemble `H+esm2+prott5` (trọng số chọn trên fold selector 1), **fold 0** (16.481 protein), cap tổng cho cả ba Aspect của một protein. Bảng ghi Weighted F-max macro nk theo Aspect và số term bị loại (record `ensemble-policy`).

| max_terms | policy | term bị loại | macro MF / BP / CC | micro MF / BP / CC |
|---|---|---|---|---|
| 1.500 | keep_ancestors | 261.072 | 0.65503 / 0.41674 / 0.60522 | 0.52810 / 0.34587 / 0.50795 |
| 1.500 | drop_branch | 262.566 | giống hệt | giống hệt |
| 300 | keep_ancestors | 7.845.509 | 0.65503 / 0.41674 / 0.60522 | 0.52810 / 0.34593 / 0.50795 |
| 300 | drop_branch | 7.850.894 | giống hệt | 0.52810 / 0.34595 / 0.50795 |
| 100 | keep_ancestors | 11.088.537 | 0.65522 / 0.41648 / 0.60539 | 0.52952 / 0.34749 / 0.50802 |
| 100 | drop_branch | 11.092.227 | 0.65520 / 0.41648 / 0.60539 | 0.52960 / 0.34757 / 0.50803 |
| 50 | keep_ancestors | 11.912.587 | 0.65284 / 0.41532 / 0.60510 | 0.52127 / 0.32159 / 0.50247 |
| 50 | drop_branch | 11.916.338 | 0.65276 / 0.41490 / 0.60515 | 0.52114 / 0.32079 / 0.50244 |

Kết luận: với predictor thật hai chính sách **bắt đầu khác nhau** (drop_branch loại thêm 1.500-5.400 term, vì bỏ cả nhánh), nhưng chênh Weighted F-max không quá 0,0008 (BP micro ở cap 50 là lớn nhất, keep_ancestors hơn 0,0008) và dấu không nhất quán (drop_branch hơn nhẹ ở cap 100 và 300 micro, thua ở cap 50). Ở mức cap thật 1.500 chênh bằng 0 trên mọi ô. **Giữ `keep_ancestors` làm mặc định**: không có bằng chứng drop_branch tốt hơn, và `keep_ancestors` không để term mồ côi và luôn điền đủ `max_terms`. Giới hạn: một fold, một seed; cap thực 1.500 hầu như không ảnh hưởng điểm (nhiều term cùng Confidence rất thấp bị cắt, nằm dưới ngưỡng 0,01 của lưới).

## 8. Khuyến nghị: trích embedding nào cho Test superset (ticket 14)

Chi phí trích 224.309 protein Test (ticket 12): ESM2 4-5 giờ; ProtT5 9-11 giờ; cả hai 13-16 giờ (chạy lần lượt).

| lựa chọn | nk_mean macro (micro) | so với lựa chọn rẻ nhất | giờ trích thêm |
|---|---|---|---|
| Homology + ESM2 | 0,5498 (0,4488) | cơ sở | 4-5 |
| Homology + ProtT5 | 0,5570 (0,4571) | +0,0072 (+0,0083) | 9-11 (thêm 5-6 giờ so với ESM2) |
| Homology + cả hai | 0,5597 (0,4605) | +0,0099 (+0,0117); +0,0027 (+0,0034) so với ProtT5 | 13-16 (thêm 4-5 giờ so với ProtT5) |

**Khuyến nghị: trích ProtT5 trước và dùng `Homology + MLP(ProtT5)` làm cấu hình mặc định** (nó đã lấy được khoảng 73% mức tăng tổng của C so với ESM2 một mình). ESM2 là phần thêm tùy chọn: nếu sau khi ProtT5 xong còn ngân sách 4-5 giờ GPU, thêm ESM2 cho C với mức tăng khoảng +0,003 macro (nhỏ, nhất quán ở mọi fold, chưa kiểm chứng trên Test thật). Nếu phải chọn đúng một embedding và thời gian là ràng buộc cứng, ESM2 một mình (4-5 giờ) mất khoảng 0,007 so với ProtT5 trong ensemble. **Không trích hai embedding chỉ để nối** (Homology + concat 0,5567 không hơn Homology + ProtT5 0,5570). Vì `EnsemblePredictor` và `MlpPredictor` không phụ thuộc loại embedding và cache trích resumable (sha1), ticket 14 có thể trích ProtT5, chạy được ngay, rồi thêm ESM2 sau mà không làm lại gì.

Lý do cho thứ tự "ProtT5 trước": (1) ProtT5 hơn ESM2 trong mọi cấu hình đã đo (MLP đơn ticket 12, ensemble mục 5, PK-like/LK-like mục 6); (2) mức tăng của ESM2 thêm vào ProtT5 bằng khoảng 1/3 mức tăng của ProtT5 thay ESM2 trong khi tốn thêm 4-5 giờ so với tốn 5-6 giờ. Phụ thuộc vào ngân sách thời gian của chủ dự án, không do số liệu quyết định.

## 9. Triển khai cho ticket 14

- `cafa6.ensemble.EnsemblePredictor(graph, homology, mlps, weights)` thỏa giao diện `predict(proteins) -> DataFrame[protein, term, confidence]` của `cafa6.submission`; đầu ra là dự đoán thô, `write_submission` áp Prediction propagation + cap 1.500. `homology` là `HomologyPredictor` (database = cả Train set, hit tìm bằng DIAMOND), `mlps` là `MlpPredictor` đã train (`MlpPredictor.fit(...)`, `save`/`load`).
- Đã train và lưu MLP trên **toàn bộ Train set** cho ESM2 và ProtT5: `artifacts/ensemble/models/{esm2,prott5}.pt` (cùng công thức seed 0, 12 epoch). Trọng số mục 2.
- **Deterministic**: cố định seed và cấu hình cho cùng kết quả: test `test_mlp_predictor_is_deterministic_for_a_fixed_seed_and_differs_across_seeds` (CPU, hai lần fit cùng seed cho đúng cùng dự đoán, khác seed thì khác), blend/predict không phụ thuộc thứ tự dòng hay cỡ lô (`test_prediction_does_not_depend_on_batching`, `test_blend_is_deterministic_and_sorted`), và điểm fold 0 của lần chạy thử và của lần chạy đầy đủ (hai tiến trình riêng) **bằng nhau từng bit** (`H+esm2` MF 0,6480219764266836). Trên GPU, huấn luyện CUDA có thể lệch ở chữ số cuối (ticket 10); điểm tính lại trùng 4 chữ số với ticket 10/12.

## 10. Tài nguyên

| bước | thời gian | RAM đỉnh | VRAM đỉnh (torch) |
|---|---|---|---|
| OOF MLP ESM2 (5 fold x 3 Aspect) | 1.025 s | 3,24 GiB | 0,78 GiB |
| OOF MLP ProtT5 | 1.044 s | 2,98 GiB | 0,70 GiB |
| OOF MLP concat | 1.036 s | 4,31 GiB | 1,12 GiB |
| MLP cuối trên toàn Train (mỗi embedding) | vài phút | 3,2 GiB | (chưa đo riêng) |
| Chấm ensemble, 1 fold, 9 cấu hình + PK/LK | khoảng 45-50 phút (3 tiến trình song song) | 3,2-3,4 GiB | không dùng GPU |

RAM lấy từ `ru_maxrss` (gồm cả trang mmap của file embedding nên là cận trên). Mọi container chạy với `--memory` 3-5g và `--cpus` 3-4 (train MLP: `--memory 5g --cpus 4`). **Hai tiến trình chấm bị kernel dừng (exit 137) khi giới hạn là 3g** ở cấu hình ba nguồn (hợp của ba nguồn MLP + homology cùng nằm trong bộ nhớ); chạy lại với 4g và 5g thì qua, và kết quả được ghép từ ba file JSON từng fold (`artifacts/ensemble/eval_part{A,B,C}.json`). Dùng 3g cho mỗi tiến trình sẽ không đủ nếu giữ cả ba nguồn trong bộ nhớ; chấm từng Aspect riêng sẽ giảm đỉnh, chưa làm. VRAM đỉnh khi train rất nhỏ so với GPU 8 GB, không có OOM GPU. Thời gian của dòng `ensemble-5fold` trong log ghi 0 s vì dòng đó là bước ghép các file từng fold; thời gian thực mỗi fold ở bảng trên.

## 11. Experiment log

Các record trong `artifacts/experiments/runs.jsonl`: `kind: "ensemble-oof-mlp"` (nhãn `oof-esm2`, `oof-prott5`, `oof-esm2_prott5`; thời gian, RAM, VRAM), `kind: "ensemble"` (nhãn `ensemble-5fold`: `results[macro|micro][cấu hình]` gồm `fmax`, std, `nk_mean`, `per_fold`, `holdout` PK-random/PK-specific/LK; `weights` theo cấu hình, fold, Aspect; `terms_dropped_by_cap`), `kind: "ensemble-policy"` (nhãn `ensemble-policy-esm2-prott5`: bảng mục 7). `validation_kind` = "ensemble: internal NK-style validation on Cluster split (weights chosen on a separate selector fold), plus approximate PK-like / LK-like simulation by Annotation holdout; NOT the official score". Commit ghi trong log là `f86c4e1-wt` (worktree trên f86c4e1 chưa commit lúc chạy); mã ticket 13 đã được commit (`a6a67c3`) và merge vào nhánh tích hợp (`e45d5b6`).

## 12. Chạy lại

```
# 1) OOF MLP cho từng embedding (resumable; cần --gpus all)
docker run --rm --gpus all --memory 5g --cpus 4 -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts \
  cafa6:latest python -m cafa6.ensemble.oof --emb-dir artifacts/embeddings/train_prott5 --name prott5
# 2) chấm ensemble (3 tiến trình song song chia fold, mỗi cái --memory 4g trở lên), rồi ghép:
python -m cafa6.ensemble.evaluate --sources esm2 prott5 --concat esm2_prott5 --folds 0 1 \
  --pk-configs homology mlp:esm2 mlp:prott5 H+esm2 H+prott5 H+esm2+prott5 --no-record --out-json artifacts/ensemble/eval_partA.json
python -m cafa6.ensemble.evaluate --mode merge --sources esm2 prott5 --concat esm2_prott5 --inputs artifacts/ensemble/eval_part*.json --label ensemble-5fold
# 3) so sánh ancestor policy
python -m cafa6.ensemble.evaluate --mode policy --sources esm2 prott5 --folds 0
# 4) MLP cuối và trọng số cho ticket 14
python -m cafa6.ensemble.fit_final mlp --emb-dir artifacts/embeddings/train_prott5 --name prott5
python -m cafa6.ensemble.fit_final weights --sources esm2 prott5
```

## 13. Kiểm thử (`tests/ensemble/`)

Chạy bằng `make test ARGS="tests/ensemble -q"` (CPU, không cần dữ liệu thật): blend (hợp term, protein không hit dùng MLP không bị co, hai MLP, trọng số không hợp lệ bị từ chối, kết quả không phụ thuộc thứ tự), chọn trọng số (tìm đúng điểm tối ưu của hàm chấm có đỉnh đã biết, hòa thì chọn `w_h` nhỏ, bỏ qua NaN), fold selector luôn khác fold được chấm, cache OOF khứ hồi, `EnsemblePredictor` (giao diện, trọng số theo Aspect, không phụ thuộc cỡ lô), `MlpPredictor` (deterministic theo seed, save/load, chỉ dự đoán term của vocabulary Aspect).
