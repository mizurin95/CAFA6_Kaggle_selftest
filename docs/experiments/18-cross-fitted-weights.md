# Ticket 18: Điểm ensemble với trọng số chọn chéo (cross-fitted)

Tính lại điểm ensemble của ticket 13 với trọng số chọn chéo, từ các dự đoán out-of-fold (OOF) **đã có** trong `artifacts/` (không huấn luyện lại model, không tính lại embedding hay DIAMOND). Mọi con số là **validation nội bộ kiểu NK trên Cluster split, không phải official score**; chỉ báo `nk_mean` (trung bình ba Aspect; không có Final score vì Cluster split không có đủ Knowledge group, quy ước ticket 16).

## Quy trình

- Mỗi fold `k` được chấm bằng trọng số chọn trên các fold **còn lại**: lấy 1.000 protein ngẫu nhiên mỗi fold (seed 0), gộp dự đoán OOF của 4 fold khác `k`, chạy cùng lưới tìm kiếm xác định như ticket 13 (`weights.cross_fitted_weights`, `evaluate.select_cross_fitted`), rồi áp trọng số cho **toàn bộ** fold `k`. Phần còn lại (blend, propagation, cap 1.500, làm tròn 3 chữ số có nghĩa) giữ nguyên.
- Kết quả cũ (ticket 13, trọng số chọn trên fold selector `(k+1) mod 5`, 3.000 protein) giữ làm **tham chiếu**, record `ensemble-5fold`. Cả hai quy trình đều chấm trên cùng OOF của 5 fold.

## Điều cách này KHÔNG làm được

Cách này **chỉ giảm selection bias** (protein của fold được chấm không tham gia chọn trọng số). Nó **chưa phải nested validation độc lập**: dự đoán OOF của các fold dùng để chọn đến từ MLP đã huấn luyện trên các fold khác, trong đó có fold được chấm, nên nhãn của fold `k` vẫn ảnh hưởng gián tiếp tới lựa chọn. Homology cũng dùng database gồm fold `k`. Cluster split không loại hết leakage (ADR 0001). Báo cáo này không khẳng định "không rò rỉ".

## Về quy trình trong tài liệu cũ

Ticket 13 và doc 13/14 trước đây lẫn hai quy trình: các điểm ticket 13 dùng trọng số fold selector `(k+1) mod 5` (xác nhận qua `weights` từng fold trong record `ensemble-5fold`: trọng số khác nhau giữa các fold), còn trọng số triển khai của ticket 14 chọn trên **5.000 protein OOF gộp** (chồng lên các fold được chấm). Đã sửa tài liệu cho khớp: điểm ticket 13 không phải điểm của bộ trọng số triển khai ở ticket 14.

## Kết quả (Weighted F-max, trung bình 5 fold; tham chiếu -> cross-fitted)

**macro**

| cấu hình | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| Homology + ESM2 | 0.6433 -> 0.6438 | 0.4117 -> 0.4121 | 0.5943 -> 0.5946 | 0.5498 -> 0.5501 |
| Homology + ProtT5 | 0.6473 -> 0.6477 | 0.4177 -> 0.4179 | 0.6060 -> 0.6055 | 0.5570 -> 0.5570 |
| Homology + ESM2 + ProtT5 | 0.6510 -> 0.6507 | 0.4191 -> 0.4194 | 0.6089 -> 0.6091 | 0.5597 -> 0.5597 |
| Homology + MLP concat | 0.6464 -> 0.6470 | 0.4177 -> 0.4179 | 0.6060 -> 0.6061 | 0.5567 -> 0.5570 |
| MLP trung bình ESM2, ProtT5 | 0.6399 -> 0.6405 | 0.3968 -> 0.3967 | 0.6046 -> 0.6046 | 0.5471 -> 0.5473 |

**micro**

| cấu hình | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| Homology + ESM2 | 0.5162 -> 0.5164 | 0.3376 -> 0.3368 | 0.4926 -> 0.4929 | 0.4488 -> 0.4487 |
| Homology + ProtT5 | 0.5203 -> 0.5208 | 0.3438 -> 0.3456 | 0.5071 -> 0.5063 | 0.4571 -> 0.4575 |
| Homology + ESM2 + ProtT5 | 0.5250 -> 0.5243 | 0.3460 -> 0.3476 | 0.5104 -> 0.5099 | 0.4605 -> 0.4606 |
| Homology + MLP concat | 0.5204 -> 0.5215 | 0.3446 -> 0.3446 | 0.5061 -> 0.5060 | 0.4571 -> 0.4574 |
| MLP trung bình ESM2, ProtT5 | 0.5086 -> 0.5089 | 0.3370 -> 0.3366 | 0.5049 -> 0.5049 | 0.4502 -> 0.4502 |

Đọc: chênh `nk_mean` giữa hai quy trình nằm trong khoảng -0,0001 đến +0,0005 (macro và micro), nhỏ hơn rất nhiều so với std giữa fold (0,003-0,005) và so với khoảng cách giữa các cấu hình. Ở mức đo này không thấy dấu hiệu bản cũ lạc quan vì lựa chọn trọng số (chênh cỡ nhiễu), và thứ tự các cấu hình không đổi; đây là diễn giải từ chênh rất nhỏ, không phải bằng chứng bản cũ đúng. Với `H+prott5`, trọng số cross-fitted giống nhau ở cả 5 fold (BP 0,6 / CC 0,5 / MF 0,6 cho Homology), trùng bộ trọng số triển khai ticket 14. Kết quả này chỉ nói selection bias của việc chọn trọng số (ít tham số: một trọng số mỗi Aspect) là nhỏ; nó không nói gì về leakage còn lại của Cluster split hay về điểm thật.

Bản cũ vẫn là tham chiếu và được gắn nhãn "có thể lạc quan" (chưa kiểm chứng độc lập); bản cross-fitted đứng cạnh nó, không thay thế.

## Ghi lại

- Record `kind: "ensemble"`, nhãn `ensemble-5fold-crossfit` trong `artifacts/experiments/runs.jsonl` (`config.weight_scheme: "cross_fitted"`, `crossfit_per_fold: 1000`, `config.significant_figures: 3` (ticket 17, thêm vào record sau khi chạy), cap 1.500, `keep_ancestors`; `validation_kind` nêu rõ giới hạn. Chỉ 5 cấu hình có chọn trọng số được chạy lại; PK-like/LK-like không chạy (ngoài phạm vi). Per-fold: `artifacts/ensemble/eval_crossfit.json`. Commit nền ghi là `15507e9-wt` (mã chạy chưa commit lúc chạy).
- Thời gian: 5.406 s (khoảng 1 giờ 30 phút) một tiến trình (7 GiB), RAM đỉnh 5,18 GiB, không dùng GPU.

## Chạy lại

```
python -m cafa6.ensemble.evaluate --sources esm2 prott5 --concat esm2_prott5 --weight-scheme cross_fitted \
  --crossfit-per-fold 1000 --pk-configs --label ensemble-5fold-crossfit --out-json artifacts/ensemble/eval_crossfit.json
```

So sánh hai record: `python -m cafa6.ensemble.evaluate --mode compare --inputs ensemble-5fold ensemble-5fold-crossfit`.

Kiểm thử: `tests/ensemble/test_weights.py` (trọng số của fold chỉ chọn từ các fold còn lại, trên hàm chấm có đỉnh tính tay), `tests/ensemble/test_crossfit.py` (đầu-cuối trên OOF tổng hợp: fold 0 chọn trọng số từ fold 1 và ngược lại; ghép tham chiếu với cross-fitted).
