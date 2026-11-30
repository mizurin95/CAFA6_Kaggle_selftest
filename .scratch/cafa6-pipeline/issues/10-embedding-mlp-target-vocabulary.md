# 10: MLP trên embedding và Target vocabulary

**What to build:** Train MLP riêng cho từng Aspect trên embedding ESM2 với Label set đã propagate, đồng thời thử nghiệm cách chọn Target vocabulary.

**Blocked by:** 07, 09

**Status:** resolved

- [x] MLP riêng cho từng Aspect, train trên Cluster split; báo cáo Weighted F-max theo Aspect trong experiment log
- [x] Thử nghiệm Target vocabulary theo ba cách: theo frequency, theo độ phủ IA, và theo Weighted F-max trên validation; so sánh kết quả với nhiều kích thước K
- [x] Ghi kết luận về kích thước Target vocabulary cho từng Aspect (câu hỏi mở của spec)
- [x] Nguồn dự đoán đi qua Prediction propagation và giới hạn 1.500 term; cố định seed
- [x] Theo dõi train theo thời gian thực: vòng train ghi một dòng JSON mỗi N bước và mỗi epoch vào log riêng của lần chạy (flush ngay), gồm loss train, loss validation, Weighted F-max validation theo từng Aspect, tốc độ (mẫu/giây), VRAM đang dùng và thời gian còn lại ước tính
- [x] Một trang HTML tự làm mới (không cần cài thêm thư viện) đọc log đó và vẽ đường loss và Weighted F-max; mở được từ trình duyệt qua một cổng cục bộ khi chạy trong container, và có một lệnh khởi động nó
- [x] Weighted F-max mỗi epoch tính trên một tập con validation cố định (ghi rõ kích thước và seed); điểm đầy đủ chỉ tính ở cuối lần chạy
- [x] Cuối mỗi lần chạy, bản ghi đầy đủ (cấu hình, điểm từng Aspect, thời gian, đường cong train) được thêm vào experiment log chung

## Answer

Báo cáo đầy đủ: `docs/experiments/10-embedding-mlp.md`. Điểm là validation nội bộ kiểu NK trên Cluster split, không phải official score.

MLP riêng cho MF, BP, CC trên embedding ESM2-650M (82.404 protein, 81,5 phút trích), BCE, 12 epoch cố định, seed 0, hậu xử lý bằng `cafa6.postprocess` (cap 1.500). Weighted F-max trung bình 5 fold, cấu hình frequency K = MF 5.000 / BP 8.000 / CC 3.000, so với baseline ticket 07 (prior):

| averaging | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| macro baseline | 0.3632 | 0.2226 | 0.3576 | 0.3145 |
| macro MLP | 0.6307 | 0.3889 | 0.5879 | 0.5358 |
| micro baseline | 0.1621 | 0.1918 | 0.2831 | 0.2123 |
| micro MLP | 0.4980 | 0.3273 | 0.4841 | 0.4365 |

Target vocabulary (fold 0, ba cách chọn x nhiều K): K quan trọng hơn cách chọn; khi K đủ lớn ba cách cho điểm khác nhau không quá 0,003 (trong nhiễu, std giữa fold 0,002-0,005). Cách chọn chỉ có ý nghĩa với K nhỏ (BP K = 500: validation_fmax +0,013 và ia_coverage +0,009 so với frequency). Kết luận: CC 1.000-1.500, MF 3.000 (5.000 nếu cần), BP 5.000 (8.000 chỉ thêm 0,002); mặc định chọn theo frequency.

Theo dõi thời gian thực: log JSONL mỗi lần chạy (`artifacts/training/<run>/train_log.jsonl`, flush mỗi dòng), tập con validation cố định 2.000 protein seed 0, dashboard `python -m cafa6.training.dashboard` (lệnh docker, cổng 127.0.0.1:8765 trong tài liệu), bản ghi cuối lần chạy thêm vào `artifacts/experiments/runs.jsonl` (`kind: embedding-mlp`). RAM container đỉnh 2,70 GiB (cap 5 GiB), VRAM tổng đỉnh 3,55 GiB (phần của lần chạy khoảng 1,2 GiB).
