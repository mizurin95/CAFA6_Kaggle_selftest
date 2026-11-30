# Ticket 17: Làm tròn Confidence theo 3 chữ số có nghĩa

## Thay đổi

- `cafa6.postprocess.rounding`: `round_significant` (3 chữ số có nghĩa, đơn điệu, không bao giờ ra 0, không sàn) và `format_plain` (số thập phân thường: `0.000123`, không `1.23e-04`; `0.9996` thành `1`). Writer và `to_metric_frame` dùng chung, nên metric nội bộ chấm đúng những giá trị được ghi vào file.
- Writer không còn bỏ dòng "làm tròn ra 0" (không còn dòng nào như vậy). Prediction propagation chạy trước khi làm tròn; làm tròn theo chữ số có nghĩa là đơn điệu nên parent >= child còn nguyên (test ở `tests/submission` và `tests/postprocess`).
- `round_decimals` đổi tên thành `significant_figures` (ExperimentConfig, PkValidationConfig, HomologyConfig, `probs_to_predictions`, `to_metric_frame`). Các run cũ trong `runs.jsonl` vẫn ghi khóa cũ.
- Validator đã kiểm tra "số thập phân thường trong (0,1], tối đa 3 chữ số có nghĩa" từ trước; ticket thêm test ranh giới: chấp nhận `0.0123`, `0.0004`, `0.000123`, `0.999`, `1`, `1.0`; từ chối `0.01234`, `0.9996`, `0.0`, `1e-4`, `1.00001`.
- `training/scoring.MIN_CONFIDENCE = 0.005` giữ nguyên giá trị (chỉ là ngưỡng bộ nhớ/tốc độ cho validation nội bộ, không phải sàn của file); chỉ sửa chú thích. Điểm validation cũ (ticket 10-13) dùng làm tròn 3 chữ số thập phân nên không so sánh trực tiếp tuyệt đối với điểm chạy lại.

## Đo kích thước

Mẫu: 3.000 protein ngẫu nhiên (seed 0) của Test superset, dự đoán bằng ensemble Homology + MLP(ProtT5) của ticket 14 từ artifact có sẵn (hits.tsv.gz, prott5.pt, test_prott5; không tính lại). Cùng dự đoán thô, so cách ghi cũ (3 chữ số thập phân, bỏ dòng ra 0) với mới.

| | cũ | mới |
|---|---|---|
| dòng | 1.630.290 | 1.630.308 (+18) |
| byte | 39.124.989 | 41.244.072 (+5,4%) |
| byte/protein | 13.042 | 13.748 |

Confidence nhỏ nhất trong mẫu mới 0,000315; tối đa 8 ký tự; `validate_submission(check_parent_confidence=True)` không có vấn đề. Số dòng gần như không đổi vì ensemble hầu như không phát ra giá trị < 0,0005 sau cap 1.500; kích thước tăng do giá trị nhỏ cần nhiều ký tự hơn (`0.000315` thay vì `0.001`/`0.002`...).

Ước tính file cuối: file ticket 14 là 2.892.316.319 byte (2,69 GiB) x 1,054 = khoảng 3,05 GB (2,84 GiB). Sai số do mẫu nhỏ: mẫu nặng hơn trung bình toàn bộ khoảng 1% mỗi protein, nên dùng tỉ lệ cũ/mới thay vì byte/protein tuyệt đối. Chưa chạy lại toàn bộ Test superset (ticket 22).

## Giới hạn kích thước của Kaggle

**Cập nhật 2026-11-30:** Kaggle Staff xác nhận giới hạn mặc định 20 GB; chưa xác lập được quy định riêng của CAFA 6 (`docs/research/kaggle-rules.md`). Phần dưới là tình trạng lúc viết ticket 17.

Các trang Rules/Evaluation của cuộc thi trên Kaggle là trang render bằng JavaScript; WebFetch chỉ trả về tiêu đề, không có nội dung. Tìm kiếm web không thấy giới hạn chính thức. Chỉ có một bài blog (nguồn thứ cấp, không phải quy định) nhắc tới file submission 3,7 GB cho CAFA 6, gợi ý rằng file cỡ đó từng được chấp nhận. Việc cần làm: chủ dự án đọc tab Rules/Data/Evaluation trên Kaggle (`kaggle.com/competitions/cafa-6-protein-function-prediction`) trước ticket 22. Nếu có giới hạn thấp hơn 3,05 GB, cần cắt `max_terms` hoặc bớt dòng Confidence nhỏ (quyết định hiện tại: không đặt sàn).
