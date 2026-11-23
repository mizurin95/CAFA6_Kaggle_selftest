# 11: Validation gần đúng cho nhóm PK

**What to build:** Giả lập trường hợp protein đã có Annotation nhận thêm term mới bằng cách giữ lại một phần Annotation, để đo hiệu suất nhóm PK. Độc lập với model.

**Blocked by:** 07

**Status:** resolved

- [x] Giữ lại một phần Annotation của protein train để làm phần cần dự đoán, phần còn lại là known annotations đưa vào Metric evaluator
- [x] Kiểm soát annotation leakage: phần giữ lại không xuất hiện trong dữ liệu train hoặc database dùng cho dự đoán; có test tự động
- [x] Báo cáo ghi rõ đây là phương pháp gần đúng, không phải official PK score (không có dữ liệu Annotation theo thời gian)
- [x] Chạy được với predictor baseline của ticket 07; nếu phương pháp không khả thi thì ghi kết luận phủ định có lý do để không chặn ticket 13

## Answer

Làm được và có thông tin để so sánh tương đối giữa các predictor, nhưng đây là mô phỏng gần đúng, KHÔNG phải official PK score (`validation_kind` trong log ghi rõ). Code `src/cafa6/pkvalidation/`, báo cáo `docs/experiments/11-pk-validation.md`.

Thiết kế: trên Cluster split (predictor huấn luyện 4 fold, holdout từ fold còn lại), PK-like = protein có Annotation ở cả 3 Aspect, giấu 30% (hoặc 50%) Annotation "lá" mỗi Aspect (ngẫu nhiên, hoặc IA cao nhất), giữ ít nhất 1 known mỗi Aspect; LK-like = giấu toàn bộ Annotation của một Aspect cho protein có Aspect khác. Leakage: `assert_no_leak` chạy trước dự đoán, 13 test tự động (kể cả predictor ghi lại những gì nó thấy).

Prior ticket 07, Weighted F-max trung bình 5 fold (macro MF / BP / CC; micro MF / BP / CC):

| group | macro | micro |
|---|---|---|
| NK (khớp ticket 07) | 0,3632 / 0,2226 / 0,3576 | 0,1621 / 0,1918 / 0,2831 |
| LK-like | 0,3190 / 0,2264 / 0,3609 | 0,1636 / 0,1955 / 0,2886 |
| PK-like random 0,3 | 0,2573 / 0,0996 / 0,2042 | 0,0840 / 0,0888 / 0,1622 |
| PK-like specific 0,3 | 0,1426 / 0,0939 / 0,1935 | 0,0758 / 0,0870 / 0,1496 |

PK-like phụ thuộc mạnh vào thiết kế holdout, nên phải báo kèm thiết kế. Ticket 13: để dùng known annotations, mở rộng giao diện `predictor_factory` nhận `Holdout.known`.
