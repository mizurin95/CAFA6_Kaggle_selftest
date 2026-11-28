---
status: accepted
---

# Loại self-hit khi chạy Homology transfer trên Test superset

Cả 82.404 protein của Train set đều nằm trong Test superset với chuỗi giống hệt, nên DIAMOND trả cho mỗi protein một hit 100% identity với chính nó. Chúng ta loại hit có query == subject và chỉ giữ 50 hit tốt nhất còn lại, để submission nhất quán với validation (Cluster split không bao giờ có self-hit) và vì Known annotation bị loại khỏi điểm của protein đó nếu evaluator chính thức theo bản có loại Known annotation.

## Consequences

- Đây là lựa chọn tạm thời, chưa được chứng minh tối ưu. Giả định "evaluator chính thức loại Known annotation" chưa kiểm chứng được bằng luật Kaggle hay dữ liệu: CAFA-evaluator hỗ trợ PK có cơ chế đó, nhưng không có nghĩa giữ self-hit luôn có hại.
- Với 82.404 protein trùng Train, ensemble không tận dụng nhãn đã biết của chính chúng; nếu evaluator không loại Known annotation, điểm PK/LK có thể thấp hơn mức có thể đạt.
- Thử nghiệm so sánh có và không self-hit trên validation gần đúng cho PK (`pkvalidation`) là việc cần làm để xem xét lại ADR này.
