---
status: accepted
---

# Loại self-hit khi chạy Homology transfer trên Test superset

Cả 82.404 protein của Train set đều nằm trong Test superset với chuỗi giống hệt, nên DIAMOND trả cho mỗi protein một hit 100% identity với chính nó. Chúng ta loại hit có query == subject và chỉ giữ 50 hit tốt nhất còn lại, để submission nhất quán với validation (Cluster split không bao giờ có self-hit) và vì Known annotation bị loại khỏi điểm của protein đó nếu evaluator chính thức theo bản có loại Known annotation.

## Consequences

- Đây là lựa chọn tạm thời, chưa được chứng minh tối ưu. Giả định "evaluator chính thức loại Known annotation" được hỗ trợ một phần (2026-11-30, `docs/research/kaggle-rules.md`): Competition Host xác nhận CAFA 6 dùng CAFA-evaluator-PK, vốn có tham số `-known` để loại Known annotation, nhưng cấu hình của lần chấm thật chưa được kiểm tra độc lập; và điều đó không có nghĩa giữ self-hit luôn có hại.
- Với 82.404 protein trùng Train, ensemble không tận dụng nhãn đã biết của chính chúng; nếu evaluator không loại Known annotation, điểm PK/LK có thể thấp hơn mức có thể đạt.
- Thử nghiệm so sánh có và không self-hit trên validation gần đúng cho PK (`pkvalidation`) là việc cần làm để xem xét lại ADR này.
- Cập nhật (ticket 19, `docs/experiments/19-self-hit-pk.md`): thử nghiệm trên validation PK-like gần đúng (không phải official PK score), chỉ Homology transfer đứng riêng. Khi loại Known annotation khỏi điểm, giữ self-hit làm giảm điểm với `bitscore_vote` (-0,006 đến -0,017 macro, âm ở cả 5 fold và cả ba Aspect) và không đổi với `max_identity`; khi không loại Known, giữ self-hit tăng rất mạnh (+0,25 đến +0,60). Không đủ bằng chứng để lật, nên **quyết định loại self-hit được giữ nguyên** (status vẫn accepted). Kết quả phụ thuộc vào việc evaluator chính thức có loại Known annotation hay không, điều vẫn chưa kiểm chứng; chưa thử với ensemble Homology + MLP.
