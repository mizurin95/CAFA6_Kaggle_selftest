# 19: Thử nghiệm self-hit trên validation PK-like

**What to build:** Số liệu để xác nhận hay lật ADR 0002: `pkvalidation` chạy Homology transfer có và không có self-hit, chấm theo cả hai cách xử lý Known annotation.

**Blocked by:** 15

**Status:** ready-for-agent

- [ ] `pkvalidation` chạy được Homology transfer với database của DIAMOND chỉ chứa Known annotation của protein; annotation bị ẩn không được lọt vào Homology transfer (có test chứng minh, ví dụ ẩn một annotation rồi kiểm tra nó không xuất hiện từ nguồn Homology)
- [ ] Hai cấu hình (có/không self-hit) được chấm theo cả hai cách xử lý Known annotation (loại và không loại); báo cáo ghi rõ đây là PK-like gần đúng, không phải official PK score
- [ ] Quyết định về ADR 0002 dựa chủ yếu vào kết quả có loại Known annotation: chỉ lật sang giữ self-hit khi có bằng chứng đủ rõ (chênh lệch lớn và nhất quán qua các Aspect, và không làm giảm điểm ở cách còn lại); nếu chênh lệch nhỏ hoặc không nhất quán thì giữ chính sách loại self-hit
- [ ] ADR 0002 cập nhật trạng thái/hệ quả theo kết quả; báo cáo ở `docs/experiments/`
