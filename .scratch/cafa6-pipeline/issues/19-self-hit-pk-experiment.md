# 19: Thử nghiệm self-hit trên validation PK-like

**What to build:** Số liệu để xác nhận hay lật ADR 0002: `pkvalidation` chạy Homology transfer có và không có self-hit, chấm theo cả hai cách xử lý Known annotation.

**Blocked by:** 15

**Status:** resolved

- [x] `pkvalidation` chạy được Homology transfer với database của DIAMOND chỉ chứa Known annotation của protein; annotation bị ẩn không được lọt vào Homology transfer (có test chứng minh, ví dụ ẩn một annotation rồi kiểm tra nó không xuất hiện từ nguồn Homology)
- [x] Hai cấu hình (có/không self-hit) được chấm theo cả hai cách xử lý Known annotation (loại và không loại); báo cáo ghi rõ đây là PK-like gần đúng, không phải official PK score
- [x] Quyết định về ADR 0002 dựa chủ yếu vào kết quả có loại Known annotation: chỉ lật sang giữ self-hit khi có bằng chứng đủ rõ (chênh lệch lớn và nhất quán qua các Aspect, và không làm giảm điểm ở cách còn lại); nếu chênh lệch nhỏ hoặc không nhất quán thì giữ chính sách loại self-hit
- [x] ADR 0002 cập nhật trạng thái/hệ quả theo kết quả; báo cáo ở `docs/experiments/`

## Answer

Giữ nguyên ADR 0002 (loại self-hit). Báo cáo `docs/experiments/19-self-hit-pk.md`; code `src/cafa6/pkvalidation/selfhit.py`, `evaluate(remove_known=...)`; test `tests/pkvalidation/test_selfhit.py`.

- Validation PK-like gần đúng, KHÔNG phải official PK score; chỉ báo PK từng Aspect và `pk_mean`, không báo Final score. Nguồn nhãn của self-hit chỉ gồm Known annotation, có test ẩn một Annotation và chứng minh nó không xuất hiện từ Homology.
- Homology `bitscore_vote`, macro MF / BP / CC, no_self_hit vs self_hit: known_removed 0,4055 / 0,1992 / 0,3147 vs 0,3889 / 0,1927 / 0,3031 (giảm); known_kept 0,5616 / 0,3805 / 0,5013 vs 0,8084 / 0,7513 / 0,7801 (tăng mạnh). `max_identity`: known_removed không đổi, known_kept tăng +0,44 đến +0,60.
- Không có tăng ở cách loại Known (cách chính) nên không lật. Chưa chạy ensemble Homology + MLP, `specific` và fraction 0,5. Ghi chú ticket 22: đánh giá lại nếu có bằng chứng evaluator không loại Known.
