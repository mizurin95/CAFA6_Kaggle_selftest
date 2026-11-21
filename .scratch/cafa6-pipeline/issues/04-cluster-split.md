# 04: Cluster split

**What to build:** Gom protein trong Train set thành cụm sequence similarity bằng MMseqs2 và gán fold, theo ADR 0001.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [ ] Mọi protein được gán đúng một fold; không protein nào cùng cụm ở hai fold khác nhau (test tự động)
- [ ] Kiểm tra sequence similarity giữa các fold: báo cáo mức tương đồng cao nhất giữa protein ở hai fold khác nhau và xác nhận không có cặp nào vượt ngưỡng đã chọn
- [ ] Kích thước các fold cân bằng ở mức chấp nhận được và có báo cáo
- [ ] Kết quả deterministic khi cố định seed và cấu hình
- [ ] Ghi rõ giới hạn: Cluster split không loại bỏ hoàn toàn leakage

## Answer

Implemented in 6ffe352 and 73f1a1f (`cafa6.split`). Real Train run: 44,604 clusters, 5 balanced folds, max cross-fold identity 0.499 at threshold 0.5; report in `artifacts/split/report.json`.
