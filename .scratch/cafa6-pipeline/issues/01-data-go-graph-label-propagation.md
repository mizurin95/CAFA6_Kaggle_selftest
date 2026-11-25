# 01: Data loading, GO graph và Label propagation

**What to build:** Nạp toàn bộ dữ liệu trong `Data/`, parse GO graph bản 2025-06-01 và tạo Label set cho mọi protein trong Train set bằng Label propagation. Đây là nền cho mọi ticket sau.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Mọi protein trong Train set có Label set; mọi term trong Label set hợp lệ trong GO graph và thuộc đúng một Aspect
- [x] Label propagation chỉ đi theo quan hệ `is_a` và `part_of`; test bất biến: Label set của protein chứa mọi ancestor của mọi Annotation của nó
- [x] Root của ba Aspect có trong mọi Label set của Aspect tương ứng
- [x] Chạy được trong container `cafa6`; có test tự động

## Answer

Implemented in 11776c4 (`cafa6.data`: `GoGraph`, `load_annotations`, `build_label_sets`).
