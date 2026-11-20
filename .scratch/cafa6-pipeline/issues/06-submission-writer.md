# 06: Submission writer

**What to build:** Ghi dự đoán thành file submission đúng định dạng cuộc thi, kiểm chứng bằng bộ dữ liệu giả nhỏ (Pipeline seam).

**Blocked by:** 05

**Status:** ready-for-agent

- [ ] Không header, tab-separated, không NaN/Inf, không cặp (protein, GO term) trùng lặp
- [ ] Confidence trong (0, 1], tối đa 3 chữ số có nghĩa, không có dòng bằng 0
- [ ] Chỉ protein thuộc Test superset và chỉ GO term hợp lệ trong GO 2025-06-01
- [ ] Tối đa 1.500 term mỗi protein sau Prediction propagation
- [ ] Một lệnh tạo file từ thư mục dữ liệu và cấu hình trên dữ liệu giả nhỏ, dùng predictor prior theo tần suất; cùng seed cho cùng file
