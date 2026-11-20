# 05: Prediction propagation và giới hạn 1.500 term

**What to build:** Biến dự đoán thô thành dự đoán nhất quán với GO graph: Prediction propagation, rồi áp giới hạn 1.500 term mỗi protein đo sau propagation.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Prediction propagation: Confidence của ancestor bằng giá trị lớn nhất giữa Confidence của chính nó và các descendant hợp lệ; sau propagation cha ≥ con (test tự động)
- [ ] Giới hạn 1.500 term được kiểm tra sau propagation, không chỉ trước đó
- [ ] Khi giới hạn làm mất ancestor, chính sách xử lý (giữ ancestor của term đã chọn, hoặc loại cả nhánh) là một lựa chọn có tên, có cấu hình và có test chứng minh kết quả mặc định không để lại term mồ côi
- [ ] So sánh các chính sách bằng Weighted F-max thuộc ticket 07 (cần metric); ticket này chỉ cần cài đặt và kiểm chứng bất biến
- [ ] Deterministic khi cố định cấu hình
