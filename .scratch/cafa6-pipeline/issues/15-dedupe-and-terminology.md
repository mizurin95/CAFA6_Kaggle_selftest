# 15: Dọn trùng lặp và thuật ngữ

**What to build:** Refactor thuần túy, không đổi hành vi: loại bỏ các điểm trùng lặp và lệch thuật ngữ mà code review (so với `main`) chỉ ra, để các ticket sau làm việc trên một nền gọn. Dùng đúng từ vựng trong `GLOSSARY.md`.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Một parser FASTA dùng chung thay cho các bản riêng ở embeddings, homology và cluster split; parser vẫn đáp ứng yêu cầu riêng của từng module (ví dụ cách lấy ID, thứ tự, lọc)
- [ ] Một định nghĩa duy nhất cho `GROUPS` (cùng chỗ với `ASPECTS`/`AVERAGINGS`), mọi nơi khác import
- [ ] Một helper `to_metric_frame` là nơi duy nhất đổi `confidence`→`score` (định dạng cafaeval) và áp Prediction propagation + giới hạn term; baseline, training, ensemble và homology dùng lại; ngoài ranh giới này code dùng `confidence`
- [ ] Đổi tên các tên khó hiểu (`a` cho Aspect/args, `pp`, `finalize`, biến cục bộ `score` trùng tên cột) và biến `train` trần ở training/pkvalidation; dùng "Known annotation" thay "known terms" trong `pkvalidation`
- [ ] Không dùng Enum cho nhóm/Aspect/averaging (quyết định ở phiên grill)
- [ ] Toàn bộ test hiện có vẫn xanh (`make test`), không có thay đổi số liệu trong các báo cáo
