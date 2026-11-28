# 21: Đối chiếu spec và tài liệu

**What to build:** Spec và tài liệu thí nghiệm phản ánh đúng những gì đã làm sau các thay đổi từ 15 đến 20.

**Blocked by:** 16, 18, 19, 20

**Status:** ready-for-agent

- [ ] Spec đánh dấu rõ các tính năng ngoài acceptance criteria chính nhưng được giữ: `micro` averaging, ablation ancestor-policy ở nhiều cap, biến thể `concat`, Makefile worktree
- [ ] US1 ghi nhận được đáp ứng bằng `make submission`; mục "PK check của ticket 13" ghi rõ chỉ là báo cáo, không dùng để điều chỉnh trọng số
- [ ] Ticket 07 ghi rõ ancestor policy mặc định được giữ vì dữ liệu không phân biệt được hai policy
- [ ] Doc 14: ghi K của MLP thực tế, phiên bản thành phần (kèm chỗ lưu `runs.jsonl` ngoài git), commit gốc đúng, không còn ghi "mã nằm trên nhánh worktree"
- [ ] Spec ghi rõ quy ước Final score và nhóm rỗng của ticket 16 (nội bộ, chưa xác nhận evaluator chính thức) và quy tắc làm tròn 3 chữ số có nghĩa của ticket 17
- [ ] Doc ghi rõ ADR 0002 hiện ở trạng thái nào sau ticket 19
