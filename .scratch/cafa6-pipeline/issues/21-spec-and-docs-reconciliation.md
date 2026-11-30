# 21: Đối chiếu spec và tài liệu

**What to build:** Spec và tài liệu thí nghiệm phản ánh đúng những gì đã làm sau các thay đổi từ 15 đến 20.

**Blocked by:** 16, 18, 19, 20

**Status:** resolved

- [x] Spec đánh dấu rõ các tính năng ngoài acceptance criteria chính nhưng được giữ: `micro` averaging, ablation ancestor-policy ở nhiều cap, biến thể `concat`, Makefile worktree
- [x] US1 ghi nhận được đáp ứng bằng `make submission`; mục "PK check của ticket 13" ghi rõ chỉ là báo cáo, không dùng để điều chỉnh trọng số
- [x] Ticket 07 ghi rõ ancestor policy mặc định được giữ vì dữ liệu không phân biệt được hai policy
- [x] Doc 14: ghi K của MLP thực tế, phiên bản thành phần (kèm chỗ lưu `runs.jsonl` ngoài git), commit gốc đúng, không còn ghi "mã nằm trên nhánh worktree"
- [x] Spec ghi rõ quy ước Final score và nhóm rỗng của ticket 16 (nội bộ, chưa xác nhận evaluator chính thức) và quy tắc làm tròn 3 chữ số có nghĩa của ticket 17
- [x] Doc ghi rõ ADR 0002 hiện ở trạng thái nào sau ticket 19

## Answer

Chỉ sửa tài liệu, không đổi mã hay số liệu.

- `spec.md`: thêm mục "Đối chiếu sau tickets 15-20": US1 đáp ứng bằng `make submission` (ProtT5 thật ngoài smoke test); các tính năng giữ ngoài acceptance criteria chính (micro, ablation ancestor-policy nhiều cap, concat, Makefile worktree); PK check ticket 13 chỉ là báo cáo; hai quy trình chọn trọng số (selector fold của ticket 13 so với 5.000 protein OOF gộp triển khai ở ticket 14) và kết quả cross-fitted của ticket 18; quy ước ticket 16 và 17 là nội bộ; giới hạn file Kaggle và việc evaluator chính thức có loại Known annotation ghi là CHƯA KIỂM CHỨNG; trạng thái ADR 0002 sau ticket 19 (vẫn accepted, giữ loại self-hit).
- Ticket 07: ghi rõ `keep_ancestors` được giữ vì dữ liệu không phân biệt được hai policy.
- Doc 14: K thực tế MF 3.000 / BP 3.000 / CC 1.500 (từ `DEFAULT_K` và record `runs.jsonl`), phiên bản thành phần, `runs.jsonl` nằm ngoài git, commit mã `1e99304` (cha `e45d5b6`, merge `efc7708`), bỏ ghi chú "mã nằm trên nhánh worktree"; thêm trạng thái ADR 0002 và nhắc giới hạn Kaggle chưa kiểm chứng. Doc 13 cũng sửa câu tương tự về nhánh worktree.
- Không sửa được: chuỗi `git_commit` trong `runs.jsonl` vẫn chứa chữ "worktree branch" (file append-only ngoài git); doc 14 giải thích điều này.
