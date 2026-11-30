# 16: Quy ước Final score và nhóm rỗng

**What to build:** Metric nội bộ không còn che giấu nhóm Knowledge group bị thiếu: Final score trả NaN nếu bất kỳ Knowledge group nào rỗng, và báo cáo trên Cluster split chỉ dùng `nk_mean`. Hành vi này là quy ước nội bộ, chưa xác nhận với evaluator chính thức.

**Blocked by:** 15

**Status:** resolved

- [x] Final score trả NaN (kèm lý do/nhóm thiếu) khi có Knowledge group rỗng; hành vi "bỏ qua NaN khi lấy trung bình" bị gỡ ở mức Final score
- [x] Nhóm có protein nhưng không có dự đoán nào cho fmax = 0.0; nhóm không có protein cho NaN; test phủ cả hai
- [x] Mọi báo cáo và log trên Cluster split chỉ trình bày `nk_mean` (không gọi là Final score); test cập nhật theo
- [x] Spec và docstring ghi rõ đây là quy ước nội bộ chưa xác nhận với evaluator chính thức; thêm mục đối chiếu quy tắc nhóm rỗng với CAFA-evaluator đã ghim (ghi kết quả đối chiếu, hoặc ghi rằng chưa kiểm chứng được)
- [x] Test cross-check cafaeval hiện có vẫn xanh

## Answer

`evaluate` now returns `MetricResult.final = NaN` whenever any Knowledge group has no evaluable protein, with `missing_groups` and `final_reason` naming them; NaN-skipping is gone at Final-score level. Within one Knowledge group the Aspect mean still leaves out empty Aspects (chosen so `nk_mean` on the Cluster split keeps its previous values; a group is missing only if all three Aspects are empty). A group with proteins but no prediction gives fmax 0.0, a group with no proteins gives NaN; both are tested. Cluster-split reports and docs only present `nk_mean` and no longer mention Final score. Spec, docstring and GLOSSARY state this is an internal convention not confirmed with the official evaluator. Comparison with the pinned CAFA-evaluator (cross-check doc, D9): it has no Knowledge group or Final score, so it does not define a missing-group rule; its behaviour for a namespace with truth but no predictions was not run (unverified). Full suite: 237 passed.
