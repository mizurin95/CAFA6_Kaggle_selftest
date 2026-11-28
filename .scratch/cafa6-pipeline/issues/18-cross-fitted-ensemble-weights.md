# 18: Điểm ensemble với trọng số chọn chéo

**What to build:** Báo cáo điểm ensemble bằng cross-fitted weights (trọng số của mỗi fold chọn từ các fold còn lại) tính từ OOF hiện có, không huấn luyện lại model, để giảm selection bias của việc chọn trọng số và báo cáo điểm trên cùng OOF gộp. Giữ kết quả cũ làm tham chiếu.

**Blocked by:** 15

**Status:** ready-for-agent

- [ ] Điểm ensemble (macro/micro, mỗi Aspect) tính với cross-fitted weights, trình bày song song với kết quả OOF gộp cũ; kết quả cũ vẫn giữ và được gắn nhãn là có thể lạc quan
- [ ] Ticket 13 và `docs/experiments/13-ensemble.md`, `14-test-superset.md` sửa cho khớp quy trình thực tế (trọng số chọn trên 5.000 protein OOF gộp, không phải fold selector `(k+1) mod 5`) và nêu lý do
- [ ] Báo cáo nêu rõ cách này chỉ giảm selection bias, chưa phải nested validation độc lập, và không khẳng định hoàn toàn không rò rỉ
- [ ] Gọi đúng tên "validation nội bộ kiểu NK trên Cluster split, không phải official score"; bản ghi vào `runs.jsonl` theo quy ước hiện có
