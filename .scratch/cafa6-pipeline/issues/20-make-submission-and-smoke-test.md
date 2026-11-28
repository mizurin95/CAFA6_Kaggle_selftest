# 20: `make submission` và integration smoke test

**What to build:** Một lệnh `make submission` chạy tuần tự toàn bộ chuỗi từ dữ liệu trong `Data/` tới file submission đã kiểm chứng (đáp ứng US1), cùng một integration smoke test chạy pipeline thật trên dữ liệu synthetic nhỏ.

**Blocked by:** 17

**Status:** ready-for-agent

- [ ] Target Makefile gọi tuần tự trích embedding, Homology transfer, huấn luyện ensemble cuối và `submission --predictor ...`, rồi validator; không thêm module orchestrator mới
- [ ] Smoke test dùng khoảng 50 protein synthetic, embedding giả có sẵn thay cho ProtT5, DIAMOND thật, MLP thật, đi qua `fit_final`, predictor, writer và `validate_submission`
- [ ] Phủ cả trường hợp DIAMOND có hit và không có hit (protein không hit dùng MLP riêng theo quy tắc blend)
- [ ] Test chạy trong `make test` (container Docker có DIAMOND) và fail nếu thiếu DIAMOND trong container; chỉ bỏ qua khi chạy ngoài container
- [ ] Ghi chú giới hạn: trích embedding ProtT5 thật không thuộc smoke test (đã có test extractor riêng)
